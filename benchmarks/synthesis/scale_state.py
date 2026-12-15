"""Opt-in CUDA scale probe for dense, uniform reversible statevectors."""

import argparse
import json
import os
from statistics import median
from time import perf_counter_ns

import torch

import flagquantum as fq
from benchmarks.synthesis.devices import polynomial
from flagquantum import synth

WIDTHS = {22: (3, 1), 28: (3, 6), 29: (4, 1), 30: (4, 2), 31: (4, 3), 32: (4, 4)}


def expected_indices(program: synth.Program, x_bits: int, y_bits: int) -> list[int]:
    """Encode the classical truth table with clean scratch on an unrouted target."""
    indices = []
    for x in range(1 << x_bits):
        for y in range(1 << y_bits):
            index = 0
            for name, value in (("x", x), ("y", y), ("result", x * x + y)):
                wires = program.registers[name]
                for i, wire in enumerate(reversed(wires)):
                    index |= ((value >> i) & 1) << (program.circuit.n_wires - 1 - wire)
            indices.append(index)
    return indices


def measure(width: int) -> dict[str, object]:
    x, y = WIDTHS[width]
    program = synth.synthesize(
        polynomial,
        inputs={"x": synth.UInt(x), "y": synth.UInt(y)},
        input_state=synth.InputState.uniform(),
        max_qubits=width,
        memory_limit_bytes=1 << 36,
    ).to_device("cuda", precision="complex64")
    plan = program.execution
    if program.circuit.n_wires != width or plan.state_bytes != (8 << width):
        raise ValueError("unexpected dense state allocation")
    expected = expected_indices(program, x, y)
    indices = torch.tensor(expected, device=plan.device)
    amplitude = len(expected) ** -0.5
    samples = []
    error = 0.0
    torch.cuda.reset_peak_memory_stats()
    for trial in range(4):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        result = fq.run(program)
        torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        if trial:
            samples.append(elapsed)
        program._checked.verify_result(result)
        state = result.statevector().reshape(-1)
        observed = state.index_select(0, indices)
        ideal = torch.full_like(observed, amplitude)
        torch.testing.assert_close(observed, ideal, rtol=0, atol=1e-6)
        error = max(error, float((observed - ideal).abs().max()))
        # Count every nonzero, including NaNs, with bounded reduction sizes.
        counts = torch.stack(
            [torch.count_nonzero(chunk) for chunk in state.split(1 << 26)]
        )
        if int(counts.sum()) != len(expected):
            raise ValueError("unexpected amplitude outside the truth table")
        del state, result
    return {
        "width": width,
        "input_bits": [x, y],
        "precision": plan.precision,
        "device": plan.device,
        "state_bytes": plan.state_bytes,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "nonzero": len(expected),
        "plan": plan.identity,
        "samples_ms": samples,
        "median_ms": median(samples),
        "max_error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, choices=WIDTHS)
    args = parser.parse_args()
    enabled = os.getenv("FLAGQUANTUM_UNIFORM_PERMUTATION", "auto") in {"1", "auto"}
    if not enabled and args.width > 28:
        parser.error("the unfused comparison is limited to 28 qubits")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "fusion_requested": enabled,
                **measure(args.width),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
