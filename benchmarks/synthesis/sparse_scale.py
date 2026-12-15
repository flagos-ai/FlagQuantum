"""Bounded sparse arithmetic readout with an exhaustive classical oracle."""

import argparse
import json
from itertools import product
from math import prod
from statistics import median
from time import perf_counter_ns
from typing import Literal

import torch

from benchmarks.synthesis.devices import polynomial
from flagquantum import synth
from flagquantum.simulation.statevector.reversible_support import (
    uniform_permutation_indices,
)

WIDTHS = {
    40: (5, 5),
    41: (4, 3, 1),
    42: (5, 6),
    43: (6, 1),
    44: (6, 2),
    45: (6, 3),
    46: (6, 4),
    47: (6, 5),
    48: (6, 6),
    49: (4, 12),
    50: (6, 7),
}


def triple(x: int, y: int, z: int) -> int:
    return x * x + y + z


def measure(width: int, device: Literal["cpu", "cuda"]) -> dict[str, object]:
    bits = WIDTHS[width]
    inputs = {
        name: synth.UInt(size)
        for name, size in zip("xyz"[: len(bits)], bits, strict=True)
    }
    program = synth.synthesize(
        triple if len(bits) == 3 else polynomial,
        inputs=inputs,
        input_state=synth.InputState.uniform(),
        max_qubits=width,
    ).to_device(device)
    plan = program.execution
    if program.circuit.n_wires != width:
        raise ValueError("unexpected compiled width")
    names = (*inputs, "result")
    sizes = [1 << size for size in bits]
    count = prod(sizes)
    oracle = {}
    for values in product(*(range(size) for size in sizes)):
        x, y, *rest = values
        oracle[values + (x**2 + y + sum(rest),)] = 1 / count
    samples = []
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for trial in range(4):
        start = perf_counter_ns()
        observed = program.sparse_probabilities(registers=names)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        if trial:
            samples.append(elapsed)
        if dict(observed) != oracle or observed.diagnostics["probability_mass"] != 1:
            raise ValueError("joint distribution differs from classical truth table")
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    # Independently check hidden workspace positions on this logical target.
    support = uniform_permutation_indices(
        tuple(g for layer in plan.layers for g in layer.instructions),
        width,
        torch.device(plan.device),
        count,
    )
    if support is None or support.numel() != count:
        raise ValueError("unexpected support")
    visible = {w for name in names for w in program.registers[name]}
    scratch = sum(1 << (width - 1 - w) for w in range(width) if w not in visible)
    if torch.any(support & scratch).item():
        raise ValueError("nonzero workspace")
    return {
        "width": width,
        "input_bits": bits,
        "device": str(support.device),
        "support": count,
        "index_bytes": support.numel() * support.element_size(),
        "cuda_peak_bytes": peak,
        "dense_plan_bytes": plan.state_bytes,
        "plan": plan.identity,
        "samples_ms": samples,
        "median_ms": median(samples),
        "verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                "cases": [measure(width, args.device) for width in WIDTHS],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
