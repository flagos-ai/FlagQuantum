"""Exact sparse phase/interference checks, with optional independent Qiskit oracles."""

import argparse
import json
import math
from statistics import median
from time import perf_counter_ns
from typing import Literal

import torch

import flagquantum as fq
from benchmarks.synthesis.devices import polynomial
from flagquantum import synth
from flagquantum.simulation.statevector.sparse_interference import sparse_state


def build(x: int, y: int, angle: float) -> synth.Program:
    prep = fq.Circuit(x + y, dtype=torch.complex128)
    for wire in range(x + y):
        prep.h(wire)
    prep.cx(0, x).rz(x, theta=angle).cx(0, x).h(0).h(x)
    return synth.synthesize(
        polynomial,
        inputs={"x": synth.UInt(x), "y": synth.UInt(y)},
        preparation=prep.to_ir(),
        preparation_map={"x": tuple(range(x)), "y": tuple(range(x, x + y))},
        max_qubits=50,
    )


def qiskit_reference(x: int, y: int, angle: float, width: int) -> list[complex]:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    # Map the first logical wire to Qiskit's most significant bit.
    circuit = QuantumCircuit(width)
    a, b = width - 1, width - x - 1
    for i in range(x + y):
        circuit.h(width - i - 1)
    circuit.cx(a, b)
    circuit.rz(angle, b)
    circuit.cx(a, b)
    circuit.h(a)
    circuit.h(b)
    if width > x + y:
        # Independent truth-table XOR on an initially empty output register.
        output_width = ((2**x - 1) ** 2 + 2**y - 1).bit_length()
        controls = list(range(width - x - y, width))
        for word in range(1 << (x + y)):
            value = (word >> y) ** 2 + (word & ((1 << y) - 1))
            for bit in range(output_width):
                if (value >> bit) & 1:
                    target = width - x - y - output_width + bit
                    circuit.mcx(controls, target, ctrl_state=word)
    return list(Statevector.from_instruction(circuit).data)


def check(
    x: int, y: int, angle: float, device: Literal["cpu", "cuda"], qiskit: bool
) -> dict[str, object]:
    program = build(x, y, angle).to_device(device)
    plan = program.execution
    width = program.circuit.n_wires
    ref_width = width if width <= 16 else x + y
    oracle = qiskit_reference(x, y, angle, ref_width) if qiskit else None
    steps = tuple(g for layer in plan.layers for g in layer.instructions)
    labels, amps = sparse_state(
        steps, width, torch.device(plan.device), torch.complex128, 65536
    )
    actual = dict(zip(labels.cpu().tolist(), amps.cpu().tolist(), strict=True))
    expected = {}
    joint: dict[tuple[int, ...], float] = {}
    # H on both parity wires maps the even/odd phase into |00> and |11>.
    for a in range(1 << x):
        for b in range(1 << y):
            u, v = a >> (x - 1), b >> (y - 1)
            amp = (
                (math.cos(angle / 2) if u == 0 else -1j * math.sin(angle / 2))
                if u == v
                else 0j
            )
            amp *= 2 ** (-(x + y - 2) / 2)
            value = a * a + b
            key = (a, b, value)
            index = 0
            for name, word in zip(("x", "y", "result"), key, strict=True):
                for bit, wire in enumerate(reversed(program.registers[name])):
                    index |= ((word >> bit) & 1) << (width - 1 - wire)
            if oracle is not None:
                reference = oracle[index if ref_width == width else (a << y) | b]
                if abs(amp - reference) > 1e-10:
                    raise ValueError("Qiskit and analytic references disagree")
                amp = reference
            expected[index] = amp
            joint[key] = abs(amp) ** 2
    if oracle is not None and ref_width == width:
        expected = dict(enumerate(oracle))
    error = max(
        abs(actual.get(k, 0) - expected.get(k, 0))
        for k in actual.keys() | expected.keys()
    )
    if not math.isfinite(error) or error > 1e-10:
        raise ValueError(f"absolute amplitude mismatch: {error}")
    samples = []
    for trial in range(4):
        start = perf_counter_ns()
        dist = program.auto_probabilities(registers=("x", "y", "result"))
        elapsed = (perf_counter_ns() - start) / 1e6
        if trial:
            samples.append(elapsed)
        if any(
            abs(dist.get(k, 0) - joint.get(k, 0)) > 1e-10
            for k in dist.keys() | joint.keys()
        ):
            raise ValueError("joint probability mismatch")
    return {
        "width": width,
        "input_bits": [x, y],
        "angle": angle,
        "qiskit_wires": ref_width if qiskit else None,
        "device": str(amps.device),
        "path": dist.diagnostics["execution_path"],
        "nonzero": len(actual),
        "max_amplitude_error": error,
        "samples_ms": samples,
        "median_ms": median(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--qiskit", action="store_true")
    args = parser.parse_args()
    version = None
    if args.qiskit:
        import qiskit

        version = qiskit.__version__
    cases = [
        check(x, y, t, args.device, args.qiskit)
        for x, y in ((1, 1), (2, 2), (5, 5), (6, 7))
        for t in (0.73, -1.25)
    ]
    print(
        json.dumps(
            {"torch": torch.__version__, "qiskit": version, "cases": cases}, indent=2
        )
    )


if __name__ == "__main__":
    main()
