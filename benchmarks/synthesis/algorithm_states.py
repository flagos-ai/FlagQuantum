"""Phase-sensitive small algorithm oracles for automatic and sparse readout."""

import argparse
import cmath
import json
import math
from typing import Literal

import torch

from examples.synthesis.functions.grover_operator.main import build_program as grover
from examples.synthesis.functions.qpe.main import build_program as qpe
from flagquantum import synth
from flagquantum.simulation.statevector.sparse_interference import sparse_state
from flagquantum.synth import Output, QArray, QBit, X, allocate, qft, qfunc


@qfunc
def fourier(x: Output[QArray[QBit]]) -> None:
    allocate(4, x)
    X(x[0])
    X(x[2])
    qft(x)


def reference(name: str, use_qiskit: bool) -> list[complex]:
    if not use_qiskit:
        if name == "qft":
            return [cmath.exp(2j * math.pi * 5 * k / 16) / 4 for k in range(16)]
        if name == "qpe":
            return [complex(0.5 if i in (0, 6, 9, 15) else 0) for i in range(16)]
        return [complex((11 if i in (6, 9) else -1) / 16) for i in range(16)]

    from qiskit import QuantumCircuit
    from qiskit.circuit.library import DiagonalGate, QFTGate
    from qiskit.quantum_info import Statevector

    qc = QuantumCircuit(4)
    if name == "qft":
        qc.x([0, 2])
        qc.append(QFTGate(4), range(4))
    elif name == "qpe":
        qc.h(range(4))
        # Eigenphase (2*low + high)/4 times the two-bit counter.
        for qubit, weight in ((2, 2), (3, 1)):
            for counter in (0, 1):
                qc.cp(2 * math.pi * weight * (1 << counter) / 4, counter, qubit)
        qc.append(QFTGate(2).inverse(), [0, 1])
    else:
        qc.h(range(4))
        marked = [
            -1 if (a + b < 4 and a * b % 4 == 2) else 1
            for a in range(4)
            for b in range(4)
        ]
        for _ in range(2):
            qc.append(DiagonalGate(marked), range(4))
            qc.h(range(4))
            qc.append(DiagonalGate([1] + [-1] * 15), range(4))
            qc.h(range(4))
    return list(Statevector.from_instruction(qc).data)


def check(
    name: str, device: Literal["cuda", "cpu"], use_qiskit: bool
) -> dict[str, object]:
    program = (
        synth.synthesize(fourier)
        if name == "qft"
        else qpe() if name == "qpe" else grover()
    ).to_device(device)
    plan = program.execution
    steps = tuple(op for layer in plan.layers for op in layer.instructions)
    idx, amps = sparse_state(steps, 4, torch.device(plan.device), torch.complex128, 16)
    full = torch.zeros(16, dtype=torch.complex128, device=plan.device)
    full[idx] = amps
    oracle = torch.tensor(reference(name, use_qiskit), dtype=torch.complex128)
    torch.testing.assert_close(full.cpu(), oracle, rtol=0, atol=1e-10)
    torch.testing.assert_close(
        oracle,
        torch.tensor(reference(name, False), dtype=torch.complex128),
        rtol=0,
        atol=1e-10,
    )
    registers = tuple(program.registers)
    auto = program.auto_probabilities(registers=registers)
    sparse = program.sparse_probabilities(registers=registers)
    for k, amp in enumerate(oracle):
        key = (k,) if name == "qft" else (k >> 2, k & 3)
        for result in (auto, sparse):
            if not math.isclose(
                result.get(key, 0.0),
                float(amp.abs().square()),
                rel_tol=0,
                abs_tol=1e-10,
            ):
                raise ValueError(f"{name} marginal mismatch")
    return {
        "algorithm": name,
        "device": str(full.device),
        "gates": len(steps),
        "auto_path": auto.diagnostics["execution_path"],
        "max_amplitude_error": float((full.cpu() - oracle).abs().max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qiskit", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    version = None
    if args.qiskit:
        import qiskit

        version = qiskit.__version__
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "qiskit": version,
                "cases": [
                    check(n, args.device, args.qiskit) for n in ("qft", "qpe", "grover")
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
