"""Phase-sensitive small algorithm oracles for automatic and sparse readout."""

import argparse
import cmath
import json
import math
from typing import Literal

import torch

from examples.synthesis.algorithms.foundational.bernstein_vazirani.main import (
    build_program as bv,
)
from examples.synthesis.algorithms.foundational.deutsch_jozsa.main import (
    main as balanced,
)
from examples.synthesis.algorithms.foundational.simon.main import build_program as simon
from examples.synthesis.algorithms.search_and_optimization.qaoa.qaoa_max_cut.main import (
    DEFAULT_PARAMS,
)
from examples.synthesis.algorithms.search_and_optimization.qaoa.qaoa_max_cut.main import (
    build_program as maxcut,
)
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


WIDTHS = {
    "qft": 4,
    "qpe": 4,
    "grover": 4,
    "bv": 5,
    "deutsch_jozsa": 3,
    "simon": 10,
    "maxcut": 5,
}
_EDGES = ((0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4))


def _cut(value: int) -> int:
    return sum(((value >> a) ^ (value >> b)) & 1 for a, b in _EDGES)


def _maxcut_state() -> list[complex]:
    state = [complex(32**-0.5)] * 32
    for gamma, beta in zip(DEFAULT_PARAMS[:4], DEFAULT_PARAMS[4:], strict=True):
        state = [z * cmath.exp(1j * gamma * _cut(i) / 6) for i, z in enumerate(state)]
        for bit in range(5):
            state = [
                math.cos(beta / 2) * z - 1j * math.sin(beta / 2) * state[i ^ (1 << bit)]
                for i, z in enumerate(state)
            ]
    return state


def _simon_amplitude(word: int) -> complex:
    frequency, output = divmod(word, 32)
    return complex(
        sum(
            (-1) ** ((x & frequency).bit_count())
            for x in range(32)
            if min(x, x ^ 6) == output
        )
        / 32
    )


def build(name: str) -> synth.Program:
    factories = {
        "qft": lambda: synth.synthesize(fourier),
        "qpe": qpe,
        "grover": grover,
        "bv": bv,
        "deutsch_jozsa": lambda: synth.synthesize(balanced),
        "simon": simon,
        "maxcut": maxcut,
    }
    return factories[name]()


def reference(name: str, use_qiskit: bool) -> list[complex]:
    width = WIDTHS[name]
    if not use_qiskit:
        if name == "bv":
            return [complex(i == 13) for i in range(32)]
        if name == "deutsch_jozsa":
            return [complex(-1 if i == 4 else 0) for i in range(8)]
        if name == "simon":
            return [_simon_amplitude(i) for i in range(1024)]
        if name == "maxcut":
            return _maxcut_state()
        if name == "qft":
            return [cmath.exp(2j * math.pi * 5 * k / 16) / 4 for k in range(16)]
        if name == "qpe":
            return [complex(0.5 if i in (0, 6, 9, 15) else 0) for i in range(16)]
        return [complex((11 if i in (6, 9) else -1) / 16) for i in range(16)]

    from qiskit import QuantumCircuit
    from qiskit.circuit.library import DiagonalGate, QFTGate
    from qiskit.quantum_info import Statevector

    qc = QuantumCircuit(width)
    if name == "bv":
        qc.h(range(5))
        qc.z([0, 2, 3])
        qc.h(range(5))
    elif name == "deutsch_jozsa":
        qc.h(range(3))
        qc.global_phase = math.pi
        qc.z(2)
        qc.h(range(3))
    elif name == "simon":
        qc.h(range(5, 10))
        # min(x,x XOR 6) clears bit 2 and toggles bit 1 when bit 2 was set.
        for target in (0, 1, 3, 4):
            qc.cx(target + 5, target)
        qc.cx(7, 1)
        qc.h(range(5, 10))
    elif name == "maxcut":
        qc.h(range(5))
        for gamma, beta in zip(DEFAULT_PARAMS[:4], DEFAULT_PARAMS[4:], strict=True):
            for a, b in _EDGES:
                qc.cx(a, b)
                qc.p(gamma / 6, b)
                qc.cx(a, b)
            qc.rx(beta, range(5))
    elif name == "qft":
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
    program = build(name).to_device(device)
    width = WIDTHS[name]
    if program.circuit.n_wires != width:
        raise ValueError("unexpected algorithm width")
    plan = program.execution
    steps = tuple(op for layer in plan.layers for op in layer.instructions)
    idx, amps = sparse_state(
        steps, width, torch.device(plan.device), torch.complex128, 1 << width
    )
    full = torch.zeros(1 << width, dtype=torch.complex128, device=plan.device)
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
        key = tuple(
            sum(
                ((k >> (width - 1 - wire)) & 1) << i
                for i, wire in enumerate(reversed(program.registers[reg]))
            )
            for reg in registers
        )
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
        "width": width,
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
                "cases": [check(n, args.device, args.qiskit) for n in WIDTHS],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
