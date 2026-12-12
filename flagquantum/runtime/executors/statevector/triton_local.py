"""Single-device Triton execution on CUDA and FlagOS."""

from __future__ import annotations

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.operators.schema import canonical_opcode
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.statevector.triton_program import evolve_matrix_program


def execute_local_triton(
    program: CircuitIR, *, device: str, precision: str
) -> torch.Tensor:
    matrices = tuple(
        gate_matrix(
            item, bsz=1, device=device, dtype=getattr(torch, precision)
        ).reshape(2 ** len(item.wires), -1)
        for item in program.instructions
    )
    return evolve_matrix_program(
        matrices,
        qubits=tuple(tuple(item.wires) for item in program.instructions),
        n_qubits=program.n_wires,
        device=device,
        gate_names=tuple(
            canonical_opcode(item.name) if item.matrix is None else ""
            for item in program.instructions
        ),
    )
