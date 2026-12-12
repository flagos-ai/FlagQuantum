"""Local noiseless MPS numerical execution."""

from __future__ import annotations

import warnings
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction

from ..gate_matrix import gate_matrix
from .models import CompiledMPSProgram
from .state import MPSState


def _compose_one_qubit_matrices(
    new_matrix: torch.Tensor,
    current_matrix: torch.Tensor,
    *,
    bsz: int,
) -> torch.Tensor:
    if new_matrix.ndim == 2 and current_matrix.ndim == 2:
        return new_matrix @ current_matrix
    if new_matrix.ndim == 2:
        new_matrix = new_matrix.expand(int(bsz), -1, -1)
    if current_matrix.ndim == 2:
        current_matrix = current_matrix.expand(int(bsz), -1, -1)
    return torch.bmm(new_matrix, current_matrix)


def _apply_ccx_with_basis_controls(mps: MPSState, instruction: Instruction) -> bool:
    """Apply an exact Toffoli without routing if its control values prove the branch."""
    if (
        mps.device.type != "cpu"
        or instruction.name != "ccx"
        or instruction.matrix is not None
        or instruction.params
        or getattr(instruction, "parameter_slots", None)
        or instruction.metadata
        or len(instruction.wires) != 3
        or len(set(instruction.wires)) != 3
    ):
        return False
    first, second, target = instruction.wires
    for wire in (first, second, target):
        mps._validate_qubit(wire)
    controls = (mps.tensors[first], mps.tensors[second])
    if torch.is_grad_enabled() and any(site.requires_grad for site in controls):
        return False
    # A zero physical slice proves the control value even at nontrivial bonds.
    if any(not torch.count_nonzero(site[:, :, 1, :]).item() for site in controls):
        return True
    if any(torch.count_nonzero(site[:, :, 0, :]).item() for site in controls):
        return False
    mps.apply_one(mps._fixed_gate_matrix("x"), target)
    return True


def run_local_mps(
    ir: CircuitIR,
    mps: MPSState,
    *,
    parameter_bindings: tuple[torch.Tensor, ...] | None = None,
    program_cache: dict[tuple[Any, ...], Any] | None = None,
    fuse_single_qubit: bool = True,
    spatial_bucket: bool = True,
) -> MPSState:
    """Apply one validated IR to an initialized local MPS."""

    instructions = tuple(ir)
    signature = (
        mps.n_qubits,
        mps.bsz,
        str(mps.device),
        mps.dtype,
        mps.config.max_bond,
        float(mps.config.cutoff),
        bool(fuse_single_qubit),
    )
    program_key = ("mps", signature)
    program = None if program_cache is None else program_cache.get(program_key)
    if program is None:
        program = CompiledMPSProgram.compile(
            instructions,
            signature=signature,
            fuse_single_qubit=fuse_single_qubit,
        )
        if program_cache is not None:
            program_cache[program_key] = program

    warned_dense_fallback = False
    for operation in program.operations:
        group = operation.instruction_indices
        instruction = instructions[group[0]]
        if operation.kind == "dense_fallback":
            if _apply_ccx_with_basis_controls(mps, instruction):
                continue
            # The program labelled this operation before execution, and the state
            # applies it by expanding to the full dense state vector and
            # re-factorising, so the cost is 2**n rather than chi**3. Rule 3
            # requires that fallback to be reported rather than silent; warn once
            # per program so a long circuit does not flood the caller.
            if not warned_dense_fallback:
                warnings.warn(
                    f"MPS execution applies {len(instruction.wires)}-qubit "
                    f"instruction {instruction.name!r} by expanding the state to "
                    f"the full 2**{mps.n_qubits} dense vector and re-factorising; "
                    "bond dimension does not bound this step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                warned_dense_fallback = True
            mps.apply_instruction(instruction, parameter_bindings)
            continue
        if operation.kind == "adjacent_two_bucket":
            if not spatial_bucket:
                for index in group:
                    mps.apply_instruction(instructions[index], parameter_bindings)
                continue
            matrices = [
                gate_matrix(
                    instructions[index],
                    bsz=mps.bsz,
                    device=mps.device,
                    dtype=mps.dtype,
                    parameter_bindings=parameter_bindings,
                )
                for index in group
            ]
            mps.apply_two_bucket(
                matrices,
                [min(instructions[index].wires) for index in group],
            )
            continue
        if len(group) == 1:
            mps.apply_instruction(instruction, parameter_bindings)
            continue
        matrix = gate_matrix(
            instruction,
            bsz=mps.bsz,
            device=mps.device,
            dtype=mps.dtype,
            parameter_bindings=parameter_bindings,
        )
        for index in group[1:]:
            matrix = _compose_one_qubit_matrices(
                gate_matrix(
                    instructions[index],
                    bsz=mps.bsz,
                    device=mps.device,
                    dtype=mps.dtype,
                    parameter_bindings=parameter_bindings,
                ),
                matrix,
                bsz=mps.bsz,
            )
        mps.apply_one(matrix, int(instruction.wires[0]))
    return mps
