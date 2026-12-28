"""Depth-first sampling with one state per populated measurement history."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch

from flagquantum.circuit import Circuit
from flagquantum.core.classical.control import (
    instruction_condition_clauses,
    validate_classical_control,
)
from flagquantum.core.classical.dataflow import parse_classical_xor
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.instruction import _apply_instruction
from flagquantum.simulation.statevector.operations import _bits_from_indices


@dataclass(frozen=True)
class BranchSamples:
    """Final shot rows and register values, without a statevector per shot."""

    samples: torch.Tensor
    classical_bits: torch.Tensor
    populated_leaves: int
    gate_applications: int
    peak_pending_states: int


def _split(
    state: torch.Tensor, rows: torch.Tensor, qubit: int, generator: torch.Generator
) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
    shaped = state.reshape(2**qubit, 2, -1)
    weights = shaped.abs().square().sum(dim=(0, 2))
    outcomes = torch.multinomial(
        weights, len(rows), replacement=True, generator=generator
    )
    for bit in (0, 1):
        selected = rows[outcomes == bit]
        if selected.numel():
            branch = torch.zeros_like(shaped)
            branch[:, bit, :] = shaped[:, bit, :] / weights[bit].sqrt()
            yield bit, selected, branch.reshape_as(state)


@torch.no_grad()
def sample_branches(circuit: Circuit, *, shots: int, seed: int) -> BranchSamples:
    """Sample one bound noiseless circuit without materializing per-shot states.

    Active shots share each unitary prefix until their measurement histories
    differ. Register columns use classical indices, with -1 for unwritten bits.
    Differentiation, external callbacks and noisy trajectories are unsupported.
    """
    if type(shots) is not int or shots < 1:
        raise ValueError("shots must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    if circuit.bsz != 1 or circuit.is_parameterized():
        raise ValueError("expected a bound batch-one circuit")
    instructions = circuit.to_ir().instructions
    n = circuit.n_qubits
    width = validate_classical_control(instructions, n_qubits=n)
    for op in instructions:
        if op.matrix is not None or any(
            isinstance(x, torch.Tensor) and x.requires_grad for x in op.params.values()
        ):
            raise ValueError("use detached parameters and native gates")
    device = circuit.device
    generator = torch.Generator(device=device).manual_seed(seed)
    samples = torch.empty((shots, n), dtype=torch.long, device=device)
    records = torch.full((shots, width), -1, dtype=torch.long, device=device)
    stack = [
        (0, circuit.initial_state(), torch.arange(shots, device=device), [-1] * width)
    ]
    leaves = applications = 0
    peak = 1
    while stack:
        start, state, rows, register = stack.pop()
        for index in range(start, len(instructions)):
            op = instructions[index]
            clauses = instruction_condition_clauses(op)
            if clauses and not any(
                all(register[q] == v for q, v in clause) for clause in clauses
            ):
                continue
            if op.name == "classical_xor":
                xor = parse_classical_xor(op)
                register[xor.target] = xor.evaluate(register)
            elif op.name in ("measure", "reset"):
                for bit, selected, collapsed in _split(
                    state, rows, op.wires[0], generator
                ):
                    child = register.copy()
                    if op.name == "measure":
                        child[op.metadata["classical_bit"]] = bit
                    elif bit:
                        collapsed = _apply_instruction(
                            collapsed, Instruction("x", op.wires), n_wires=n
                        )
                        applications += 1
                    stack.append((index + 1, collapsed, selected, child))
                peak = max(peak, len(stack))
                break
            else:
                state = _apply_instruction(state, op, n_wires=n)
                applications += 1
        else:
            leaves += 1
            outcomes = torch.multinomial(
                state.abs().square().flatten(),
                len(rows),
                replacement=True,
                generator=generator,
            )
            samples[rows] = _bits_from_indices(outcomes, n)
            records[rows] = torch.tensor(register, dtype=torch.long, device=device)
    return BranchSamples(samples, records, leaves, applications, peak)
