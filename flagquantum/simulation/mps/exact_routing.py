"""Reuse physical qubit positions between untruncated local MPS gates."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.operators.schema import get_operator_schema

from ..gate_matrix import gate_matrix
from ..kernels.dispatch import _opt_in_environment_flag
from .state import MPSState
from .training_policy import _auto_enabled, cuda_stream_is_capturing


@dataclass(frozen=True)
class ExactRoute:
    start: int
    steps: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    restore: tuple[int, ...]
    saved: int


def _center(
    order: list[int], left: int, right: int, upcoming: Sequence[tuple[int, ...]]
) -> int:
    """Prefer placements that shorten the next few interactions."""
    if right == left + 1:
        return left
    interior = order[left + 1 : right]
    endpoints = [order[left], order[right]]

    def score(center: int) -> int:
        offset = center - left
        layout = (
            order[:left]
            + interior[:offset]
            + endpoints
            + interior[offset:]
            + order[right + 1 :]
        )
        return sum(
            (5 - k) * abs(layout.index(a) - layout.index(b))
            for k, (a, b) in enumerate(upcoming)
        )

    return min(range(left, right), key=score)


def _plan(
    instructions: tuple[Instruction, ...],
    qubits: int,
    start: int,
    pivot: int | None,
) -> ExactRoute:
    """Move endpoints inward and account for all final ordering swaps."""
    order = list(range(qubits))
    steps = []
    saved = 0
    upcoming: list[tuple[int, ...]] = (
        [g.wires for g in instructions[start:] if len(g.wires) == 2]
        if pivot is None
        else []
    )
    pair_index = 0
    for gate in instructions[start:]:
        positions = tuple(order.index(q) for q in gate.wires)
        route: tuple[int, ...] = ()
        if len(positions) == 2:
            left, right = sorted(positions)
            pair_index += 1
            center = (
                _center(order, left, right, upcoming[pair_index : pair_index + 5])
                if pivot is None
                else left + (right - left - 1) * pivot // 2
            )
            route = (*range(left, center), *range(right - 1, center, -1))
            for i in route:
                order[i], order[i + 1] = order[i + 1], order[i]
            positions = tuple(order.index(q) for q in gate.wires)
            saved += 2 * (abs(gate.wires[1] - gate.wires[0]) - 1) - len(route)
        steps.append((route, positions))

    restore = []
    for target in range(qubits):
        for bond in range(order.index(target) - 1, target - 1, -1):
            order[bond], order[bond + 1] = order[bond + 1], order[bond]
            restore.append(bond)
    return ExactRoute(start, tuple(steps), tuple(restore), saved - len(restore))


def exact_route(
    instructions: tuple[Instruction, ...], state: MPSState
) -> ExactRoute | None:
    """Require the worst-case Schmidt rank even after a layout change.

    A cap covering ``2 ** (n // 2)`` cannot bind under any qubit permutation.
    Balanced full-rank factorizations may therefore change the tensor gauge
    without changing the represented state or introducing truncation.
    """
    cap = state.config.max_bond
    n = state.n_qubits
    if (
        cap is None
        or cap <= 0
        or int(cap).bit_length() <= n // 2
        or state.config.cutoff != 0
        or state.bsz != 1
        or torch.is_grad_enabled()
        or state.dtype != torch.complex64
        or not (
            (_auto_enabled(state.device) and 8 <= n <= 12)
            if os.getenv("FQ_MPS_EXACT_ROUTE", "auto") == "auto"
            else _opt_in_environment_flag("FQ_MPS_EXACT_ROUTE")
        )
        or (state.device.type == "cuda" and cuda_stream_is_capturing(state.device))
        or any(d != 1 for d in state.bond_dims)
    ):
        return None
    start = next(
        (
            index
            for index, gate in enumerate(instructions)
            if len(gate.wires) == 2 and abs(gate.wires[0] - gate.wires[1]) > 1
        ),
        None,
    )
    if start is None:
        return None
    for gate in instructions[start:]:
        schema = get_operator_schema(gate.name)
        if (
            len(gate.wires) not in (1, 2)
            or gate.metadata
            or getattr(gate, "parameter_slots", {})
            or not all(0 <= q < n for q in gate.wires)
            or len(set(gate.wires)) != len(gate.wires)
            or not (
                (
                    gate.matrix is None
                    and schema is not None
                    and schema.semantic_kind == "unitary"
                    and schema.arity == len(gate.wires)
                    and set(gate.params) == set(schema.parameters)
                )
                or (
                    isinstance(gate.matrix, torch.Tensor)
                    and gate.matrix.shape == (2 ** len(gate.wires),) * 2
                    and not gate.matrix.requires_grad
                    and gate.matrix.layout == torch.strided
                )
            )
        ):
            return None
    best = max(
        (_plan(instructions, n, start, p) for p in (0, 1, 2, None)),
        key=lambda x: x.saved,
    )
    # Avoid trading cheap unpermuted gates for planning overhead on sparse routes.
    original = sum(
        2 * (abs(g.wires[0] - g.wires[1]) - 1)
        for g in instructions[start:]
        if len(g.wires) == 2
    )
    if best.saved < 8 or 5 * best.saved < original:
        return None
    expected = (
        torch.eye(4, dtype=state.dtype, device=state.device)
        .reshape(2, 2, 4)
        .transpose(0, 1)
        .reshape(4, 4)
    )
    if not torch.equal(state._fixed_gate_matrix("swap"), expected):
        return None
    return best


def run_exact_route(
    instructions: tuple[Instruction, ...], state: MPSState, plan: ExactRoute
) -> None:
    """Preserve gate order and restore the public logical order before return."""
    for gate, (swaps, sites) in zip(
        instructions[plan.start :], plan.steps, strict=True
    ):
        for bond in swaps:
            state.apply_swap(bond)
        matrix = gate_matrix(gate, bsz=1, device=state.device, dtype=state.dtype)
        if len(sites) == 1:
            state.apply_one(matrix, sites[0])
        else:
            state.apply_two(matrix, min(sites), reverse=sites[0] > sites[1])
    for bond in plan.restore:
        state.apply_swap(bond)
    state.saved_routing_swaps += plan.saved
