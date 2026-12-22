"""Reuse physical wire positions between untruncated local MPS gates."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from flagquantum.core.ir.circuit import Instruction

from ..gate_matrix import gate_matrix
from ..kernels.dispatch import _opt_in_environment_flag
from .state import MPSState, _balanced_forward
from .training_policy import _auto_enabled


@dataclass(frozen=True)
class ExactRoute:
    start: int
    steps: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    restore: tuple[int, ...]
    saved: int
    initial: tuple[int, ...] = ()


def _center(
    order: list[int],
    left: int,
    right: int,
    upcoming: list[tuple[int, ...]],
    coordinates: tuple[int, ...] | None = None,
) -> int:
    """Prefer placements that shorten the next few interactions."""
    if right == left + 1:
        return left
    distance = coordinates or range(len(order))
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
            (5 - k) * abs(distance[layout.index(a)] - distance[layout.index(b)])
            for k, (a, b) in enumerate(upcoming)
        )

    return min(range(left, right), key=score)


def _plan(
    instructions: tuple[Instruction, ...],
    wires: int,
    start: int,
    pivot: int | None,
    *,
    coordinates: tuple[int, ...] | None = None,
) -> ExactRoute:
    """Move endpoints inward and account for all final ordering swaps."""
    order = list(range(wires))
    steps = []
    saved = 0
    upcoming = (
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
                _center(
                    order,
                    left,
                    right,
                    upcoming[pair_index : pair_index + 5],
                    coordinates,
                )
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
    for target in range(wires):
        for bond in range(order.index(target) - 1, target - 1, -1):
            order[bond], order[bond + 1] = order[bond + 1], order[bond]
            restore.append(bond)
    return ExactRoute(start, tuple(steps), tuple(restore), saved - len(restore))


def _reverse_plan(
    topology: tuple[tuple[int, ...], ...],
    wires: int,
    *,
    coordinates: tuple[int, ...] | None = None,
) -> ExactRoute:
    """Work back from the public output order to a free product layout.

    Keep only one path per layout. The stored path is a linked list of
    forward steps. Swaps needed to bring a pair together in reverse are
    undone *after* applying that gate in forward execution.
    """
    identity = tuple(range(wires))
    distance = coordinates or identity
    pairs = [w for w in reversed(topology) if len(w) == 2]
    baseline = sum(2 * (abs(a - b) - 1) for a, b in pairs)
    beam = {identity: (0, None)}
    index = 0
    for targets in reversed(topology):
        if len(targets) == 1:
            beam = {
                order: (cost, ((order.index(targets[0]),), (), path))
                for order, (cost, path) in beam.items()
            }
            continue
        index += 1
        upcoming = pairs[index : index + 4]
        candidates = {}
        a, b = targets
        for order, (cost, path) in beam.items():
            x, y = order.index(a), order.index(b)
            left, right = sorted((x, y))
            interior = order[left + 1 : right]
            endpoints = (order[left], order[right])
            for mid in range(left, right):
                k = mid - left
                layout = (
                    order[:left]
                    + interior[:k]
                    + endpoints
                    + interior[k:]
                    + order[right + 1 :]
                )
                value = cost + distance[right] - distance[left]
                if layout in candidates and candidates[layout][0] <= value:
                    continue
                sites = (mid, mid + 1) if x < y else (mid + 1, mid)
                undo = (*range(mid + 1, right), *range(mid - 1, left - 1, -1))
                candidates[layout] = value, (sites, undo, path)

        def score(layout):
            future = sum(
                (4 - j) * abs(distance[layout.index(u)] - distance[layout.index(v)])
                for j, (u, v) in enumerate(upcoming)
            )
            return 4 * candidates[layout][0] + future

        beam = {k: candidates[k] for k in sorted(candidates, key=score)[:8]}
    initial = min(beam, key=lambda key: beam[key][0])
    path = beam[initial][1]
    steps = []
    swaps = ()
    saved = baseline
    while path is not None:
        sites, undo, path = path
        steps.append((swaps, sites))
        saved -= len(undo)
        swaps = undo
    return ExactRoute(0, tuple(steps), swaps, saved, initial)


@lru_cache(maxsize=64)
def _product_plan(
    topology: tuple[tuple[int, ...], ...], wires: int
) -> ExactRoute:
    """Cache only small topologies. Gates and product factors stay live."""
    return _reverse_plan(topology, wires)


def exact_route(
    instructions: tuple[Instruction, ...], state: MPSState
) -> ExactRoute | None:
    """Require the worst-case Schmidt rank even after a change of layout."""
    cap = state.config.max_bond
    n = state.n_qubits
    if (
        cap is None
        or cap <= 0
        or int(cap).bit_length() <= n // 2
        or state.config.cutoff != 0
        or state.bsz != 1
        or torch.is_grad_enabled()
        or _balanced_forward(state.config, state._cap_may_bind)
        or state.dtype != torch.complex64
        or not (
            (_auto_enabled(state.device) and 8 <= n <= 12)
            if os.getenv("FQ_MPS_EXACT_ROUTE", "auto") == "auto"
            else _opt_in_environment_flag("FQ_MPS_EXACT_ROUTE")
        )
        or (state.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        or any(d != 1 for d in state.bond_dims)
    ):
        return None
    start = None
    for index, gate in enumerate(instructions):
        if (
            len(gate.wires) not in (1, 2)
            or gate.metadata
            or gate.params
            or getattr(gate, "parameter_slots", ())
            or not all(0 <= q < n for q in gate.wires)
            or len(set(gate.wires)) != len(gate.wires)
            or not (
                (gate.matrix is None and gate.name in ("cx", "cz"))
                or (
                    isinstance(gate.matrix, torch.Tensor)
                    and gate.matrix.shape == (2 ** len(gate.wires),) * 2
                    and not gate.matrix.requires_grad
                    and gate.matrix.layout == torch.strided
                )
            )
        ):
            return None
        if (
            start is None
            and len(gate.wires) == 2
            and abs(gate.wires[0] - gate.wires[1]) > 1
        ):
            start = index
    if start is None:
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
    # Limit automatic search to measured widths and substantial swap work.
    # An explicit switch is also useful for CPU correctness comparisons.
    automatic = os.getenv("FQ_MPS_REVERSE_ROUTE", "auto") == "auto"
    if (
        8 <= n <= 12
        and len(instructions) <= 512
        and (
            (original >= 64 and _auto_enabled(state.device))
            if automatic
            else _opt_in_environment_flag("FQ_MPS_REVERSE_ROUTE")
        )
    ):
        first = next(i for i, g in enumerate(instructions) if len(g.wires) == 2)
        topology = tuple(tuple(g.wires) for g in instructions[first:])
        candidate = _product_plan(topology, n)
        if candidate.saved - best.saved >= (6 if automatic else 1):
            best = replace(candidate, start=first)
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
    if plan.initial:
        if any(d != 1 for d in state.bond_dims):
            raise ValueError("Reverse routing requires a product input")
        state.tensors = [state.tensors[i] for i in plan.initial]
        if state.orthogonality_center is not None:
            state.orthogonality_center = plan.initial.index(state.orthogonality_center)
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
