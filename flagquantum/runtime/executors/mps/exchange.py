"""Forward-only tensor shapes for fixed ownership and zero cutoff."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from flagquantum.core.ir.circuit import Instruction

_Shape = tuple[int, int, int, int]


@dataclass
class ForwardExchange:
    """Only rank-local shapes. Treat the plan as read-only after construction."""

    refine_start: int | None = None
    gates: dict[int, tuple[_Shape, _Shape]] = field(default_factory=dict)
    left_sweep: dict[int, _Shape] = field(default_factory=dict)
    right_sweep: dict[int, _Shape] = field(default_factory=dict)


def plan_exchange(
    instructions: Sequence[Instruction],
    owners: Mapping[int, int],
    rank: int,
    *,
    batch: int,
    cap: int | None,
    structural: bool,
    expand: bool,
    center: int,
    inward: bool,
    refine: bool = False,
    right_solve_cut: int | None = None,
    cycle: range = range(0),
) -> ForwardExchange:
    """Replay reduced factor sizes from product input, including rectangular QR.

    The caller validates adjacency. Only the middle width changes at each
    gate. The remote site travels to the solver and returns with its
    updated middle width. Independent gate lookahead preserves this recurrence.
    """
    plan = ForwardExchange()
    n = len(owners)
    target = int(center)
    if not 0 <= target < n:
        raise ValueError(f"canonical center must be in [0, {n - 1}]")
    wide_cuts: set[int] = set()
    widths = [1] * (n + 1)
    cuts = {
        q
        for q in range(1, n)
        if owners[q - 1] != owners[q] and rank in (owners[q - 1], owners[q])
    }
    for index, gate in enumerate(instructions):
        if len(gate.wires) == 1:
            continue
        q = max(gate.wires)
        old = widths[q]
        if expand:
            widths[q] = 2 * old
            continue
        outer = widths[q + 1]
        kept = 2 * min(widths[q - 1], outer)
        if cap is not None:
            kept = min(kept, cap)
        if structural:
            kept = min(kept, 2 * old)
        # Apply the same verified window on *every* bond. Narrowing a
        # local split can change a later remote payload and the QR sweep.
        if cycle and index in cycle:
            kept = min(kept, 4)
        # Newly saturated cuts often have poorly separated small modes.
        # Use global gate indices so all ranks switch at the same point.
        if (
            refine
            and structural
            and cap == 64
            and plan.refine_start is None
            and widths[q - 1] == outer == cap
        ):
            if q in wide_cuts:
                plan.refine_start = index
            wide_cuts.add(q)
        widths[q] = kept
        if q in cuts:
            if q == right_solve_cut:
                rows = widths[q - 1]
                plan.gates[index] = ((batch, rows, 2, old), (batch, rows, 2, kept))
            else:
                plan.gates[index] = ((batch, old, 2, outer), (batch, kept, 2, outer))
    for q in range(1, (target if inward else n - 1) + 1):
        old = widths[q]
        widths[q] = min(old, 2 * widths[q - 1])
        if q in cuts:
            plan.left_sweep[q - 1] = (batch, widths[q], old, 1)
    for q in range(n - 1, target, -1):
        old = widths[q]
        widths[q] = min(old, 2 * widths[q + 1])
        if q in cuts:
            plan.right_sweep[q] = (batch, old, widths[q], 1)
    return plan
