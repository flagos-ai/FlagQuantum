"""Bounded exact cut for literal rotations and common-target CX groups."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR
from functools import lru_cache

from .auto_cut import Cut


def select_complex(ir: CircuitIR) -> Cut | None:
    topology = []
    for g in ir.instructions:
        if (
            g.matrix is not None
            or g.metadata
            or any(not 0 <= w < ir.n_wires for w in g.wires)
        ):
            return None
        if g.name in ("rx", "ry", "rz") and len(g.wires) == 1:
            angle = g.params.get("theta")
            if (
                len(g.params) != 1
                or type(angle) not in (int, float)
                or angle is None
                or not abs(angle) <= 1e6
            ):
                return None
        elif (
            g.name != "cx" or len(g.wires) != 2 or g.params or g.wires[0] == g.wires[1]
        ):
            return None
        topology.append(tuple(g.wires))
    return _complex_plan(ir.n_wires, tuple(topology))


@lru_cache(maxsize=128)
def _complex_plan(n: int, topology: tuple[tuple[int, ...], ...]) -> Cut | None:
    # Consecutive CXs with one target commute. Duplicate controls cancel.
    groups: list[tuple[int, set[int] | None]] = []
    for wires in topology:
        if len(wires) == 1:
            groups.append((wires[0], None))
        else:
            c, t = wires
            if not groups or groups[-1][0] != t or groups[-1][1] is None:
                groups.append((t, set()))
            controls_at_target = groups[-1][1]
            assert controls_at_target is not None
            controls_at_target.symmetric_difference_update((c,))
    best = None
    score = float("inf")
    for split in range(max(10, n - 16), min(16, n - 10) + 1):
        masks = [1 << ((split if w < split else n) - w - 1) for w in range(n)]
        sizes = (1 << split, 1 << (n - split))
        paths = 1
        work = ordinal = 0
        steps = []
        for target, controls in groups:
            side = int(target >= split)
            if controls is None:
                steps.append((side, masks[target], 0, "rotation", ordinal))
                ordinal += 1
                work += paths * sizes[side]
                continue
            local = remote = 0
            for c in controls:
                if (c >= split) == (target >= split):
                    local |= masks[c]
                else:
                    remote |= masks[c]
            if local:
                steps.append((side, masks[target], local, "parity", 0))
                work += paths * sizes[side]
            if remote:
                if paths >= 4:
                    break
                # The remote controls contribute one parity bit irrespective
                # of their number. Split the control factor into even/odd rows.
                steps.append((1 - side, 0, remote, "split", 0))
                steps.append((side, masks[target], 0, "flip", 0))
                paths *= 2
                work += paths * sum(sizes)
        else:
            cost = work + paths * sum(sizes)
            if ordinal and cost <= 1 << n and cost < score:
                score = cost
                best = Cut(split, paths, tuple(steps), complex_path=True)
    return best
