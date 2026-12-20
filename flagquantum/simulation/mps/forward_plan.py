"""Conservative bond-shape propagation for capped forward execution."""

from __future__ import annotations

from collections.abc import Iterable

from flagquantum.core.ir.circuit import Instruction


def cap_may_bind(
    instructions: Iterable[Instruction], bonds: tuple[int, ...], cap: int
) -> bool:
    """Predict whether any adjacent split, including routing, could discard rank.

    Each physical dimension is two. The full reduced factor size depends only
    on the two outer bonds. Do not use numerical rank or inspect device data.
    """
    widths = [1, *bonds, 1]
    n = len(widths) - 1

    def split(site: int) -> bool:
        width = 2 * min(widths[site], widths[site + 2])
        widths[site + 1] = width
        return width > cap

    for gate in instructions:
        if len(gate.wires) == 1:
            continue
        if len(gate.wires) != 2:
            return True
        left, right = sorted(gate.wires)
        if not 0 <= left < right < n:
            return True
        # Test the exact route in apply_two_remote: move right next to left,
        # split the gate, then undo routing in reverse order.
        for site in range(right - 1, left, -1):
            if split(site):
                return True
        if split(left):
            return True
        for site in range(left + 1, right):
            if split(site):
                return True
    return False
