"""Exact product expansion for short real RY / directional CX chains."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR


def directions(ir: CircuitIR) -> tuple[bool, ...]:
    """Return one direction per layer or reject the entire program."""
    n = ir.n_wires
    if n not in (24, 26, 28, 30) or ir.measurements or ir.observables:
        return ()
    gates = ir.instructions
    stride = 2 * n - 1
    if len(gates) % stride or not 1 <= len(gates) // stride <= 4:
        return ()
    result = []
    for start in range(0, len(gates), stride):
        layer = gates[start : start + stride]
        if any(g.matrix is not None or g.metadata for g in layer):
            return ()
        for wire, g in enumerate(layer[:n]):
            angle = g.params.get("theta")
            if (
                g.name != "ry"
                or g.wires != (wire,)
                or len(g.params) != 1
                or type(angle) not in (int, float)
                or angle is None
                or not abs(angle) <= 1e6
            ):
                return ()
        forward = layer[n].wires == (0, 1)
        for i, g in enumerate(layer[n:]):
            pair = (i, i + 1) if forward else (n - 1 - i, n - 2 - i)
            if g.name != "cx" or g.wires != pair or g.params:
                return ()
        result.append(forward)
    return tuple(result)
