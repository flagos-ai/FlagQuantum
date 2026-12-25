"""Slice work partitioning for Triton tensor-network contractions."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from flagquantum.simulation.kernels.real_imag import _CanonicalBMMLayout

Path = tuple[tuple[int, int], ...]
# Stable tensor IDs let each disjoint subtree run at its own frequency.
_Op = tuple[int, int, int]


@dataclass(frozen=True)
class SliceWork:
    shared: tuple[_Op, ...]
    packed: tuple[_Op, ...]
    serial: tuple[_Op, ...]
    lanes: int
    packed_inputs: frozenset[int]
    packed_outputs: frozenset[int]


def _slice_work(
    path: Path,
    layouts: tuple[_CanonicalBMMLayout, ...],
    axes: tuple[tuple[int, int, int], ...],
    slices: int,
    limit: int,
    lanes: int,
) -> SliceWork:
    """Partition a binary tree into reusable, batchable and per-slice work."""
    if lanes < 1 or slices % lanes:
        raise ValueError("slice batch must divide the slice count")
    live = list(range(len(path) + 1))
    dependent = {node for node, _, _ in axes}
    serial_nodes = set()
    shared, packed, serial = [], [], []
    packed_inputs: set[int] = set()
    packed_outputs = set()
    for step, ((i, j), layout) in enumerate(zip(path, layouts, strict=True)):
        a, b = live[i], live[j]
        result = len(path) + 1 + step
        op = (a, b, result)
        live.pop(max(i, j))
        live.pop(min(i, j))
        live.append(result)
        if a not in dependent and b not in dependent:
            shared.append(op)
            continue
        dependent.add(result)
        batch, m, n = layout[2]
        k = prod(layout[5][2])
        # Keep packed inputs, copies and outputs inside the pair budget.
        size = lanes * batch * max(m * k, k * n, m * n)
        if (
            step < len(path) - 1
            and lanes > 1
            and a not in serial_nodes
            and b not in serial_nodes
            and size <= min(limit, 2**16)
            and lanes * batch <= 65535
        ):
            packed.append(op)
            packed_inputs.update((a, b))
            packed_outputs.add(result)
        else:
            serial.append(op)
            serial_nodes.add(result)
    return SliceWork(
        tuple(shared),
        tuple(packed),
        tuple(serial),
        lanes,
        frozenset(packed_inputs - packed_outputs),
        frozenset(packed_outputs - packed_inputs),
    )
