"""Scoped, rank-local shape reuse for fixed eager MPS forwards."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.mps.expansion_graph import ExpansionGraph

from .exchange import ForwardExchange


@dataclass(frozen=True)
class _Schedule:
    indices: tuple[int, ...]
    remote: int
    expand: bool
    balanced: bool
    structural: bool
    exchange: ForwardExchange | None


@dataclass
class _ScheduleCache:
    key: tuple[object, ...] | None = None
    plan: _Schedule | None = None
    hits: int = 0
    builds: int = 0
    expansion: ExpansionGraph | None = None

    def lookup(self, key: tuple[object, ...] | None) -> _Schedule | None:
        if key is None or key != self.key:
            return None
        self.hits += 1
        return self.plan


_SCHEDULE: ContextVar[_ScheduleCache | None] = ContextVar("mps_schedule", default=None)


@contextmanager
def _reuse_forward_schedule() -> Iterator[_ScheduleCache]:
    """Keep at most one topology. Optional graph storage is released on exit."""
    cache = _ScheduleCache()
    token = _SCHEDULE.set(cache)
    try:
        yield cache
    finally:
        cache.expansion = None
        cache.key = cache.plan = None
        _SCHEDULE.reset(token)


def _schedule_key(
    instructions: tuple[Instruction, ...],
    ownership: tuple[tuple[int, ...], ...],
    rank: int,
    batch: int,
    cap: int | None,
    expand: bool,
    center: int | None,
    inward: bool,
    solve_right: bool,
    *,
    cycle: range = range(0),
) -> tuple[object, ...] | None:
    """Recheck mutable attributes before reuse. CX and CZ have identical shapes."""
    if len(instructions) > 65536 or sum(map(len, ownership)) > 16384:
        return None
    topology = []
    prebuilt = False
    for gate in instructions:
        if type(gate) is not Instruction or gate.metadata.get("is_channel"):
            return None
        wires = gate.wires
        # With any prebuilt pair neither controlled expansion nor native
        # structural rank can apply. Other than the verified cycle, shapes
        # then depend only on wire order. Never retain the operand itself.
        if len(wires) == 2 and gate.name == "prebuilt":
            if (
                gate.params
                or gate.metadata
                or getattr(gate, "parameter_slots", ())
                or not isinstance(gate.matrix, torch.Tensor)
                or gate.matrix.shape != (4, 4)
                or gate.matrix.layout != torch.strided
                or not gate.matrix.is_complex()
            ):
                return None
            prebuilt = True
        elif len(wires) != 1 and (
            len(wires) != 2
            or gate.name not in ("cx", "cz")
            or gate.matrix is not None
            or gate.params
            or gate.metadata
            or getattr(gate, "parameter_slots", ())
        ):
            return None
        topology.append(wires)
    return (
        tuple(topology),
        prebuilt,
        cycle,
        ownership,
        rank,
        batch,
        cap,
        expand,
        center,
        inward,
        solve_right,
        os.getenv("FQ_MPS_FIXED_RANK_QR"),
        os.getenv("FQ_MPS_BALANCED_SVD"),
        os.getenv("FQ_MPS_STRUCTURAL_RANK"),
        os.getenv("FQ_MPS_REFINE_PROJECTION"),
    )
