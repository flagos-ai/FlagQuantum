"""Contiguous ownership and sparse boundary dependencies of an RK4 hierarchy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..integrators import advance_interval
from .evolution import Problem
from .generator import Domain, Generator, hierarchy_links


@dataclass(frozen=True)
class Partition:
    start: int
    stop: int
    outgoing: tuple[int, ...]
    incoming: tuple[int, ...]
    indices: tuple[int, ...]
    domain: Domain

    @property
    def size(self) -> int:
        return self.stop - self.start


def partition(p: Problem, rank: int, world: int) -> Partition:
    """Each peer receives a needed block once, even for repeated links."""
    n = p.auxiliary_count
    if n < world:
        raise ValueError("each rank must own at least one hierarchy block")
    start = (rank * n + world - 1) // world
    stop = ((rank + 1) * n + world - 1) // world
    sends = [set() for _ in range(world)]
    receives = [set() for _ in range(world)]
    local = []
    for owner, parent, child, mode, count in hierarchy_links(
        p.mode_counts, p.max_tier, prefix=True
    ):
        i, j = parent * world // n, child * world // n
        if rank != i and rank != j:
            continue
        local.append((owner, parent, child, mode, count))
        if i != j:
            peer = j if rank == i else i
            sends[peer].add((parent if rank == i else child) - start)
            receives[peer].add(child if rank == i else parent)
    send = tuple(i for group in sends for i in sorted(group))
    halo = [i for group in receives for i in sorted(group)]
    lookup = {i: stop - start + j for j, i in enumerate(halo)}

    def index(i: int) -> int:
        return i - start if start <= i < stop else lookup[i]

    edges = [[] for _ in p.couplings]
    for owner, parent, child, mode, count in local:
        edges[owner].append((index(parent), index(child), mode, count))
    return Partition(
        start,
        stop,
        tuple(map(len, sends)),
        tuple(map(len, receives)),
        send,
        (stop - start + len(halo), edges),
    )


def evolve_local(
    p: Problem, part: Partition, exchange: Callable[[torch.Tensor], torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate owned rows only. Boundary data are refreshed at every RK stage."""
    gen = Generator(
        p.hamiltonian,
        p.couplings,
        p.mode_counts,
        p.coefficients,
        p.max_tier,
        p.collapse,
        part.domain,
    )
    indices = torch.tensor(part.indices, device=p.initial.device, dtype=torch.long)
    state = p.initial.new_zeros(part.size, *p.initial.shape)
    if part.start == 0:
        state[0] = p.initial

    def derivative(x: torch.Tensor) -> torch.Tensor:
        halo = exchange(x.index_select(0, indices))
        return gen(torch.cat((x, halo)))[: part.size].clone()

    physical = [state[0].clone()]
    for dt in p.times.diff():
        state, _ = advance_interval(
            derivative,
            state,
            dt,
            method=p.method,
            solve_tolerance=p.solve_tolerance,
            solve_max_iterations=1,
        )
        physical.append(state[0].clone())
    trajectory = torch.stack(physical)
    return trajectory, torch.isfinite(state).all() & torch.isfinite(trajectory).all()
