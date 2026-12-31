"""Contiguous ownership and sparse boundary dependencies of an RK4 hierarchy."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal
from weakref import WeakValueDictionary

import torch

from ..integrators import advance_interval
from ..integrators.adaptive import RK4Interval, adaptive_interval
from .evolution import Capture, PreparedRK4, Problem, Step
from .generator import Domain, Generator
from .graded import block_count
from .parity import ParityAction, ParityLayout, pack_operator, unpack_blocks


@dataclass(frozen=True)
class Partition:
    start: int
    stop: int
    outgoing: tuple[int, ...]
    incoming: tuple[int, ...]
    indices: tuple[int, ...]
    domain: Domain
    needs_vacuum: bool
    graded: bool = False

    @property
    def size(self) -> int:
        return self.stop - self.start


def _remainders(rows: torch.Tensor, modes: int, tier: int) -> Iterator[torch.Tensor]:
    """Decode remaining occupation budgets, largest suffix first."""
    residual = math.comb(modes + tier, tier) - 1 - rows
    for k in range(modes, 0, -1):
        table = rows.new_tensor([math.comb(k + r - 1, k) for r in range(tier + 1)])
        digit = torch.searchsorted(table, residual, right=True) - 1
        residual = residual - table[digit]
        yield digit


def direct_domain(p: Problem) -> Domain:
    """Build all edges in the public tier / combinations-with-replacement order."""
    n = p.auxiliary_count
    rows = torch.arange(n, device="cpu")
    owners = [i for i, size in enumerate(p.mode_counts) for _ in range(size)]
    modes = len(owners)
    # Put unoccupied capacity first, then the physical modes. Reversing
    # lexicographic order now visits lower tiers and earlier mode IDs first.
    remaining = _remainders(n - 1 - rows, modes, p.max_tier)
    groups: list[list[torch.Tensor]] = [[] for _ in p.couplings]
    r = next(remaining)
    shift = torch.zeros_like(rows)
    for mode, owner in enumerate(owners):
        k = modes - mode
        suffix = next(remaining) if k > 1 else torch.zeros_like(r)
        count = r - suffix
        # Lowering this mode decrements every enclosing suffix rank term
        # C(k+r-1,k). Pascal's identity gives its change for r >= 1.
        delta = rows.new_tensor(
            [0] + [math.comb(k + i - 2, k - 1) for i in range(1, p.max_tier + 1)]
        )
        shift += delta[r]
        r = suffix
        child = rows[count > 0]
        groups[owner].append(
            torch.stack(
                (
                    child - shift[child],
                    child,
                    torch.full_like(child, mode),
                    count[child],
                ),
                1,
            )
        )
    return Domain(n, n, [torch.cat(group) for group in groups])


def _neighbors(
    rows: torch.Tensor, modes: int, tier: int
) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Decode a lexicographic interval of weak compositions in batch.

    Let r[k] be the remaining tier after consuming the mode with k modes
    left (including itself). Stars and bars gives the reverse row index
    sum(comb(k + r[k] - 1, k)). Each digit is recovered greedily. Changing
    one occupation shifts all subsequent remainders by one, so two running
    suffix sums give the parent and child offsets without a global map.
    """
    remaining = list(_remainders(rows, modes, tier))
    remaining.append(torch.full_like(rows, tier))
    can_raise = remaining[modes - 1] > 0
    down = torch.zeros_like(rows)
    up = torch.zeros_like(rows)
    for mode in reversed(range(modes)):
        k = modes - mode
        r = remaining[mode]
        count = remaining[mode - 1] - r
        # Pascal's identity gives the finite differences of each digit.
        delta = rows.new_tensor([math.comb(k + i - 1, k - 1) for i in range(tier + 1)])
        down = down + delta[r]
        up = up + delta[(r - 1).clamp_min(0)]
        yield mode, count, rows - down, rows + up, can_raise


def _graded_neighbors(rows: torch.Tensor, p: Problem) -> Iterator[
    tuple[
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    """Rank bounded occupation prefixes without materializing remote rows.

    N(r) counts suffixes of total degree at most r. Choosing digit v skips
    N(r) + ... + N(r-v+1) suffixes. When a preceding occupation changes,
    this sum telescopes to two terms. Accumulate those corrections backwards
    to get all neighbor ranks in linear work per local row.
    """
    odd = [f for f, n in zip(p.fermionic, p.mode_counts, strict=True) for _ in range(n)]
    f = sum(odd)
    b = len(odd) - f
    tier = p.max_tier if b else min(f, p.max_tier)
    remaining = [torch.full_like(rows, tier)]
    sizes = []
    residual = rows
    total = torch.zeros_like(rows)
    for binary in odd:
        f -= int(binary)
        b -= int(not binary)
        table = rows.new_tensor([block_count(b, f, t) for t in range(tier + 2)])
        sizes.append(table)
        r = remaining[-1]
        if binary:
            count = (residual >= table[r]).long()
            total += count
            residual = residual - count * table[r]
            remaining.append(r - count)
        else:
            cumulative = table.cumsum(0)
            suffix = torch.searchsorted(cumulative, cumulative[r] - residual)
            residual = residual - (cumulative[r] - cumulative[suffix])
            remaining.append(suffix)
    spare = remaining[-1] > 0
    later = torch.zeros_like(rows)
    lower_shift = torch.zeros_like(rows)
    upper_shift = torch.zeros_like(rows)
    for i in reversed(range(len(odd))):
        r, s = remaining[i : i + 2]
        count = r - s
        table = sizes[i]
        parent = rows - table[s + 1] + lower_shift
        child = rows + table[s] - upper_shift
        lower_shift += table[r + 1] - table[s + 1]
        upper_shift += table[r] - table[s]
        if odd[i]:
            sign = 1 - 2 * (later % 2)
            parity = 1 - 2 * ((total - count) % 2)
            later += count
            yield i, count, parent, child, spare & (count == 0), sign, parity
        else:
            one = torch.ones_like(rows)
            yield i, count, parent, child, spare, one, one


def _binary_bounds(modes: int, tier: int, world: int) -> list[int] | None:
    """Balance whole binary prefix subtrees without building the full graph."""
    # Eight leading bits bound the search to 256 subtrees regardless of
    # hierarchy size. Each holds every suffix up to its remaining degree.
    depth = 8
    if modes < depth or not 4 <= world <= 8:
        return None
    sizes = [
        block_count(0, modes - depth, tier - i.bit_count()) for i in range(1 << depth)
    ]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    total = offsets[-1]
    # Allow 65% to 115% of the average row count, leaving room for
    # larger halos near the vacuum while bounding local state storage.
    minimum = (65 * total + 100 * world - 1) // (100 * world)
    maximum = 115 * total // (100 * world)
    # Retain one candidate per end prefix, tracking peak stage work and
    # total receive volume. All ranks use the same integer tie breaking.
    paths = {0: (0, 0, [0])}
    for rank in range(world):
        best: dict[int, tuple[int, int, list[int]]] = {}
        remaining = world - rank - 1
        for start, (peak, traffic, cuts) in paths.items():
            halo: dict[int, int] = {}
            for i in range(start, len(sizes)):
                end = offsets[i + 1]
                rows = end - offsets[start]
                if rows > maximum:
                    break
                halo.pop(i, None)
                for bit in range(depth):
                    peer = i ^ (1 << bit)
                    if start <= peer <= i:
                        continue
                    # A prefix flip preserves the suffix. Reachable suffix
                    # sets for the same peer are nested by degree.
                    overlap = min(sizes[i], sizes[peer])
                    halo[peer] = max(halo.get(peer, 0), overlap)
                if rows < minimum:
                    continue
                if total - end > remaining * maximum:
                    continue
                received = sum(halo.values())
                # Owned rows participate in all RK updates and projections.
                # Charge five units per owned row and one per halo input.
                load = max(peak, 5 * rows + received)
                volume = traffic + received
                previous = best.get(i + 1)
                if (
                    previous is None
                    or load * world + volume < previous[0] * world + previous[1]
                ):
                    best[i + 1] = load, volume, [*cuts, end]
        paths = best
    result = paths.get(len(sizes))
    return None if result is None else result[2]


_Alignment = bool | Literal["orbital"]


# Reuse only structural CPU data while at least one plan owns the partition.
# Never keep device buffers, model inputs or process groups alive here.
_partitions: WeakValueDictionary[
    tuple[tuple[int, ...], tuple[bool, ...], int, int, int, _Alignment], Partition
] = WeakValueDictionary()


def shared_partition(
    p: Problem, rank: int, world: int, *, align: _Alignment = False
) -> Partition:
    key = p.mode_counts, p.fermionic, p.max_tier, rank, world, align
    result = _partitions.get(key)
    if result is None:
        result = partition(p, rank, world, align=align)
        _partitions[key] = result
    return result


def _bounds(p: Problem, world: int, align: _Alignment) -> list[int]:
    """Leave the high-degree vacuum prefix room for its larger halo."""
    n = p.auxiliary_count
    if align == "orbital":
        if p.fermionic and all(p.fermionic):
            cuts = _binary_bounds(p.fermion_modes, p.max_tier, world)
            if cuts is not None:
                return cuts
    elif align and p.fermionic and world >= 4:
        f = p.fermion_modes
        b = sum(p.mode_counts) - f
        for odd, count in zip(p.fermionic, p.mode_counts, strict=True):
            for _ in range(count):
                f -= int(odd)
                b -= int(not odd)
                first = block_count(b, f, p.max_tier)
                if first * world <= n:
                    # Keep the other ranks within 10% of an equal share.
                    if 10 * first * world >= 7 * n:
                        return [0] + [
                            first + (n - first) * i // (world - 1) for i in range(world)
                        ]
                    break
            else:
                continue
            break
    return [(i * n + world - 1) // world for i in range(world + 1)]


def partition(
    p: Problem, rank: int, world: int, *, align: _Alignment = False
) -> Partition:
    """Build local edges and deduplicated peer lists from owned rows only."""
    n = p.auxiliary_count
    if n < world:
        raise ValueError("each rank must own at least one hierarchy block")
    bounds = _bounds(p, world, align)
    start, stop = bounds[rank : rank + 2]
    rows = torch.arange(start, stop, device="cpu")
    owners = [i for i, size in enumerate(p.mode_counts) for _ in range(size)]
    groups: list[list[torch.Tensor]] = [[] for _ in p.couplings]
    outgoing: list[torch.Tensor] = []
    incoming: list[torch.Tensor] = []
    neighbors = (
        _graded_neighbors(rows, p)
        if p.fermionic
        else ((*item, None, None) for item in _neighbors(rows, len(owners), p.max_tier))
    )
    for mode, count, parent, child, can_raise, sign, parity in neighbors:
        lower = count > 0
        upper = can_raise & (child >= stop)
        remote = rows[upper]
        for mask, a, b, value in (
            (lower, parent, rows, count),
            (upper, rows, child, count + 1),
        ):
            left = a[mask]
            fields = [left, b[mask], torch.full_like(left, mode), value[mask]]
            if sign is not None and parity is not None:
                fields.extend((sign[mask], parity[mask]))
            groups[owners[mode]].append(torch.stack(fields, 1))
        cross = lower & (parent < start)
        outgoing.extend((rows[cross], remote))
        incoming.extend((parent[cross], child[upper]))

    sent = torch.cat(outgoing)
    received = torch.cat(incoming)
    peers = torch.searchsorted(rows.new_tensor(bounds[1:]), received, right=True)
    # Sort and deduplicate (peer, owned row) once, avoiding a full scan
    # of boundary links for each destination rank.
    stride = stop - start
    keys = torch.unique(peers * stride + (sent - start))
    send_offsets = torch.searchsorted(
        keys, torch.arange(world + 1, device="cpu") * stride
    )
    halo = torch.unique(received)
    offsets = torch.searchsorted(halo, rows.new_tensor(bounds))
    edges = []
    for group in groups:
        links = torch.cat(group)
        for column in (0, 1):
            values = links[:, column]
            outside = (values < start) | (values >= stop)
            indices = torch.searchsorted(halo, values[outside])
            values.sub_(start)
            values[outside] = stop - start + indices
        # A halo endpoint participates only as a source. Order the three
        # disjoint sets so that each destination slice is contiguous.
        outside_parent = links[:, 0] >= stop - start
        outside_child = links[:, 1] >= stop - start
        interior = ~(outside_parent | outside_child)
        edges.append(
            torch.cat((links[outside_child], links[interior], links[outside_parent]))
        )
    return Partition(
        start,
        stop,
        tuple(send_offsets.diff().tolist()),
        tuple(offsets.diff().tolist()),
        tuple((keys % stride).tolist()),
        Domain(stop - start, stop - start + len(halo), edges),
        bool(len(halo) and halo[0] == 0),
        bool(p.fermionic),
    )


def evolve_local(
    p: Problem,
    part: Partition,
    exchange: Callable[[torch.Tensor], Callable[[], torch.Tensor]],
    *,
    capture: Capture | None = None,
    parity: ParityLayout | None = None,
    prepared: PreparedRK4 | None = None,
    checkpoint_intervals: int = 0,
    error_norm: Callable[[torch.Tensor], torch.Tensor] | None = None,
    rk_steps: list[RK4Interval] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate owned rows only. Boundary data are refreshed at every RK stage."""
    gen: Generator | ParityAction
    if prepared is not None and prepared.generator is not None:
        gen = prepared.generator
        assert prepared.indices is not None
        indices = prepared.indices
    else:
        gen = Generator(
            p.hamiltonian,
            p.couplings,
            p.mode_counts,
            p.coefficients,
            p.max_tier,
            p.collapse,
            part.domain,
            fermionic=p.fermionic,
        )
        if p.workspace:
            if p.workspace.domain is not part.domain:
                p.workspace.csr.clear()
                p.workspace.domain = part.domain
        gen.prepare_local(p.initial, workspace=p.workspace)
        # The packed projection amortizes its extra copies in the adjoint.
        # Keep the lower-traffic path for probes and forward CUDA graphs.
        if torch.is_grad_enabled() and p.initial.requires_grad:
            gen.prepare_overlap(p.initial)
        elif capture is None:
            gen.eager_shard = True
        if parity is not None:
            gen = ParityAction(gen, parity)
        indices = torch.tensor(part.indices, device=p.initial.device, dtype=torch.long)
        if prepared is not None:
            prepared.generator, prepared.indices = gen, indices
    initial = pack_operator(p.initial) if parity is not None else p.initial
    state = initial.new_zeros(part.size, *initial.shape)
    if part.start == 0:
        state[0] = initial
    elif p.initial.requires_grad:
        # The first reverse exchange must participate even on non-vacuum ranks.
        state[0] = p.initial * 0

    def step(x: torch.Tensor, dt: torch.Tensor, first: bool = False) -> torch.Tensor:
        def derivative(current: torch.Tensor) -> torch.Tensor:
            nonlocal first
            if first:
                # Sorted halo row zero is the only possible nonzero input at
                # initialization. Every rank already has the physical state.
                first = False
                halo = current.new_zeros(sum(part.incoming), *initial.shape)
                if part.needs_vacuum:
                    halo[0] = initial
                return gen.local_derivative(current, lambda: halo)
            finish = exchange(current.index_select(0, indices))
            return gen.local_derivative(current, finish)

        if p.rk_tolerance is not None:
            if error_norm is None:
                raise ValueError("adaptive sharding requires a collective error norm")
            # Checkpoint recomputation must repeat the same reductions. Record
            # statistics only for the first pass through the output grid.
            value, stats = adaptive_interval(
                lambda _, y: derivative(y),
                x,
                None,
                dt,
                p.rk_tolerance / len(intervals),
                error_norm=error_norm,
            )
            if rk_steps is not None and len(rk_steps) < len(intervals):
                rk_steps.append(stats)
            return value

        if (
            capture is not None
            and isinstance(gen, ParityAction)
            and gen.fused
            and x.numel() < 2**30
        ):
            from .parity import rk_interval

            return rk_interval(derivative, x, dt)

        return advance_interval(
            derivative,
            x,
            dt,
            method=p.method,
            solve_tolerance=p.solve_tolerance,
            solve_max_iterations=1,
        )[0]

    def initial_step(x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # A fresh invocation also recreates the flag during checkpoint replay.
        return step(x, dt, first=True)

    intervals = p.times.diff()
    warm = None
    advance: Step = step
    if capture is not None and intervals.numel():
        if prepared is not None and prepared.replay is not None:
            advance = prepared.replay
        else:
            advance, warm = capture(step, state, intervals[0])
            if prepared is not None:
                prepared.replay = advance
    physical = [state[0].clone()]
    for index, dt in enumerate(intervals):
        use_vacuum = (
            p.rk_tolerance is None
            and index == 0
            and capture is None
            and len(part.incoming) > 1
        )
        execute = initial_step if use_vacuum else advance
        if warm is not None:
            state, warm = warm, None
        elif index < checkpoint_intervals:
            from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

            # Replay every collective on every rank, even if only a subset
            # of the interval's saved tensors is needed for a local gradient.
            with set_checkpoint_early_stop(False):
                state = checkpoint(
                    execute, state, dt, use_reentrant=False, preserve_rng_state=False
                )
        else:
            state = execute(state, dt)
        physical.append(state[0].clone())
    trajectory = torch.stack(physical)
    if parity is not None:
        trajectory = unpack_blocks(trajectory)
    return trajectory, torch.isfinite(state).all() & torch.isfinite(trajectory).all()
