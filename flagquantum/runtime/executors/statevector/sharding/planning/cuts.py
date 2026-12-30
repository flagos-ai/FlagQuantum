"""Budgeted variable-width rank cuts for long distributed programs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from functools import lru_cache
from heapq import nsmallest
from itertools import combinations, groupby
from typing import TYPE_CHECKING

from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction

from ...environment import get_bool
from .multirank import (
    _WIDTH,
    _advance,
    _geometry,
    _path,
    _slot_policy,
    _State,
    _traffic,
)
from .policy import is_controlled_pair

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR, Instruction

    from ...layout import PersistentStatevectorLayoutPlan
    from .cost import ShardCost
    from .multirank import _Dependencies

    Ranks = tuple[int, ...]
    RouteEntry = tuple[tuple[int, int, Ranks], _State, Ranks, Ranks, int]


def _grouped_search(
    graph: _Dependencies, swap_budget: int, *, rounds: int = 8
) -> tuple[_State | None, int | None]:
    """Return the route and the first larger budget that could change the beam."""
    n = graph.ir.n_wires
    uses = graph.uses
    blocked = graph.blocked
    width = _WIDTH
    next_budget = None
    beam = graph.grouped
    # Each round must release at least one rank qubit. Bound the
    # depth by the incumbent route as well as the planning budget.
    for _ in range(min(rounds, swap_budget)):
        choices = {}
        for state in beam:
            if not state.remaining:
                return state, next_budget
            heads = [blocked(w, state.remaining) for w in range(n)]
            incoming = tuple(w for w in state.ranks if heads[w])
            spent = 0
            ancestor = state.parent
            while ancestor is not None:
                spent += 1
                ancestor = ancestor.parent
            # Every new rank qubit with pending gates will need to
            # come back at least once before the program ends.
            available = [w for w in range(n) if w not in state.ranks]
            # Prefer finished qubits that just arrived in the leading
            # local slots. Evicting them keeps the next send contiguous.
            previous = state.parent
            if previous is not None:
                while (
                    previous.parent and previous.parent.remaining == previous.remaining
                ):
                    previous = previous.parent
                available.sort(key=lambda w: w not in previous.ranks)
            done = [w for w in available if not heads[w]][: len(incoming)]
            need = len(incoming) - len(done)
            required = spent + len(incoming) + need
            if required > swap_budget:
                if next_budget is None or required < next_budget:
                    next_budget = required
                continue
            pool = nsmallest(
                width,
                (w for w in available if heads[w]),
                key=lambda w: heads[w].bit_count(),
            )
            origin = state
            while origin.parent:
                origin = origin.parent
            for extra in combinations(pool, need):
                remaining = 0
                for w in extra:
                    remaining |= heads[w]
                if remaining == state.remaining:
                    continue
                outgoing = (*done, *extra)
                if not remaining:
                    return _advance(state, incoming, outgoing, remaining), next_budget
                ranks = tuple(
                    sorted((*[w for w in state.ranks if not heads[w]], *outgoing))
                )
                key = (remaining, ranks)
                if key in choices:
                    continue
                # All still-active evictions must return. Rank against the
                # original slots before constructing parent chains.
                packed = sum(bool(uses[w] & remaining) for w in origin.ranks)
                priority = (
                    need,
                    packed,
                    remaining.bit_count(),
                    -(remaining & -remaining).bit_length(),
                    ranks,
                )
                choices[key] = (priority, state, incoming, outgoing, remaining)
        beam = [
            _advance(state, incoming, outgoing, mask)
            for _, state, incoming, outgoing, mask in nsmallest(
                width, choices.values(), key=lambda item: item[0]
            )
        ]
    return None, next_budget


def _routes(
    graph: _Dependencies,
    budget: int,
    incumbent: list[_State] | None = None,
    *,
    by_traffic: bool = False,
) -> Iterator[_State]:
    """Compare progress at equal swap count or equal rank-shard fractions."""
    scale = 1 << graph.bits
    width = 4 if by_traffic else 6
    buckets: list[dict[Ranks, RouteEntry]] = [{} for _ in range(budget + 1)]
    starts = (
        graph.grouped if by_traffic else (*graph.serial[:width], *graph.grouped[:width])
    )
    for start in starts:
        buckets[0][start.ranks] = (
            (start.remaining.bit_count(), 0, start.ranks),
            start,
            (),
            (),
            start.remaining,
        )
    # Seed complete boundaries of the incumbent. A mixed suffix can
    # improve a good prefix even when the beam discards its initial ranks.
    anchors = {}
    if incumbent and not by_traffic:
        chain = incumbent[0]
        anchors[0] = (0, chain)
        boundary_start = traffic = 0
        for index, stage in enumerate(incumbent[1:], 1):
            # _combine can change masks without rebuilding parent links.
            chain = _State(stage.ranks, stage.remaining, chain)
            if stage.remaining != incumbent[boundary_start].remaining:
                size = index - boundary_start
                traffic += (
                    scale - (scale >> size)
                    if size <= len(stage.ranks)
                    else (scale // 2) * size
                )
                anchors[index] = (traffic, chain)
                boundary_start = index
    for spent, bucket in enumerate(buckets):
        # Each unit is one shard divided by the rank count.
        beam = [
            (score[1], _advance(parent, ins, outs, mask))
            for score, parent, ins, outs, mask in nsmallest(
                width, bucket.values(), key=lambda x: x[0]
            )
        ]
        bucket.clear()
        if spent < budget and spent in anchors:
            cost, anchor = anchors[spent]
            if all(
                state.ranks != anchor.ranks or state.remaining != anchor.remaining
                for _, state in beam
            ):
                beam.append((cost, anchor))
        for sent, state in beam:
            todo = state.remaining
            if not todo:
                yield state
                if by_traffic:
                    return
                break
            heads = [graph.blocked(w, todo) for w in range(len(graph.uses))]
            active = tuple(w for w in state.ranks if heads[w])
            local = [w for w in range(len(heads)) if w not in state.ranks]
            # The second search favors joint exchanges. Permit a single
            # swap to release the final active rank qubit.
            minimum = 2 if by_traffic and len(active) > 1 else 1
            for size in range(minimum, min(len(active), budget - spent) + 1):
                traffic = sent + scale - (scale >> size)
                index = traffic if by_traffic else spent + size
                if index > budget:
                    break
                for incoming in combinations(active, size):
                    kept = tuple(w for w in state.ranks if w not in incoming)
                    blocked = 0
                    for w in kept:
                        blocked |= heads[w]
                    if blocked == todo:
                        continue
                    # Only bits not already blocked by retained ranks cost
                    # progress. Prefer the smallest additional dependency cones.
                    free = todo ^ blocked
                    pool = sorted(local, key=lambda w: (heads[w] & free).bit_count())[
                        :5
                    ]
                    live = len(active) - size
                    table = buckets[index]
                    for outgoing in combinations(pool, size):
                        remaining = blocked
                        required = live
                        for w in outgoing:
                            head = heads[w]
                            remaining |= head
                            required += bool(head)
                        if remaining == todo:
                            continue
                        # All still-live rank qubits must return at least once.
                        reserve = (
                            scale - (scale >> required) if by_traffic else required
                        )
                        if index + reserve > budget:
                            continue
                        ranks = tuple(sorted((*kept, *outgoing)))
                        old = table.get(ranks)
                        score = (remaining.bit_count(), traffic, ranks)
                        if old is None or score < old[0]:
                            table[ranks] = (score, state, incoming, outgoing, remaining)


def _tile_cost(model: ShardCost, word: tuple[tuple[int, ...], ...]) -> float:
    """Estimate local rounds using factor count and dependency depth.

    A tile accepts four independent two-qubit factors. Compute the earliest
    legal round for each factor, subject to four slots per round. This is a
    ranking proxy, not a second invocation of the runtime tile scheduler.
    """
    from .partition import _factors

    factors, _ = _factors(word)
    ready = [0] * model.local_bits
    rounds: list[list[tuple[int, ...]]] = []
    first = 0
    for wires in factors:
        index = max(first, ready[wires[0]], ready[wires[-1]])
        while index < len(rounds) and len(rounds[index]) == 4:
            index += 1
        if index == len(rounds):
            rounds.append([])
        rounds[index].append(wires)
        for w in wires:
            ready[w] = index + 1
        while first < len(rounds) and len(rounds[first]) == 4:
            first += 1
    return sum(model.tile(tuple(w for pair in batch for w in pair)) for batch in rounds)


@lru_cache(maxsize=128)
def _fusion_cost(
    model: ShardCost,
    word: tuple[tuple[int, ...], ...],
    pipeline: bool,
    names: tuple[str, ...] = (),
) -> float:
    """Rank candidates using only shared IR and device-independent schedules."""
    from .partition import _admit, interval_cost
    from .schedule import path_schedule

    total = 0.0
    for start in range(0, len(word), 512):
        chunk = word[start : start + 512]
        admitted = _admit(chunk, 8, names[start : start + 512])
        if admitted is None:
            total += interval_cost(model, chunk)
            continue
        bits, _, prior = admitted
        axes = tuple(bits)
        order, pads = path_schedule(axes, prior, model, frozenset())
        axes += pads
        total += model.schedule(order, axes)
        # Only the leading independent half can run before the other
        # wave arrives. Cap the credit at one half pass.
        if pipeline and start == 0:
            first = tuple(w for i in order[0][:4] for w in axes[i])
            if len(first) > 1 and model.local_bits - 1 not in first:
                total -= model.shard_bytes / model.memory
    return total


def _reverse_routes(
    graph: _Dependencies, budget: int, *, by_traffic: bool = False
) -> Iterator[list[_State]]:
    """Search from the output and restore the original per-qubit ordering."""
    count = len(graph.cones)
    full = (1 << count) - 1
    state: _State | None
    for state in _routes(graph.backward, budget, by_traffic=by_traffic):
        route = []
        while state is not None:
            # The work already done before this reverse stage is exactly
            # the suffix still pending after the corresponding forward one.
            mask = full if state.parent is None else state.parent.remaining
            pending = full ^ int(format(mask, f"0{count}b")[::-1], 2)
            route.append(_State(state.ranks, pending))
            state = state.parent
        if (
            route
            and route[0].remaining != full
            and len(route) > 1
            and route[-2].remaining
            and route[-1].remaining == 0
        ):
            yield route


def _local_cost(
    ir: CircuitIR,
    route: list[_State],
    geometry: tuple[tuple[int, ...], PersistentStatevectorLayoutPlan],
    model: ShardCost,
) -> float:
    """Estimate local fusion from post-cut axes without materializing another IR."""
    from ..communication.topology import boundary_transport, joint_boundary
    from .partition import free_gate_cost, local_gate_axes

    order, plan = geometry
    segments = iter(plan.segments)
    pending = (1 << len(ir.instructions)) - 1
    cost = 0.0

    packed = set()
    if (
        model.local_replay
        and model.local_bits >= 25
        and get_bool("FQ_STATEVECTOR_JOINT_PIPELINE", True)
    ):
        for index, group in groupby(
            plan.swaps, key=lambda swap: swap.before_instruction
        ):
            boundary = tuple(group)
            if model.cross_node_rank_bits:
                measured = boundary_transport(model, plan.rank_bits, boundary)
                split = (
                    measured.path == "joint"
                    and len(boundary) > 1
                    and measured.messages > (1 << len(boundary)) - 1
                )
            else:
                split = joint_boundary(model, plan.rank_bits, boundary) is not None
            if (
                len(boundary) > 1
                and {x.local_physical_qubit for x in boundary}
                != set(range(len(boundary)))
                and split
            ):
                packed.add(index)
    for stage in route:
        ready = pending ^ stage.remaining
        pending = stage.remaining
        if not ready:
            continue
        segment = next(segments)
        if not model.cross_node_rank_bits:
            mapping = segment.logical_to_physical
            axes = tuple(model.local_bits - 1 - mapping[w] for w in order)
            word: list[tuple[int, ...]] = []
            names: list[str] = []
            while ready:
                bit = ready & -ready
                gate = ir.instructions[bit.bit_length() - 1]
                names.append(gate.name)
                wires = gate.wires
                if len(wires) == 1:
                    word.append((axes[wires[0]],))
                elif len(wires) == 2:
                    word.append((axes[wires[0]], axes[wires[1]]))
                else:
                    word.append(tuple(axes[w] for w in wires))
                ready ^= bit
            if model.local_replay:
                cost += _fusion_cost(
                    model,
                    tuple(word),
                    segment.start_instruction in packed,
                    tuple(names),
                )
            else:
                cost += _tile_cost(model, tuple(word))
            continue
        mapping = tuple(
            segment.logical_to_physical[order[w]] for w in range(ir.n_wires)
        )
        local: list[tuple[tuple[tuple[int, ...], ...], list[str]]] = []
        local_word: list[tuple[int, ...]] = []
        local_names: list[str] = []
        while ready:
            bit = ready & -ready
            gate = ir.instructions[bit.bit_length() - 1]
            gate_axes = local_gate_axes(gate, mapping, model.local_bits)
            if gate_axes is None:
                if local_word:
                    local.append((tuple(local_word), local_names))
                    local_word = []
                    local_names = []
                cost += free_gate_cost(model, gate, mapping)
                ready ^= bit
                continue
            local_word.append(gate_axes)
            local_names.append(gate.name)
            ready ^= bit
        if local_word:
            local.append((tuple(local_word), local_names))
        for index, (chunk, chunk_names) in enumerate(local):
            if model.local_replay:
                cost += _fusion_cost(
                    model,
                    chunk,
                    index == 0 and segment.start_instruction in packed,
                    tuple(chunk_names),
                )
            else:
                cost += _tile_cost(model, chunk)
    return cost


def _enabled(model: ShardCost, count: int) -> bool:
    if model.cross_node_rank_bits:
        window = model.local_bits >= 20 and 128 <= count <= 2048
    else:
        window = model.local_bits >= 25 and 512 <= count <= 2048
    return (
        window
        # Placement must not depend on optional rank-local kernels.
        and get_bool("FQ_STATEVECTOR_FUSION_CUTS", True)
    )


def _shift(
    ir: CircuitIR,
    path: list[_State],
    half: bool,
    *,
    cross_node: bool = False,
) -> list[_State]:
    """Delay only within continuous residency, preserving joint boundaries."""
    end = len(path) - 1
    latest = [end] * ir.n_wires
    slots = [0] * len(path)
    full = (1 << len(ir.instructions)) - 1
    if not cross_node:
        for i in range(end, -1, -1):
            for w in path[i].ranks:
                latest[w] = i - 1
            mask = (path[i - 1].remaining if i else full) ^ path[i].remaining
            while mask:
                j = mask.bit_length() - 1
                wires = ir.instructions[j].wires
                last = min(latest[w] for w in wires)
                for w in wires:
                    latest[w] = last
                target = (last + i + 1) // 2 if half else last
                while (
                    target > i and path[target].remaining == path[target - 1].remaining
                ):
                    target -= 1
                slots[target] |= 1 << j
                mask ^= 1 << j
        pending = full
        result = []
        for i, stage in enumerate(path):
            pending ^= slots[i]
            result.append(_State(stage.ranks, pending))
        return result
    rank_sets = [frozenset(stage.ranks) for stage in path]
    events = tuple(
        i
        for i in range(len(path))
        if i == 0 or path[i].remaining != path[i - 1].remaining
    )
    event_set = frozenset(events)

    def legal(instruction: Instruction, ranks: frozenset[int]) -> bool:
        if _is_diagonal_instruction(instruction):
            return True
        if is_controlled_pair(instruction) and int(instruction.wires[1]) not in ranks:
            return True
        return all(int(w) not in ranks for w in instruction.wires)

    for i in range(end, -1, -1):
        mask = (path[i - 1].remaining if i else full) ^ path[i].remaining
        while mask:
            j = mask.bit_length() - 1
            instruction = ir.instructions[j]
            wires = instruction.wires
            last = min(latest[w] for w in wires)
            candidates = [
                k
                for k in range(i, last + 1)
                if k in event_set
                and all(legal(instruction, rank_sets[step]) for step in range(i, k + 1))
            ]
            if half:
                midpoint = (last + i + 1) // 2
                target = min(candidates, key=lambda k: (abs(k - midpoint), -k))
            else:
                target = candidates[-1]
            for w in wires:
                latest[w] = target
            slots[target] |= 1 << j
            mask ^= 1 << j
    pending = full
    result = []
    for i, stage in enumerate(path):
        if not slots[i] and stage.remaining != (path[i - 1].remaining if i else full):
            return path
        pending ^= slots[i]
        result.append(_State(stage.ranks, pending))
    return result


def retime(
    ir: CircuitIR,
    path: list[_State],
    prior: tuple[tuple[int, ...], PersistentStatevectorLayoutPlan],
    model: ShardCost,
) -> tuple[list[_State], tuple[tuple[int, ...], PersistentStatevectorLayoutPlan]]:
    """Compare delayed cuts only at identical physical exchange cost."""
    if (
        not _enabled(model, len(ir.instructions))
        or not 3 <= len(prior[1].segments) <= 25
    ):
        return path, prior
    model = replace(model, local_replay=True)
    winner = path, prior
    threshold = None
    seen = {tuple(x.remaining for x in path)}
    for half in (True, False):
        route = _shift(
            ir,
            path,
            half,
            cross_node=bool(model.cross_node_rank_bits),
        )
        key = tuple(x.remaining for x in route)
        if key in seen:
            continue
        seen.add(key)
        geometry = _geometry(ir, route, prior[1].rank_bits, model)
        if _traffic(geometry[1], model) != _traffic(prior[1], model):
            continue
        if threshold is None:
            threshold = _local_cost(ir, path, prior, model) - 2 * model.tile((3, 4))
        cost = _local_cost(ir, route, geometry, model)
        if cost < threshold:
            winner = route, geometry
            threshold = cost
    return winner


def choose(
    ir: CircuitIR,
    graph: _Dependencies,
    path: list[_State],
    prior: tuple[tuple[int, ...], PersistentStatevectorLayoutPlan],
    model: ShardCost,
) -> tuple[list[_State], tuple[tuple[int, ...], PersistentStatevectorLayoutPlan]]:
    """Only pay for local scoring if a mixed route reduces network traffic."""
    bits = prior[1].rank_bits
    budget = len(prior[1].swaps)
    if (
        bits not in (2, 3, 4)
        or not bits <= budget <= 8 * bits
        or len(prior[1].segments) <= 1 + budget // bits
    ):
        return path, prior
    sent, communication = _traffic(prior[1], model)
    finalists = []

    # Keep the low-traffic forward winner as the reference. Comparing
    # both directions only with the original serial plan allowed a small
    # estimated compute saving to displace a cheaper forward route.
    for state in _routes(graph, budget, path):
        route = _path(state)
        geometry = _geometry(ir, route, bits, model)
        payload, time = _traffic(geometry[1], model)
        if payload < sent and time < communication:
            finalists.append((time, route, geometry))
    margin = model.tile((3, 4))
    if finalists:
        threshold = communication + _local_cost(ir, path, prior, model) - margin
        for time, route, geometry in nsmallest(2, finalists, key=lambda x: x[0]):
            score = time + _local_cost(ir, route, geometry, model)
            if score < threshold:
                threshold = score
                path, prior = route, geometry
    if bits not in (3, 4) or not _enabled(model, len(ir.instructions)):
        return path, prior
    sent, communication = _traffic(prior[1], model)
    candidate = None
    for route in _reverse_routes(graph, min(budget, len(path) - 1)):
        geometry = _geometry(ir, route, bits, model)
        payload, time = _traffic(geometry[1], model)
        if (
            payload <= sent
            and time < communication
            and (candidate is None or time < candidate[0])
        ):
            candidate = time, route, geometry
    if candidate is not None:
        time, route, geometry = candidate
        replay = replace(model, local_replay=True)
        best = communication + _local_cost(ir, path, prior, replay)
        if time + _local_cost(ir, route, geometry, replay) + margin < best:
            return route, geometry
    return path, prior


def _messages(plan: PersistentStatevectorLayoutPlan, model: ShardCost) -> int:
    """Estimate peer sends before slot placement on replay-sized shards."""
    from ..communication.topology import boundary_transport, joint_boundary

    total = 0
    for _, swaps in groupby(plan.swaps, key=lambda x: x.before_instruction):
        boundary = tuple(swaps)
        if model.cross_node_rank_bits:
            total += boundary_transport(model, plan.rank_bits, boundary).messages
            continue
        if joint_boundary(model, plan.rank_bits, boundary) is None:
            total += len(boundary)
            continue
        split = (
            get_bool("FQ_STATEVECTOR_JOINT_PIPELINE", True)
            and model.local_bits >= 24
            and all(x.local_physical_qubit != 0 for x in boundary)
        )
        total += ((1 << len(boundary)) - 1) * (2 if split else 1)
    return total


def reduce_traffic(
    ir: CircuitIR,
    graph: _Dependencies,
    path: list[_State],
    prior: tuple[tuple[int, ...], PersistentStatevectorLayoutPlan],
    model: ShardCost,
    swap_limit: int,
) -> tuple[list[_State], tuple[tuple[int, ...], PersistentStatevectorLayoutPlan]]:
    """Allow additional swaps only when they reduce actual joint traffic."""
    bits = prior[1].rank_bits
    # Long single-node sweeps can exhaust the eight-boundary search
    # before reaching the end of the circuit. Try one deeper full-width
    # beam without expanding the variable-width or reverse searches.
    deep = (
        bits == 3
        and not model.cross_node_rank_bits
        and model.local_bits >= 25
        and 2048 < len(ir.instructions) <= 4096
        and get_bool("FQ_STATEVECTOR_FUSION_CUTS", True)
    )
    if not deep and (
        bits not in (2, 3, 4) or not _enabled(model, len(ir.instructions))
    ):
        return path, prior
    scale = 1 << bits
    boundary_units = scale - 1
    sent, communication = _traffic(prior[1], model)
    unit_bytes = model.shard_bytes // scale
    units = sent // unit_bytes
    # Cap search work at eight full boundaries, even for a much more
    # expensive incumbent. Short schedules already fit the grouped search.
    budget = min(units - 1, 8 * boundary_units)
    if units <= 2 * boundary_units:
        return path, prior
    replay = replace(model, local_replay=True)
    best = None
    incumbent = path
    finalists = []
    if deep:
        if units <= 8 * boundary_units:
            return path, prior
        state, _ = _grouped_search(graph, swap_limit, rounds=18)
        if state is None:
            return path, prior
        routes = [_path(state)]
    else:
        routes = [_path(state) for state in _routes(graph, budget, by_traffic=True)]
        routes.extend(_reverse_routes(graph, budget, by_traffic=True))
    for route in routes:
        if len(route) - 1 > swap_limit:
            continue
        geometry = _geometry(ir, route, bits, model)
        payload, cost = _traffic(geometry[1], model)
        if payload >= sent or cost >= communication:
            continue
        finalists.append((route, geometry, cost))
        if best is None:
            best = (
                communication
                + _local_cost(ir, path, prior, replay)
                - model.tile((3, 4))
            )
        score = cost + _local_cost(ir, route, geometry, replay)
        if score < best:
            path, prior, best = route, geometry, score
    # Before discarding a lower-traffic cut, check whether delaying local
    # gates restores fusion. Preserve any winner from the original search.
    if best is not None and path is incumbent and all(_slot_policy(bits)):
        messages = _messages(prior[1], model)
        for route, geometry, cost in finalists:
            if _messages(geometry[1], model) > messages:
                continue
            delayed, placed = retime(ir, route, geometry, model)
            if delayed is route:
                continue
            score = cost + _local_cost(ir, delayed, placed, replay)
            if score < best:
                path, prior, best = delayed, placed, score
    if deep and path is not incumbent and model.local_bits == 29:
        from .multirank import _scheduled
        from .pipeline_axis import place_deep_axis

        prior = place_deep_axis(_scheduled(ir, path), *prior)
    return path, prior
