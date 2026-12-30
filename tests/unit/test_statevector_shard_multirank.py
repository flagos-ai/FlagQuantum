"""Multi-bit layout legality is independent of the local GPU and artifact cache."""

from collections import Counter
from dataclasses import replace
from random import Random

import pytest

import flagquantum as fq
from flagquantum.core.operators.schema import OPERATOR_SCHEMAS
from flagquantum.runtime.executors.statevector.layout import (
    plan_persistent_statevector_layout,
)
from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
    link_times,
)
from flagquantum.runtime.executors.statevector.sharding.planning.cost import ShardCost
from flagquantum.runtime.executors.statevector.sharding.planning.partition import (
    local_gate_axes,
)
from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
    select_forward_layout,
)

pytestmark = pytest.mark.unit


def _check(ir, size, *, commuting=False, local_world_size=None):
    out, order, plan = select_forward_layout(
        ir,
        merge=True,
        world_size=size,
        local_world_size=local_world_size,
    )
    assert plan is not None
    assert plan.rank_bits == size.bit_length() - 1
    assert (
        plan.layout_swap_count
        <= plan_persistent_statevector_layout(ir, world_size=size).layout_swap_count
    )
    n = ir.n_wires
    local = n - plan.rank_bits
    mapping = list(range(n))
    assert sorted(order) == mapping
    assert len(out.instructions) == len(ir.instructions)
    if not commuting:
        for w in range(n):
            before = [
                (g.name, tuple(order[b] for b in g.wires), g.params)
                for g in ir.instructions
                if w in g.wires
            ]
            after = [
                (g.name, g.wires, g.params)
                for g in out.instructions
                if order[w] in g.wires
            ]
            assert before == after
    stop = 0
    for segment in plan.segments:
        assert segment.start_instruction == stop
        for swap in plan.swaps:
            if swap.before_instruction != stop:
                continue
            a, b = swap.local_logical_qubit, swap.sharded_logical_qubit
            assert mapping[a] == swap.local_physical_qubit < local
            assert mapping[b] == swap.sharded_physical_qubit >= local
            mapping[a], mapping[b] = mapping[b], mapping[a]
        assert tuple(mapping) == segment.logical_to_physical
        for gate in out.instructions[stop : segment.stop_instruction]:
            local_gate_axes(gate, mapping, local)
        stop = segment.stop_instruction
    assert stop == len(ir.instructions)
    assert tuple(mapping) == plan.final_logical_to_physical
    return plan


@pytest.mark.parametrize("size", [4, 8, 16])
@pytest.mark.parametrize("seed", range(16))
def test_dependencies(size, seed):
    rng = Random(seed)
    c = fq.Circuit(12)
    for w in range(12):
        c.ry(w, rng.random())
    for _ in range(70):
        c.cx(*rng.sample(range(12), 2))
    _check(c.to_ir(), size)


@pytest.mark.parametrize(("world", "bits"), [(8, 3), (16, 4)])
def test_two_node_layout_uses_all_rank_bits(world, bits):
    rng = Random(1616)
    c = fq.Circuit(28)
    for _ in range(24):
        wires = rng.sample(range(28), 28)
        for wire in wires:
            c.ry(wire, rng.random())
        for a, b in zip(wires[::2], wires[1::2], strict=True):
            c.cx(a, b)

    plan = _check(c.to_ir(), world, local_world_size=world // 2)

    assert plan.rank_bits == bits
    assert len(plan.swaps) > 0


@pytest.mark.parametrize("size", [4, 8])
@pytest.mark.parametrize("mode", ["auto", "0"])
def test_alternating_rank_controls(size, mode, monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", mode)
    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    c = fq.Circuit(24)
    for j in range(4):
        for w in range(24):
            c.ry(w, (1 + w + j) * 0.03)
        for w in range(23):
            c.cx(w, 23)
    plan = _check(c.to_ir(), size, commuting=True)
    assert len(plan.swaps) == 4 * plan.rank_bits
    assert {s.sharded_physical_qubit for s in plan.swaps} == set(
        range(24 - plan.rank_bits, 24)
    )
    if size == 4 and mode == "auto":
        # Two distinct local axes move together once per layer.
        assert len({s.before_instruction for s in plan.swaps}) == 4
        for a, b in zip(plan.swaps[::2], plan.swaps[1::2], strict=True):
            assert a.before_instruction == b.before_instruction
            assert {a.local_physical_qubit, b.local_physical_qubit} == {0, 1}
            assert {a.sharded_physical_qubit, b.sharded_physical_qubit} == {22, 23}
    else:
        assert all(s.local_physical_qubit == 0 for s in plan.swaps)


def test_cached_rotated_layout_replays_current_parameters(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.planning import (
        multirank,
    )

    def circuit(offset):
        c = fq.Circuit(24)
        for j in range(4):
            for w in range(24):
                c.rx(w, offset + (1 + w + j) * 0.03)
            for w in range(23):
                c.cx(w, 23)
        return c.to_ir()

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    cache = getattr(multirank._placements, "cache", None)
    if cache is not None:
        cache.clear()
    original = circuit(0.0)
    first = select_forward_layout(
        original, merge=True, world_size=16, local_world_size=8
    )
    cached = select_forward_layout(
        original, merge=True, world_size=16, local_world_size=8
    )
    assert cached == first

    changed = circuit(0.5)
    warm = select_forward_layout(changed, merge=True, world_size=16, local_world_size=8)
    multirank._placements.cache.clear()
    cold = select_forward_layout(changed, merge=True, world_size=16, local_world_size=8)
    assert warm == cold
    assert [g.params for g in warm[0].instructions if g.name == "rx"] != [
        g.params for g in first[0].instructions if g.name == "rx"
    ]


@pytest.mark.parametrize("size", [4, 8])
def test_empty_rank_wires_and_unsupported_gate(size):
    local = fq.Circuit(24).rz(23, 0.4).cx(23, 1).to_ir()
    assert select_forward_layout(local, merge=True, world_size=size)[2] is None
    c = fq.Circuit(24).h(23).cx(23, 22)
    assert not _check(c.to_ir(), size).swaps
    ir = c.bit_flip(23, 0.1).to_ir()
    assert select_forward_layout(ir, merge=True, world_size=size) == (
        ir,
        tuple(range(24)),
        None,
    )


@pytest.mark.parametrize("size", [4, 8])
def test_registered_one_and_two_qubit_unitaries_keep_their_dependencies(size):
    c = fq.Circuit(12)
    for i, gate in enumerate(OPERATOR_SCHEMAS.values()):
        if gate.unitary and gate.arity in (1, 2):
            wires = (11, i % 11)[: gate.arity]
            getattr(c, gate.opcode)(*wires, *[0.2] * len(gate.parameters))
    _check(c.to_ir(), size)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_three_qubit_gates_fit_only_when_three_local_qubits_are_available(size):
    c = fq.Circuit(12).h(11).ccx(11, 1, 2).cswap(10, 11, 0)
    assert select_forward_layout(c.to_ir(), merge=True, world_size=size)[1] != tuple(
        range(12)
    )
    width = size.bit_length() + 1
    ir = fq.Circuit(width).ccx(0, 1, width - 1).to_ir()
    assert select_forward_layout(ir, merge=True, world_size=size) == (
        ir,
        tuple(range(width)),
        None,
    )


@pytest.mark.parametrize("size", [2, 4, 8])
def test_diagonal_rank_gates_require_no_exchange(size):
    c = fq.Circuit(24).phase(23, 0.2).p(23, 0.3).u1(23, 0.4)
    c.cz(0, 23).cphase(23, 22, 0.1).crz(0, 23, 0.3).rzz(22, 23, 0.7)
    ir = c.to_ir()
    assert select_forward_layout(ir, merge=True, world_size=size) == (
        ir,
        tuple(range(24)),
        None,
    )


@pytest.mark.parametrize("size", [4, 8])
def test_non_cx_pairs_cannot_use_the_rank_control_shortcut(size):
    ir = fq.Circuit(24).swap(23, 0).to_ir()
    assert not _check(ir, size).swaps


def test_two_qubit_operations_are_not_independent_control_rotations():
    from flagquantum.runtime.executors.statevector.sharding.planning.residency import (
        commuting_runs,
    )

    c = fq.Circuit(6).cphase(0, 1, 0.2).ry(1, 0.3).h(2).x(3)
    for w in range(4):
        c.cx(w, 5)
    assert commuting_runs(c.to_ir()) is None


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "null",
        "[]",
        "[[1,0],[0,1]]",
        "[[1,2],[-1,4]]",
        "[[0,NaN],[1,4]]",
        "[[0,true],[0,4]]",
    ],
)
def test_invalid_profile(monkeypatch, raw):
    monkeypatch.setenv("FQ_STATEVECTOR_RANK_COSTS", raw)
    with pytest.raises(ValueError, match="RANK_COSTS"):
        link_times(ShardCost(26), 2)


def test_payload_changes_preferred_link(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_RANK_COSTS", "[[1,50],[500,200]]")
    small, large = (link_times(ShardCost(k), 2) for k in (21, 30))
    assert small[0] < small[1]
    assert large[0] > large[1]


@pytest.mark.parametrize(
    "size,profile,fastest",
    [
        (4, "[[5,200],[5,20]]", [11, 10]),
        (8, "[[5,20],[5,200],[5,50]]", [10, 9, 11]),
    ],
)
def test_hot_address_slots(monkeypatch, size, profile, fastest):
    monkeypatch.setenv("FQ_STATEVECTOR_RANK_COSTS", profile)
    skew = False
    for seed in range(8):
        rng = Random(seed)
        circuit = fq.Circuit(12)
        for w in range(12):
            circuit.rx(w, 0.2)
        for _ in range(80):
            circuit.cx(*rng.sample(range(12), 2))
        plan = _check(circuit.to_ir(), size)
        counts = Counter(x.sharded_physical_qubit for x in plan.swaps)
        traffic = [counts[w] for w in fastest]
        assert traffic == sorted(traffic, reverse=True)
        skew |= traffic[0] > traffic[-1]
    assert skew


def test_no_profile_keeps_single_beam(monkeypatch):
    rng = Random(417)
    circuit = fq.Circuit(12)
    for _ in range(60):
        circuit.cx(*rng.sample(range(12), 2))
    ir = circuit.to_ir()
    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
    default = select_forward_layout(ir, merge=True, world_size=8)
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "0")
    monkeypatch.setenv("FQ_STATEVECTOR_RANK_COSTS", "[[1,1],[1,5],[1,100]]")
    assert select_forward_layout(ir, merge=True, world_size=8) == default


@pytest.mark.parametrize("bits", [2, 3])
def test_grouped_boundaries_preserve_dependencies(bits, monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _traffic,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    savings = 0
    for seed in range(10):
        rng = Random(seed)
        c = fq.Circuit(28)
        for _ in range(5 + seed % 4):
            wires = rng.sample(range(28), 28)
            for w in wires:
                c.ry(w, rng.random())
            for a, b in zip(wires[::2], wires[1::2], strict=True):
                c.cx(a, b)
        ir = c.to_ir()
        monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "0")
        old = _check(ir, 1 << bits)
        monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
        new = _check(ir, 1 << bits)
        model = ShardCost(28 - bits)
        assert len(new.swaps) <= len(old.swaps)
        if new != old:
            old_bytes, old_time = _traffic(old, model)
            new_bytes, new_time = _traffic(new, model)
            assert new_bytes < old_bytes
            assert new_time + model.launch < old_time
            savings += 1
    assert savings > 0


@pytest.mark.parametrize("bits", [2, 3])
def test_initial_beams_match_exhaustive_ranking(bits):
    from itertools import combinations

    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _dependencies,
    )

    c = fq.Circuit(11)
    rng = Random(185)
    for _ in range(22):
        c.cx(*rng.sample(range(9), 2))
    ir = c.to_ir()
    graph = _dependencies(ir, bits)
    serial = []
    grouped = []
    for ranks in combinations(range(11), bits):
        affected = set(ranks)
        touched = set()
        mask = 0
        for j, g in enumerate(ir.instructions):
            if not affected.isdisjoint(g.wires):
                affected.update(g.wires)
                touched.update(g.wires)
                mask |= 1 << j
        serial.append(
            (
                len(touched.intersection(ranks)),
                mask.bit_count(),
                -(mask & -mask).bit_length(),
                ranks,
                mask,
            )
        )
        grouped.append(
            (max(0, bits + len(touched) - 11), mask.bit_count(), ranks, mask)
        )
    for beam, expected in ((graph.serial, serial), (graph.grouped, grouped)):
        assert [(x.ranks, x.remaining) for x in beam] == [
            x[-2:] for x in sorted(expected)[:8]
        ]


@pytest.mark.parametrize("bits", [2, 3])
def test_deep_joint_budget(bits, monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _dependencies,
        _path,
        _search,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
    found = False
    for seed in range(8):
        rng = Random(523 + seed)
        c = fq.Circuit(28)
        for _ in range(22):
            wires = rng.sample(range(28), 28)
            for w in wires:
                c.rx(w, rng.random())
            for a, b in zip(wires[::2], wires[1::2], strict=True):
                c.cx(a, b)
        ir = c.to_ir()
        graph = _dependencies(ir, bits)
        assert _search(ir, graph, swap_budget=bits - 1) is None
        serial = _path(_search(ir, graph))
        route = _path(_search(ir, graph, swap_budget=len(serial) - 1))
        assert len(route) <= len(serial)
        if len({x.remaining for x in route}) > 4:
            assert not route[-1].remaining
            plan = _check(ir, 1 << bits)
            assert len(plan.swaps) <= len(serial) - 1
            found = True
            break
    assert found


def test_local_cost_charges_for_shared_wire_dependencies():
    from flagquantum.runtime.executors.statevector.sharding.planning.cuts import (
        _tile_cost,
    )

    model = ShardCost(25)
    parallel = ((0, 1), (2, 3), (4, 5), (6, 7))
    chain = ((0, 1), (1, 2), (2, 3), (3, 4))
    assert _tile_cost(model, parallel) < _tile_cost(model, chain)
    assert _tile_cost(model, ((0,), (0, 1), (1,))) == _tile_cost(model, ((0, 1),))


@pytest.mark.parametrize("bits", [2, 3])
def test_variable_width_sparse_cuts(bits, monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.planning import (
        cuts as shard_cuts,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _traffic,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    # Isolate the swap-count search from the subsequent byte-budget pass.
    monkeypatch.setattr(
        shard_cuts,
        "reduce_traffic",
        lambda ir, graph, path, prior, model, swap_limit: (path, prior),
    )
    model = ShardCost(28 - bits)

    changed = False
    for seed in range(8):
        rng = Random(9300 + seed)
        c = fq.Circuit(28)
        for _ in range(21):
            for w in rng.sample(range(28), 28):
                c.ry(w, rng.random())
            for _ in range(17):
                c.cx(*rng.sample(range(28), 2))
        ir = c.to_ir()
        with monkeypatch.context() as scope:
            scope.setattr(
                shard_cuts,
                "choose",
                lambda ir, graph, path, prior, model: (path, prior),
            )
            before = _check(ir, 1 << bits)
        after = _check(ir, 1 << bits)
        if before == after:
            continue
        assert len(after.swaps) <= len(before.swaps)
        a, b = _traffic(before, model)
        x, y = _traffic(after, model)
        assert x < a and y < b
        assert after == _check(ir, 1 << bits)
        changed = True
        break
    assert changed


@pytest.mark.parametrize("seed", range(6))
def test_reverse_and_delayed_routes(seed, monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.planning.cuts import (
        _reverse_routes,
        _shift,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _dependencies,
        _path,
        _search,
    )

    rng = Random(seed + 44301)
    c = fq.Circuit(28)
    for _ in range(16):
        for w in rng.sample(range(28), 28):
            c.ry(w, rng.random())
        for _ in range(16):
            c.cx(*rng.sample(range(28), 2))
    ir = c.to_ir()
    graph = _dependencies(ir, 3)
    forward = _path(_search(ir, graph))
    assert "backward" not in vars(graph)
    reverse = list(_reverse_routes(graph, 20))
    backward = graph.backward
    list(_reverse_routes(graph, 28, by_traffic=True))
    assert graph.backward is backward
    assert backward.ir.instructions == ir.instructions[::-1]
    assert reverse
    for path in [forward, *reverse]:
        for route in (path, _shift(ir, path, False), _shift(ir, path, True)):
            prev = (1 << len(ir.instructions)) - 1
            emitted = []
            for stage in route:
                assert stage.remaining & prev == stage.remaining
                ready = prev ^ stage.remaining
                assert all(not ready & graph.blocking_uses[w] for w in stage.ranks)
                while ready:
                    bit = ready & -ready
                    emitted.append(bit.bit_length() - 1)
                    ready ^= bit
                prev = stage.remaining
            assert not prev
            for mask in graph.uses:
                indices = [i for i in emitted if (1 << i) & mask]
                assert indices == sorted(indices)
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "1")
    chosen = _check(ir, 8)
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_PATHS", "0")
    assert chosen == _check(ir, 8)


def test_overlap_credit_only_for_split_safe_tiles():
    from flagquantum.runtime.executors.statevector.sharding.planning.cuts import (
        _fusion_cost,
    )

    model = ShardCost(25, local_replay=True)
    word = tuple((i,) for i in range(8)) + ((0, 1), (2, 3), (4, 5), (6, 7))
    plain = _fusion_cost(model, word, False)
    assert plain - _fusion_cost(model, word, True) == pytest.approx(
        model.shard_bytes / model.memory
    )
    high = tuple(tuple(24 if w == 0 else w for w in pair) for pair in word)
    assert _fusion_cost(model, high, True) == _fusion_cost(model, high, False)


@pytest.mark.parametrize("seed", [4607, 9300, 9301])
def test_cached_schedule_rebinds_angles_and_respects_traffic(monkeypatch, seed):
    from flagquantum.runtime.executors.statevector.sharding.planning import (
        multirank as multi,
    )

    def circuit(angle):
        rng = Random(seed)
        c = fq.Circuit(28)
        for _ in range(18):
            for w in rng.sample(range(28), 28):
                c.rx(w, angle)
            for _ in range(17):
                c.cx(*rng.sample(range(28), 2))
        return c.to_ir()

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "0")
    baseline = _check(circuit(0.1), 8)
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "1")
    plan = _check(circuit(0.1), 8)
    model = ShardCost(25)
    assert multi._traffic(plan, model)[0] <= multi._traffic(baseline, model)[0]
    monkeypatch.setattr(multi, "_dependencies", lambda *args: pytest.fail("cache miss"))
    assert _check(circuit(0.9), 8) is plan
    key = multi._placement_key(circuit(0.2), 3)
    fp64_key = multi._placement_key(replace(circuit(0.2), dtype="complex128"), 3)
    assert fp64_key != key
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "0")
    assert multi._placement_key(circuit(0.2), 3) != key


@pytest.mark.parametrize("seed", [9300, 9301, 9302, 9303])
def test_traffic_budget_keeps_wire_order_and_reduces_bytes(seed, monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.planning import (
        cuts as shard_cuts,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning import (
        multirank as shard_multirank,
    )

    rng = Random(seed)
    c = fq.Circuit(28)
    for _ in range(21):
        for w in rng.sample(range(28), 28):
            c.ry(w, rng.random())
        for _ in range(17):
            c.cx(*rng.sample(range(28), 2))
    ir = c.to_ir()
    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    with monkeypatch.context() as scope:
        scope.setattr(
            shard_cuts,
            "reduce_traffic",
            lambda ir, graph, path, prior, model, swap_limit: (path, prior),
        )
        before = _check(ir, 8)
    after = _check(ir, 8)
    model = ShardCost(25)
    a, b = shard_multirank._traffic(before, model)
    x, y = shard_multirank._traffic(after, model)
    assert after == before or (x < a and y < b)
    if seed == 9301:
        assert len(after.swaps) > len(before.swaps)
        assert x < a
    assert after == _check(ir, 8)


@pytest.mark.parametrize("seed", [170, 9527])
def test_joint_slot_retry_limits_peer_sends(seed, monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.planning import (
        cuts,
        multirank,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_WIDE_SECTORS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_SLOTS", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_PIPELINE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
    rng = Random(seed)
    circuit = fq.Circuit(28)
    layers = 21 if seed == 9527 else rng.randint(18, 24)
    for _ in range(layers):
        for w in rng.sample(range(28), 28):
            circuit.ry(w, rng.random())
        count = 17 if seed == 9527 else rng.randint(9, 28)
        for _ in range(count):
            circuit.cx(*rng.sample(range(28), 2))
    ir = circuit.to_ir()
    # Widening a sector alone cannot change the number of bytes sent.
    with monkeypatch.context() as scope:
        scope.setenv("FQ_STATEVECTOR_WIDE_SECTORS", "0")
        before = _check(ir, 8)
    after = _check(ir, 8)
    model = ShardCost(25)
    sent, cost = multirank._traffic(before, model)
    payload, estimate = multirank._traffic(after, model)
    assert cuts._messages(after, model) <= cuts._messages(before, model)
    if seed == 9527:
        # The cheaper route would split more sectors across both halves.
        assert payload == sent
    else:
        assert payload < sent and estimate < cost
    assert _check(ir, 8) == after


@pytest.mark.parametrize("bits", [2, 3])
def test_joint_slot_placement_preserves_direct_boundaries(bits, monkeypatch):
    from itertools import groupby

    from flagquantum.runtime.executors.statevector.sharding.planning import (
        multirank as multi,
    )

    def direct(plan):
        return {
            index
            for index, group in groupby(plan.swaps, key=lambda x: x.before_instruction)
            if (axes := sorted(x.local_physical_qubit for x in group))
            == list(range(len(axes)))
        }

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "1")
    model = ShardCost(28 - bits)
    improved = False
    for seed in range(8):
        rng = Random(59300 + seed)
        circuit = fq.Circuit(28)
        for _ in range(21):
            for w in rng.sample(range(28), 28):
                circuit.ry(w, rng.random())
            for _ in range(17):
                circuit.cx(*rng.sample(range(28), 2))
        ir = circuit.to_ir()
        monkeypatch.setenv("FQ_STATEVECTOR_JOINT_SLOTS", "0")
        before = _check(ir, 1 << bits)
        monkeypatch.setenv("FQ_STATEVECTOR_JOINT_SLOTS", "1")
        after = _check(ir, 1 << bits)
        assert direct(before) <= direct(after)
        assert [x.before_instruction for x in before.swaps] == [
            x.before_instruction for x in after.swaps
        ]
        if before != after:
            sent, cost = multi._traffic(before, model)
            payload, estimate = multi._traffic(after, model)
            assert payload <= sent and estimate < cost
            assert direct(before) < direct(after)
            improved = True
        monkeypatch.setenv("FQ_STATEVECTOR_JOINT_SLOTS", "0")
        assert before == _check(ir, 1 << bits)
    assert improved


@pytest.mark.parametrize("bits", [2, 3])
def test_wider_sectors_preserve_exchanges_and_cache(monkeypatch, bits):
    from flagquantum.runtime.executors.statevector.sharding.planning import (
        multirank as multi,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_SLOTS", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    model = ShardCost(28 - bits)
    moved = False
    for seed in range(6):
        rng = Random(60600 + seed)
        c = fq.Circuit(28)
        for _ in range(21):
            for w in rng.sample(range(28), 28):
                c.ry(w, rng.random())
            for _ in range(17):
                c.cx(*rng.sample(range(28), 2))
        ir = c.to_ir()
        monkeypatch.setenv("FQ_STATEVECTOR_WIDE_SECTORS", "0")
        old = _check(ir, 1 << bits)
        monkeypatch.setenv("FQ_STATEVECTOR_WIDE_SECTORS", "1")
        new = _check(ir, 1 << bits)
        assert multi._traffic(old, model) == multi._traffic(new, model)
        for a, b in zip(old.swaps, new.swaps, strict=True):
            assert a.before_instruction == b.before_instruction
            assert a.sharded_physical_qubit == b.sharded_physical_qubit
            if a.local_physical_qubit != b.local_physical_qubit:
                moved = True
                assert bits <= b.local_physical_qubit < 28 - bits - 5
                assert a.local_physical_qubit >= 28 - bits - 5
        monkeypatch.setenv("FQ_STATEVECTOR_WIDE_SECTORS", "0")
        assert old == _check(ir, 1 << bits)
    assert moved


@pytest.mark.parametrize("bits", [2, 3])
def test_joint_slot_auto_respects_explicit_sector_policy(monkeypatch, bits):
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _slot_policy,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_JOINT_SLOTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_WIDE_SECTORS", raising=False)
    assert _slot_policy(bits) == (False, False)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_SLOTS", "auto")
    assert _slot_policy(bits) == (True, bits == 3)
    for value in (False, True):
        monkeypatch.setenv("FQ_STATEVECTOR_WIDE_SECTORS", str(int(value)))
        assert _slot_policy(bits) == (True, value)


@pytest.mark.parametrize("name", ["cy", "crx", "cry", "ch", "csx", "csxdg"])
def test_rank_control_dependency_keeps_control_order_without_blocking_target(name):
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _dependencies,
    )

    kwargs = {"theta": 0.32} if name in {"crx", "cry"} else {}
    ir = fq.Circuit(8).h(7).gate(name, (7, 1), **kwargs).x(7).to_ir()
    graph = _dependencies(ir, 4, cross_node=True)
    assert graph.uses[7] == 0b111
    assert graph.blocking_uses[7] == 0b101
    assert graph.blocking_uses[1] == 0b010
    assert graph.cones[1] == 0b110
    assert graph.backward.cones[1] == 0b110
    assert local_gate_axes(ir.instructions[1], tuple(range(8)), 4) is None
    with pytest.raises(ValueError, match="nonlocal"):
        local_gate_axes(ir.instructions[1], (0, 4, 2, 3, 1, 5, 6, 7), 4)
    with pytest.raises(ValueError, match="nonlocal"):
        local_gate_axes(ir.instructions[1], (0, 7, 2, 3, 4, 5, 6, 1), 4)


def test_local_slot_tie_keeps_next_host_replacement(monkeypatch):
    """Using the first tied local slot would require four host exchanges."""
    import torch

    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        place,
    )

    rng = Random(86)
    circuit = fq.Circuit(8, dtype=torch.complex64)
    for wire in range(8):
        circuit.ry(wire, rng.uniform(-2, 2))
    for _ in range(32):
        wires = list(range(8))
        rng.shuffle(wires)
        for target, control in zip(wires[::2], wires[1::2], strict=True):
            circuit.gate("cry", (control, target), theta=rng.random())
            circuit.cz(control, target).rx(target, rng.random())

    route = _replay_two_hosts(monkeypatch, circuit, 8, 4, torch.complex64, 2e-6)
    model = ShardCost.for_topology(6, world_size=4, local_world_size=2)
    key, _ = place(route, model, link_times(model, 2))
    assert key[0] == 3 * (model.shard_bytes // 2)


@pytest.mark.parametrize("name", ["cry", "cy"])
def test_two_host_control_schedule_matches_dense_state(monkeypatch, name):
    """Replay all 16 rank-local intervals with exact CPU permutations between them."""
    import torch

    n = 8
    world = 16
    rng = Random(174)
    circuit = fq.Circuit(n, dtype=torch.complex128)
    for wire in range(n):
        circuit.ry(wire, rng.random())
    for layer in range(3):
        targets = list(range(4, n))
        rng.shuffle(targets)
        for i, target in enumerate(targets):
            kwargs = {"theta": rng.random()} if name == "cry" else {}
            circuit.gate(name, ((i + layer) % 4, target), **kwargs).rx(
                target, rng.random()
            )
    _replay_two_hosts(monkeypatch, circuit, n, world, torch.complex128, 1e-12)


@pytest.mark.parametrize(
    "world,seed,depth,exchanges",
    [(4, 1, 12, 1), (8, 1, 12, 1), (4, 100, 22, 2), (8, 6, 22, 2)],
)
def test_commuting_controls_reduce_host_exchanges(
    monkeypatch, world, seed, depth, exchanges
):
    """Compare every amplitude after reordering controls separated by CZ gates."""
    import torch

    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        place,
    )

    n = 8
    rng = Random(seed)
    circuit = fq.Circuit(n, dtype=torch.complex64)
    for q in range(n):
        circuit.ry(q, rng.uniform(-2, 2))
    for _ in range(depth):
        qubits = list(range(n))
        rng.shuffle(qubits)
        for i in range(0, n, 2):
            target, control = qubits[i : i + 2]
            circuit.gate("cry", (control, target), theta=rng.random())
            circuit.cz(control, target).rx(target, rng.random())

    candidate = _replay_two_hosts(monkeypatch, circuit, n, world, torch.complex64, 2e-6)
    bits = world.bit_length() - 1
    model = ShardCost.for_topology(
        n - bits, world_size=world, local_world_size=world // 2
    )
    key, _ = place(candidate, model, link_times(model, bits))
    # The deeper cases needed three half-shard transfers before the retry.
    assert key[0] == exchanges * (model.shard_bytes // 2)


def _replay_two_hosts(monkeypatch, circuit, n, world, dtype, tol):
    import torch

    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    ir = circuit.to_ir()
    scheduled, order, plan = select_forward_layout(
        ir, merge=True, world_size=world, local_world_size=world // 2
    )
    assert plan is not None and plan.swaps
    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: world)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    workers = []
    for rank in range(world):
        workers.append(
            sweep._ShardedForwardSweep(
                scheduled,
                device="cpu",
                dtype=dtype,
                local_world_size=world // 2,
                fuse_cross_shard_gates=False,
            )
        )
    mapping = tuple(range(n))
    free = 0
    for segment in plan.segments:
        following = segment.logical_to_physical
        state = torch.stack([s.shard_state.amplitudes[0] for s in workers], dim=1)
        axes = [mapping[following.index(i)] for i in range(n)]
        state = state.reshape([2] * n).permute(axes).reshape(-1, world)
        mapping = following
        for rank, worker in enumerate(workers):
            worker.shard_state.amplitudes[0].copy_(state[:, rank])
            worker.persistent_mapping = list(mapping)
            index = segment.start_instruction
            while index < segment.stop_instruction:
                index = worker.after_swap(index)
            assert index == segment.stop_instruction and worker.communication_bytes == 0
        free += sum(
            local_gate_axes(g, mapping, n - plan.rank_bits) is None
            for g in scheduled.instructions[
                segment.start_instruction : segment.stop_instruction
            ]
        )
    assert free > 0
    physical = torch.stack([s.shard_state.amplitudes[0] for s in workers], dim=1)
    actual = (
        physical.reshape([2] * n)
        .permute([mapping[order[q]] for q in range(n)])
        .reshape(1, -1)
    )
    torch.testing.assert_close(actual, circuit.state(), rtol=tol, atol=tol)
    return scheduled, order, plan


@pytest.mark.parametrize("unused,expected", [(0, 1), (3, 2)])
def test_rank_slot_cost_reuse_preserves_local_axis_changes(unused, expected):
    from unittest.mock import patch

    from flagquantum.runtime.executors.statevector.sharding.communication import (
        topology,
    )

    circuit = fq.Circuit(12)
    active = [wire for wire in range(9) if wire != unused]
    for wire in [*active, 9, *active]:
        circuit.h(wire)
    ir = circuit.to_ir()
    plan = plan_persistent_statevector_layout(ir, world_size=8)
    assert plan.swaps[0].local_physical_qubit == unused
    model = ShardCost(9)
    identity = tuple(range(12))
    links = (1.0, 2.0, 3.0)
    expected_placement = topology.contiguous(ir, identity, plan, rank_order=(11, 9, 10))
    with (
        patch.object(
            topology, "_local_tile_cost", wraps=topology._local_tile_cost
        ) as price,
        patch.object(topology, "contiguous", wraps=topology.contiguous) as materialize,
    ):
        key, placement = topology.place((ir, identity, plan), model, links)
    assert price.call_count == expected
    assert materialize.call_count <= expected
    assert placement == expected_placement
    program, _, layout = placement
    transport = topology.boundary_transport(model, 3, layout.swaps, links=links)
    assert key[1] == transport.cost + topology._local_tile_cost(program, layout, model)


@pytest.mark.parametrize("unused", [0, 3])
def test_logical_route_pricing_matches_remapped_prefix_and_tiles(unused):
    from flagquantum.runtime.executors.statevector.sharding.communication import (
        topology,
    )

    # Logical wire 9 starts local. Looking at its unplaced index would
    # incorrectly disqualify the prefix from local projection.
    physical = fq.Circuit(12)
    logical = fq.Circuit(12)
    order = (0, 9, 2, 3, 4, 5, 6, 7, 8, 1, 10, 11)
    active = [wire for wire in range(9) if wire != unused]
    for wire in [*active, 9, *active]:
        physical.ry(wire, 0.25)
        logical.ry(order[wire], 0.25)
    program = physical.to_ir()
    plan = plan_persistent_statevector_layout(program, world_size=8)
    model = ShardCost.for_topology(9, world_size=8, local_world_size=4)
    links = link_times(model, 3)
    expected = topology.rank_placement(
        (program, order, plan), model, links, logical=False
    )
    actual = topology.rank_placement(
        (logical.to_ir(), order, plan), model, links, logical=True
    )
    assert actual == expected
    assert actual[0][3] == 0


@pytest.mark.parametrize("seed", [42, 778])
def test_long_sweep_uses_fewer_joint_boundaries(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning import (
        multirank,
    )

    rng = Random(seed)
    circuit = fq.Circuit(32)
    for wire in range(32):
        circuit.ry(wire, rng.uniform(-2, 2))
    for _ in range(80):
        wires = list(range(32))
        rng.shuffle(wires)
        for target, control in zip(wires[::2], wires[1::2], strict=True):
            circuit.gate("cry", (control, target), theta=rng.random())
            circuit.cz(control, target).rx(target, rng.random())
    ir = circuit.to_ir()
    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "0")
    before = _check(ir, 8, local_world_size=8)
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "1")
    after = _check(ir, 8, local_world_size=8)
    model = ShardCost(29)
    sent, cost = multirank._traffic(before, model)
    payload, estimate = multirank._traffic(after, model)
    assert payload < sent and estimate < cost
    assert 8 < len(after.segments) - 1 <= 18
    assert len(after.segments) < len(before.segments)
    assert _check(ir, 8, local_world_size=8) == after
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "0")
    assert _check(ir, 8, local_world_size=8) == before


def test_serial_beam_shares_heads_for_identical_pending_gates(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    circuit = fq.Circuit(4)
    circuit.cx(0, 1)
    ir = circuit.to_ir()
    graph = multirank._dependencies(ir, 2)
    # Both rank sets block the same gate. Only the second can immediately
    # release it by evicting the other idle qubit.
    first = multirank._State((0, 1), 1)
    second = multirank._State((0, 2), 1)
    graph = replace(graph, serial=[first, second])
    calls = []
    blocked = multirank._Dependencies.blocked

    def track(self, wire, remaining):
        calls.append((wire, remaining))
        return blocked(self, wire, remaining)

    monkeypatch.setattr(multirank._Dependencies, "blocked", track)
    result = multirank._search(ir, graph)
    assert result == multirank._State((2, 3), 0, second)
    assert calls == [(w, 1) for w in range(4)]


@pytest.mark.parametrize("seed", [42, 778])
def test_deep_pipeline_changes_only_local_axes(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    rng = Random(seed)
    circuit = fq.Circuit(32)
    for q in range(32):
        circuit.ry(q, rng.random())
    for _ in range(80):
        qubits = rng.sample(range(32), 32)
        for a, b in zip(qubits[::2], qubits[1::2], strict=True):
            circuit.gate("cry", (a, b), theta=rng.random())
            circuit.cz(a, b).rx(b, rng.random())
    ir = circuit.to_ir()
    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_PIPELINE", "0")
    _, old, before = multirank.multi_layout(ir, 8, merge=True, local_world_size=8)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_PIPELINE", "1")
    _, new, after = multirank.multi_layout(ir, 8, merge=True, local_world_size=8)
    assert before is not None and after is not None
    perm = tuple(new[old.index(q)] for q in range(32))
    assert 0 < perm[0] < 24
    assert perm[perm[0]] == 0
    assert perm[24:] == tuple(range(24, 32))
    for left, right in zip(before.swaps, after.swaps, strict=True):
        assert left.before_instruction == right.before_instruction
        assert left.sharded_physical_qubit == right.sharded_physical_qubit
        assert perm[left.local_physical_qubit] == right.local_physical_qubit
    assert _check(ir, 8, local_world_size=8) == after
    monkeypatch.setenv("FQ_STATEVECTOR_SECTOR_COPY", "0")
    assert _check(ir, 8, local_world_size=8) == before
