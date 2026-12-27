"""Rank-invariant layout and local startup scoring."""

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.planning.cost import ShardCost

pytestmark = pytest.mark.unit


def test_exchange_and_memory_priors():
    model = ShardCost(26)
    assert model.exchange(2) == 2 * model.exchange(1)
    assert model.exchange(1) > model.tile((3, 4)) > ShardCost(21).tile((3, 4))
    assert model.tile((0, 1, 2, 3)) > model.tile((2, 3, 4, 5))
    assert ShardCost(26, link=90000).exchange(1) > model.exchange(1)


def test_fp64_cost_uses_double_width_state_shards():
    fp64 = ShardCost.for_topology(
        24,
        world_size=16,
        local_world_size=8,
        state_dtype=torch.complex128,
    )
    fp32 = ShardCost.for_topology(24, world_size=16, local_world_size=8)

    assert fp64.state_dtype == torch.complex128
    assert fp64.shard_bytes == 2 * fp32.shard_bytes
    assert fp64.exchange(2) > fp32.exchange(2)
    with pytest.raises(ValueError, match="complex64 or complex128"):
        ShardCost(24, state_dtype=torch.float64)


@pytest.mark.parametrize(
    ("world_size", "local_world_size", "expected"),
    [
        (8, 8, frozenset()),
        (16, 8, frozenset({3})),
        (16, 16, frozenset()),
        (32, 8, frozenset({3, 4})),
    ],
)
def test_topology_cost_marks_rank_bits_that_cross_nodes(
    world_size, local_world_size, expected
):
    model = ShardCost.for_topology(
        24,
        world_size=world_size,
        local_world_size=local_world_size,
    )
    assert model.cross_node_rank_bits == expected
    assert model.cross_node_scale > 1.0


@pytest.mark.parametrize(
    ("world_size", "local_world_size"),
    [(0, 1), (8, 0), (12, 4), (16, 6), (8, 16)],
)
def test_topology_cost_rejects_invalid_rank_grids(world_size, local_world_size):
    with pytest.raises(ValueError, match="powers of two"):
        ShardCost.for_topology(
            24,
            world_size=world_size,
            local_world_size=local_world_size,
        )


@pytest.mark.parametrize(
    ("axes", "intra_targets", "cross_targets"),
    [
        ((2, 3), 1, 2),
        ((1, 2, 3), 3, 4),
        ((0, 1, 2, 3), 7, 8),
    ],
)
def test_cross_node_joint_cost_prices_each_destination_sector(
    monkeypatch, axes, intra_targets, cross_targets
):
    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        joint_cost,
    )

    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "1")
    model = ShardCost.for_topology(24, world_size=16, local_world_size=8)
    direct = joint_cost(model, 4, axes, direct=True)
    assert direct is not None

    width = len(axes)
    sectors = 1 << width
    small = ShardCost.for_topology(24 - width + 1, world_size=16, local_world_size=8)
    per_target = small.shard_bytes / (2 * small.link)
    intra_link = small.launch + per_target
    cross_link = small.launch + per_target * small.cross_node_scale
    memory = 2 * (1 - 1 / sectors) * model.shard_bytes / model.memory
    assert direct == pytest.approx(
        intra_targets * intra_link + cross_targets * cross_link + memory
    )
    assert direct < (sectors - 1) * cross_link + memory


def test_single_node_joint_cost_keeps_legacy_pricing(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        joint_cost,
    )

    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "1")
    model = ShardCost(26)
    for width in (2, 3, 4):
        assert joint_cost(model, 4, tuple(range(width)), direct=True) == pytest.approx(
            ((1 << width) - 1)
            * (model.launch + (8 << (model.local_bits - width + 1)) / (2 * model.link))
            + 2 * (1 - 1 / (1 << width)) * model.shard_bytes / model.memory
        )


def test_cold_cost_once_per_variant():
    model = ShardCost(21)
    bits = ((3, 4), (5, 6), (7, 8), (9, 10), (4, 5), (8, 9))
    split = ((0, 1, 2, 3), (4, 5))
    bridge = ((0, 1, 2, 3, 4, 5),)
    assert model.schedule(bridge, bits) < model.schedule(split, bits)
    missing = frozenset({9})
    penalty = model.schedule(bridge, bits, missing) - model.schedule(bridge, bits)
    assert penalty > 0
    assert model.schedule(bridge * 2, bits, missing) - model.schedule(
        bridge * 2, bits
    ) == pytest.approx(penalty)
    assert model.schedule(split, bits, missing) == model.schedule(split, bits)


def test_rank_boundary_separates_local_work(monkeypatch):
    model = ShardCost(21)
    ir = fq.Circuit(22).ry(0, 0.2).cx(0, 21).ry(0, 0.1).to_ir()
    expected = 2 * model.tile((20,)) + model.exchange(1)
    for flag in ("0", "1"):
        monkeypatch.setenv("FQ_STATEVECTOR_SHARD_AOT", flag)
        assert model.layout(ir, 1) == pytest.approx(expected)


def test_layout_keeps_a_lower_traffic_candidate(monkeypatch):
    import random

    from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
        select_forward_layout,
    )

    rng = random.Random(1112)
    circuit = fq.Circuit(25)
    for _ in range(12):
        wires = list(range(25))
        for wire in wires:
            circuit.ry(wire, rng.uniform(-2, 2))
        rng.shuffle(wires)
        for a, b in zip(wires[::2], wires[1::2], strict=False):
            circuit.cx(a, b)
    ir = circuit.to_ir()
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "0")
    _, _, traffic = select_forward_layout(ir, merge=True)
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
    _, _, selected = select_forward_layout(ir, merge=True)
    assert selected is not None and traffic is not None
    assert selected.layout_swap_count <= traffic.layout_swap_count


@pytest.mark.parametrize("replay", [False, True])
def test_tile_cost_reuses_only_equivalent_address_classes(replay: bool) -> None:
    model = ShardCost(25, local_replay=replay)
    high = model.tile((2, 3, 4, 5))
    assert model.tile((16, 9, 7, 3)) == high
    assert model.tile((16, 9, 7, 1)) > high
    assert model.tile((16, 9, 7, 0)) == model.tile((0, 1, 2, 3))
    assert model.tile((2, 3, 4, 5), bridge=True) > high
    assert ShardCost(25, launch=60, local_replay=replay).tile((2, 3, 4, 5)) == high + 32
