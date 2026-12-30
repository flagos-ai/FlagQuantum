"""Compare independent open-chain intervals with full statevector derivatives."""

import pytest
import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.distributed import placement
from flagquantum.simulation.tensor_network.chain_transfer import (
    ChainTransfer,
    transfer_pullback,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "depth,parts,n",
    [
        (6, 1, 8),
        (6, 2, 8),
        (6, 8, 16),
        (8, 2, 8),
        (10, 4, 8),
        (10, 2, 8),
        (10, 1, 8),
        (10, 2, 12),
        (10, 1, 10),
        (12, 2, 8),
        (14, 2, 8),
        (16, 2, 8),
    ],
)
@pytest.mark.parametrize("seed", [0, 283])
def test_unequal_rotation_families_and_reordered_angles(
    depth: int, parts: int, n: int, seed: int
) -> None:
    device = torch.device("cpu")
    rng = torch.Generator().manual_seed(seed)
    family = torch.randint(3, (depth, n), generator=rng)
    angles = torch.randn((depth, n), dtype=torch.float64, generator=rng) * bool(seed)
    angles.requires_grad_()
    z = (*range(0, n, 2), n - 1)
    full = fq.Circuit(n, device="cpu", dtype=torch.complex128)
    reduced = fq.Circuit(n, device="cpu", dtype=torch.complex128)
    order = []
    values = []
    position = 0
    for layer in range(depth):
        for i in range(n):
            gate = int(family[layer, i])
            theta = angles[layer, i]
            (full.rx, full.ry, full.rz)[gate](i, theta=theta)
            if layer < depth - 1 or i in z:
                (reduced.rx, reduced.ry, reduced.rz)[gate](i, theta=theta)
                order.append(position)
                values.append(theta)
                position += 1
        for i in range(layer % 2, n - 1, 2):
            full.cx(i, i + 1)
            if layer < depth - 1:
                reduced.cx(i, i + 1)
                position += 1
    ir = ensure_circuit_ir(reduced)
    permutation = tuple(reversed(order))
    packed = torch.stack(list(reversed(values)))
    width = n // parts
    blocks = []
    boundaries = []
    for i in range(parts):
        transfer = ChainTransfer.build(
            ir, permutation, z, i * width, (i + 1) * width, device
        )
        assert transfer is not None
        assert transfer.transfer_count == (
            (width + 2) // 4 if depth == 10 else width // 2
        )
        if depth > 10:
            with pytest.raises(ValueError, match="open-end vector"):
                transfer.boundary(packed, vector=False)
            blocks.append(transfer.boundary(packed, vector=True))
            boundaries.append(transfer.boundary(packed, vector=True))
            continue
        blocks.append(transfer.boundary(packed, vector=False))
        boundary = transfer.boundary(packed, vector=parts == 2)
        if parts == 2:
            expected_edge = blocks[-1][0] if i == 0 else blocks[-1][:, 0]
            torch.testing.assert_close(boundary, expected_edge, rtol=1e-10, atol=1e-12)
        boundaries.append(boundary)
        assert blocks[-1].nbytes == transfer.matrix_bytes
    # The exchange is detached. Each rank differentiates only its own
    # interval and the scalar reduction must count the objective once.
    peers = torch.stack(boundaries).detach()
    side = 1 << (depth - 2)
    assert peers.shape == ((2, side) if parts == 2 else (parts, side, side))
    contributions = [
        transfer_pullback(packed, boundary, peers, rank)
        for rank, boundary in enumerate(boundaries)
    ]
    reduced_value = torch.stack(contributions).sum(0)
    if depth > 10:
        actual = (blocks[0] @ blocks[1]).real
    else:
        result = blocks[0][0]
        for block in blocks[1:]:
            result = result @ block
        actual = result[0].real
    torch.testing.assert_close(reduced_value[0], actual, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(
        reduced_value[1:],
        torch.autograd.grad(actual, packed, retain_graph=True)[0],
        rtol=1e-10,
        atol=1e-12,
    )
    expected = full.expectation_ps(z=list(range(n))).real.sum()
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(actual, angles)[0],
        torch.autograd.grad(expected, angles)[0],
        rtol=1e-10,
        atol=1e-12,
    )
    assert ChainTransfer.build(ir, permutation, z[:-1], 0, n, device) is None
    assert ChainTransfer.build(ir, permutation, z, 1, n, device) is None
    assert ChainTransfer.build(ir, permutation[:-1], z, 0, n, device) is None


@pytest.mark.parametrize("mismatch", ["rank", "world", "host", "group"])
def test_interval_rejects_changed_placement(
    monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import (
        distributed_sliced_reverse as reverse,
    )

    group = object()
    chain = Mock()
    chain.interval.local_world_size = 4
    chain.interval.world = 8 if mismatch == "world" else 4
    chain.interval.rank = 1 if mismatch == "rank" else 0
    chain.group = object() if mismatch == "group" else group
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(
        placement,
        "resolve_local_world_size",
        lambda size: 2 if mismatch == "host" else size,
    )
    with pytest.raises(RuntimeError, match="interval placement"):
        reverse._execute_validated_sliced_reverse(
            None, None, None, (), process_group=group, _chain_replay=chain
        )
    chain.run.assert_not_called()


@pytest.mark.parametrize("world,local", [(2, 1), (2, 2), (4, 4), (8, 8)])
@pytest.mark.parametrize(
    "cached,admitted", [(True, True), (False, True), (True, False), (False, False)]
)
def test_interval_binds_only_on_miss_or_fallback(
    monkeypatch: pytest.MonkeyPatch,
    cached: bool,
    admitted: bool,
    world: int,
    local: int,
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import training

    class ReachedReverseError(Exception):
        pass

    class ReachedSlicesError(Exception):
        pass

    group = object()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: world)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(placement, "resolve_local_world_size", lambda size: local)
    monkeypatch.setattr(training, "_resolve_process_group", lambda group: group)
    monkeypatch.setattr(training, "_collective_backend", lambda group: "nccl")
    cone = Mock()
    cone.device.type = "cuda"
    cone.chain = True
    cone.program.n_wires = 64
    cone._grid.return_value = object() if cached else None
    cone.bind_expectation.return_value = (Mock(), 1)
    monkeypatch.setattr(training, "training_cone", Mock(return_value=cone))
    chain = Mock()
    chain.interval.rank = 0
    chain.interval.local_world_size = local
    chain.interval.world = world
    chain.group = group
    chain.run.side_effect = ReachedReverseError
    monkeypatch.setattr(
        training, "prepare_chain", Mock(return_value=chain if admitted else None)
    )
    monkeypatch.setattr(
        training, "_default_sliced_labels", Mock(side_effect=ReachedSlicesError)
    )
    p = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ReachedReverseError if admitted else ReachedSlicesError):
        training.train_distributed_tensor_network(
            object(),
            [p],
            steps=4,
            observable=dict.fromkeys(range(64), "z"),
            process_group=group,
        )
    assert cone.bind_expectation.call_count == int(not cached or not admitted)
    assert chain.run.call_count == int(admitted)


@pytest.mark.parametrize("world", [2, 4, 8])
def test_boundary_payload_does_not_shrink_local_matrix_accounting(world: int) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network.chain_replay import ChainReplay

    interval = Mock()
    interval.world = world
    interval.rank = 0
    interval.transfer.depth = 10
    interval.transfer.width = 24
    interval.transfer.transfer_count = 6
    interval.transfer.matrix_bytes = 256 * 256 * 16
    shape = (world, 256) if world == 2 else (world, 256, 256)
    payload = torch.empty(shape, dtype=torch.complex128)
    interval.graphs.boundaries = [torch.view_as_real(payload)]
    interval.graphs.replay.return_value = torch.zeros(3, dtype=torch.float64)
    replay = ChainReplay(interval, Mock(), Mock(), Mock())
    result = replay.run(torch.zeros(2, dtype=torch.float64))
    assert replay.payload_bytes == (4096 if world == 2 else 1048576)
    assert result.peak_slice_tensor_bytes == max(6, world) * 1048576
