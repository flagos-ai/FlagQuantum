"""Compare disjoint coordinate tiles with statevectors and exact sparse sums."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.pauli_propagation.sharded import ShardedPauliPlan
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan

pytest.importorskip("numpy")

pytestmark = pytest.mark.unit


@pytest.mark.unit
def test_affine_clifford_signs_and_partner_masks() -> None:
    circuit = (
        fq.Circuit(3)
        .x(0)
        .h(1)
        .rz(1, 0.181)
        .ry(0, -0.27)
        .rxx(1, 2, 0.73)
        .cx(2, 1)
        .s(0)
        .iswap(0, 2)
        .ryy(1, 0, 0.6)
        .swap(2, 0)
        .rx(0, 0.4)
        .rzz(1, 0, -0.53)
        .rx(1, 0.3)
        .rz(1, 0.2)
        .rx(0, -0.08)
    )
    ir = circuit.to_ir()
    sparse = SparsePauliPlan(ir)
    for letters in itertools.product("IXZY", repeat=3):
        label = "".join(letters)
        ref = sparse.readout(label, return_terms=True)
        result = ShardedPauliPlan(ir, label, devices=(0,), backend="cpu").readout()
        assert result.term_count == ref.term_count
        assert result.expectation == pytest.approx(ref.expectation, abs=1e-13)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.distributed_accel]),
    ],
)
def test_qaoa_edge_against_statevector(backend: str) -> None:
    if (
        backend == "cuda"
        and pytest.importorskip("cupy").cuda.runtime.getDeviceCount() < 2
    ):
        pytest.skip("Two CUDA devices required")
    n = 7
    c = fq.Circuit(n)
    for q in range(n):
        c.h(q)
    for q in range(1, n):
        c.rzz(0, q, -0.31 * (1 + 0.017 * q))
    for q in range(n):
        c.rx(q, 0.37)
    z = torch.tensor([1.0, -1.0])
    state = c.state().reshape(2, 2, -1)
    expected = (
        (state.abs().square().sum(dim=-1).cpu() * z[:, None] * z[None, :]).sum().item()
    )
    label = "ZZ" + "I" * (n - 2)
    plan = ShardedPauliPlan(c.to_ir(), label, devices=(1, 0), backend=backend)
    result = plan.readout()
    assert result.expectation == pytest.approx(expected, abs=1e-6)
    assert result.term_count == SparsePauliPlan(c.to_ir()).readout(label).term_count
    assert result.distribution_semantics == "sharded_across_ranks"
    assert not result.scalability_claim_allowed
    a, b = result.rank_placement
    assert a.start == 0 and a.stop == b.start and b.stop == plan.size
    assert a.term_count + b.term_count == result.term_count
    assert result.intra_node_communication_bytes == (32 if backend == "cuda" else 0)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
def test_shared_memory_and_warp_pairs(backend: str) -> None:
    if backend == "cuda":
        pytest.importorskip("cupy")
    c = fq.Circuit(12)
    for i in range(12):
        c.h(i)
    for i in range(8):
        c.rz(i, 0.12)
    for i in range(12):
        c.rz(i, 0.19)
    ir = c.to_ir()
    ranks = 2 if backend == "cpu" else 1
    plan = ShardedPauliPlan(ir, "X" * 12, devices=tuple(range(ranks)), backend=backend)
    result = plan.readout()
    assert result.term_count == 4096
    assert result.expectation == pytest.approx(
        math.cos(0.31) ** 8 * math.cos(0.19) ** 4, abs=1e-13
    )
    assert result == plan.readout()


@pytest.mark.unit
def test_refuse_replication_and_allow_nonlocal_merges() -> None:
    ir = fq.Circuit(2).to_ir()
    for devices in ((), (1, 1), (0, 1, 2), (-1,)):
        with pytest.raises(ValidationError):
            ShardedPauliPlan(ir, "II", devices=devices, backend="cpu")
    with pytest.raises(CapabilityError, match="boundaries"):
        ShardedPauliPlan(ir, "II", devices=(0, 1), backend="cpu")
    c = fq.Circuit(10)
    for q in range(10):
        c.h(q)
    for _ in range(2):
        for q in range(10):
            c.rz(q, 0.3)
    plan = ShardedPauliPlan(c.to_ir(), "X" * 10, devices=(0,), backend="cpu")
    assert plan.readout().expectation == pytest.approx(math.cos(0.6) ** 10)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.distributed_accel]),
    ],
)
def test_multibit_pair_and_rank_reordering(backend: str) -> None:
    if (
        backend == "cuda"
        and pytest.importorskip("cupy").cuda.runtime.getDeviceCount() < 2
    ):
        pytest.skip("Two CUDA devices required")
    # The Y generator is the XOR of the X and Z generators on qubit 31.
    c = fq.Circuit(32).h(31).ry(31, 0.44).rx(31, 0.27).rz(31, -0.61)
    for i in range(9):
        c.h(i).rz(i, 0.13 + 0.015 * i)
    label = "X" * 9 + "I" * 22 + "X"
    plan = ShardedPauliPlan(c.to_ir(), label, devices=(1, 0), backend=backend)
    ref = SparsePauliPlan(c.to_ir()).readout(label)
    result = plan.readout()
    assert result.term_count == ref.term_count
    assert result.expectation == pytest.approx(ref.expectation, abs=1e-13)
    assert all(r.term_count for r in result.rank_placement)
    assert result == plan.readout()


def _maxcut_star(n: int, depth: int) -> fq.Circuit:
    circuit = fq.Circuit(n)
    for i in range(n):
        circuit.h(i)
    for layer in range(depth):
        for i in range(1, n):
            circuit.rzz(0, i, -(0.31 + 0.04 * layer) * (1 + 0.017 * i))
        for i in range(n):
            circuit.rx(i, 0.37 - 0.023 * layer)
    return circuit


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.distributed_accel]),
    ],
)
@pytest.mark.parametrize("n,depth", [(6, 3), (7, 4), (8, 2)])
def test_multilayer_qaoa_against_statevector(backend: str, n: int, depth: int) -> None:
    if backend == "cuda":
        cp = pytest.importorskip("cupy")
        if (
            cp.cuda.runtime.getDeviceCount() < 2
            or not cp.cuda.runtime.deviceCanAccessPeer(0, 1)
        ):
            pytest.skip("Peer-connected CUDA devices required")
    c = _maxcut_star(n, depth)
    label = "ZZ" + "I" * (n - 2)
    ref = SparsePauliPlan(c.to_ir()).readout(label)
    z = torch.tensor([1.0, -1.0])
    probs = c.state().reshape(2, 2, -1).abs().square().sum(dim=-1).cpu()
    expected = (probs * z[:, None] * z[None, :]).sum().item()
    plan = ShardedPauliPlan(c.to_ir(), label, devices=(1, 0), backend=backend)
    result = plan.readout()
    assert result == plan.readout()
    assert result.term_count == ref.term_count
    assert result.expectation == pytest.approx(ref.expectation, abs=1e-12)
    assert result.expectation == pytest.approx(expected, abs=1e-6)
    count = result.p2p_counts.get("coefficient_vectors", 0)
    assert (count > 0) == (depth >= 3)
    assert result.intra_node_communication_bytes == count * plan.local * 8 + (
        32 if backend == "cuda" else 0
    )
    assert result.inter_node_communication_bytes == 0


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.distributed_accel]),
    ],
)
def test_last_gate_exchanges_and_small_ranks(backend: str) -> None:
    if backend == "cuda":
        cp = pytest.importorskip("cupy")
        if (
            cp.cuda.runtime.getDeviceCount() < 2
            or not cp.cuda.runtime.deviceCanAccessPeer(0, 1)
        ):
            pytest.skip("Peer-connected CUDA devices required")
    ir = fq.Circuit(1).ry(0, 0.23).ry(0, -0.41).ry(0, 0.01).to_ir()
    result = ShardedPauliPlan(ir, "X", devices=(0, 1), backend=backend).readout()
    assert result.term_count == 2
    assert result.expectation == pytest.approx(math.sin(-0.17), abs=1e-13)
    assert result.p2p_counts == {"coefficient_vectors": 4}

    # The last Y rotation couples X and Z coordinates across both
    # a rank boundary and a nonzero index offset on the receiving rank.
    mixed = fq.Circuit(1).ry(0, 0.43).rx(0, -0.23).rz(0, 0.31).to_ir()
    expected = SparsePauliPlan(mixed).readout("X")
    pair = ShardedPauliPlan(mixed, "X", devices=(1, 0), backend=backend)
    got = pair.readout()
    assert pair.local == 2
    assert got.p2p_counts == {"coefficient_vectors": 2}
    assert got.term_count == expected.term_count
    assert got.expectation == pytest.approx(expected.expectation, abs=1e-13)


@pytest.mark.unit
def test_autotune_rejects_invalid_devices() -> None:
    ir = fq.Circuit(1).to_ir()
    for devices in ((), (0, 0), (-1,), (True,)):
        with pytest.raises(ValidationError):
            ShardedPauliPlan.autotune(ir, "X", devices=devices)


@pytest.mark.gpu
@pytest.mark.distributed_accel
def test_autotune_compact_peer_read() -> None:
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 2 or not all(
        cp.cuda.runtime.deviceCanAccessPeer(i, 1 - i) for i in (0, 1)
    ):
        pytest.skip("Peer-connected CUDA devices required")
    ir = _maxcut_star(7, 3).to_ir()
    label = "ZZIIIII"
    best, samples = ShardedPauliPlan.autotune(ir, label, devices=(1, 0))
    assert set(samples) == {1, 2}
    assert best.devices == (1, 0)[: min(samples, key=samples.__getitem__)]
    reference = SparsePauliPlan(ir).readout(label)
    for devices in ((1,), (1, 0)):
        plan = ShardedPauliPlan(ir, label, devices=devices)
        result = plan.readout()
        assert result.expectation == pytest.approx(reference.expectation, abs=1e-12)
        assert result.term_count == reference.term_count
        stride = 8 * len(devices)
        assert result.rank_placement[0].workspace_bytes == (
            stride * plan.local + 16 * (plan.local // 256 + 1)
        )
        if len(devices) == 2:
            assert result.network_backend == "cuda_peer_read"
    assert best.readout().term_count == reference.term_count


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.distributed_accel]),
    ],
)
@pytest.mark.parametrize("width,anchors", [(128, 1), (128, 6), (128, 9), (43, 10)])
def test_sparse_shards_wide_chain(backend: str, width: int, anchors: int) -> None:
    if (
        backend == "cuda"
        and pytest.importorskip("cupy").cuda.runtime.getDeviceCount() < 2
    ):
        pytest.skip("Two devices required")
    c = fq.Circuit(width)
    for i in range(anchors):
        c.h(i)
    for i in reversed(range(anchors, (width - 1))):
        gate = c.rxx if (i - anchors) % 2 == 0 else c.rzz
        if i == width - 2:
            gate(i, i + 1, 0.19)
        gate(i, i + 1, 0.91)
    for i in range(anchors):
        c.rz(i, 0.4)
    label = "X" * anchors + "Z" + "I" * ((width - 1) - anchors)
    plan = ShardedPauliPlan(
        c.to_ir(), label, devices=(1, 0), backend=backend, layout="sparse"
    )
    result = plan.readout()
    assert result == plan.readout()
    assert plan.size == 1 << (width - 1)
    assert result.term_count == (width - anchors) * 2**anchors
    assert all(r.term_count == result.term_count // 2 for r in result.rank_placement)
    assert result.expectation == pytest.approx(
        math.cos(0.4) ** anchors * math.cos(0.91), abs=1e-12
    )
    assert not result.p2p_counts


@pytest.mark.unit
def test_sparse_rank_invariants() -> None:
    c = fq.Circuit(2).rz(0, 0.4).rz(0, 0.5)
    with pytest.raises(CapabilityError, match="independent splits"):
        ShardedPauliPlan(
            c.to_ir(), "XI", devices=(0, 1), layout="sparse", backend="cpu"
        )
    with pytest.raises(ValidationError, match="layout"):
        ShardedPauliPlan(c.to_ir(), "XI", devices=(0,), layout="invalid")
    c = fq.Circuit(3).rzz(1, 2, 0.6).rxx(0, 1, 0.2)
    plan = ShardedPauliPlan(
        c.to_ir(), "ZII", devices=(0, 1, 2, 3), layout="sparse", backend="cpu"
    )
    result = plan.readout()
    assert sorted(r.term_count for r in result.rank_placement) == [0, 1, 1, 1]
    assert result.expectation == pytest.approx(math.cos(0.2))


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.distributed_accel]),
    ],
)
def test_sparse_wide_clifford_and_reused_seed(backend: str) -> None:
    if (
        backend == "cuda"
        and pytest.importorskip("cupy").cuda.runtime.getDeviceCount() < 2
    ):
        pytest.skip("Two devices required")
    circuit = fq.Circuit(1024)
    # Exercise the general path with more gates than the bounded prefix
    # supports. The Clifford run moves the rotation through a word boundary.
    circuit.h(1023).rz(1023, 0.27)
    for _ in range(514):
        circuit.h(512)
    circuit.swap(1023, 0).rz(0, -0.16).h(31).rz(31, 0.41).swap(31, 32)
    label = "X" + "I" * 31 + "X" + "I" * 991
    ir = circuit.to_ir()
    reference = SparsePauliPlan(ir).readout(label, return_terms=True)
    plan = ShardedPauliPlan(ir, label, devices=(1, 0), backend=backend, layout="sparse")
    result = plan.readout()
    assert result == plan.readout()
    assert result.term_count == reference.term_count == 4
    assert result.expectation == pytest.approx(reference.expectation, abs=1e-12)
