"""Cross-rank MPS accounting must report the same numbers it always did.

`global_mps_tensor_bytes`, `global_mps_bond_dimensions` and
`canonicalize_rank_owned_mps` report per-rank tables. They now assemble those
tables on the device from host-known integers instead of writing each field into
a device vector element by element, which changes how the collectives are fed
but must not change what they return. This module pins the returned values
against the same state read directly and pins the two documented accounting
constants, so a rewrite that transposed a column or dropped an unowned wire
fails here rather than in an artifact.

The collective under test is only exercised at world size one, because these
tests run wherever the suite runs. What that still covers is the value mapping:
which wire's footprint lands in which position, and which counter lands in
which column.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
import torch.distributed as dist

import flagquantum as fq
import flagquantum.runtime.executors.mps.forward as mps_forward
from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.executors.mps.canonicalization import (
    canonicalize_rank_owned_mps,
)
from flagquantum.runtime.executors.mps.distribution import (
    _global_mps_layout,
    _plan_mps_rebalance,
    global_mps_bond_dimensions,
    global_mps_tensor_bytes,
    rebalance_mps_if_needed,
)
from flagquantum.runtime.executors.mps.state import (
    RankOwnedMPSState,
    initial_mps_ownership,
)
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.rank_local import tensor_nbytes
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit

N_WIRES = 4
MAX_BOND = 4
#: One gathered row holds counters, residual and small batches of norms.
ACCOUNTING_MESSAGES = 1
#: One int64 per counter, one float64 per state norm and one float64 for the
#: residual, all with batch size one.
ACCOUNTING_BYTES = 3 * 8 + 1 * 8 + 8


@pytest.fixture
def process_group() -> Iterator[None]:
    """A world-size-one group, reused when the suite already made one."""

    if dist.is_initialized():
        yield
        return
    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


def _owned_state(*, drop: int | None = None) -> RankOwnedMPSState:
    """One rank owning every site of a four-wire state."""

    generator = torch.Generator().manual_seed(20261003)
    vector = torch.randn(2**N_WIRES, dtype=torch.complex128, generator=generator)
    vector = vector / torch.linalg.vector_norm(vector)
    reference = MPSState.from_statevector(
        vector, N_WIRES, config=MPSConfig(max_bond=MAX_BOND)
    )
    ownership = initial_mps_ownership(N_WIRES, 1)
    sites = {wire: reference.tensors[wire] for wire in ownership[0]}
    if drop is not None:
        del sites[drop]
    return RankOwnedMPSState(
        n_qubits=N_WIRES,
        bsz=1,
        rank=0,
        world_size=1,
        config=MPSConfig(max_bond=MAX_BOND),
        local_tensors=sites,
        ownership=ownership,
    )


def test_layout_reduces_bonds_and_rank_bytes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _owned_state()
    state.rank = 1
    state.world_size = 2
    state.ownership = ((0,), (1, 2, 3))
    remote = state.local_tensors.pop(0)
    local_bytes = sum(tensor_nbytes(t) for t in state.local_tensors.values())
    calls = 0

    def reduce_layout(values: torch.Tensor, *, group: object) -> None:
        nonlocal calls
        calls += 1
        assert group is state.process_group
        assert values.tolist() == [0, 4, 2, 0, local_bytes]
        values[0] = remote.shape[3]
        values[3] = tensor_nbytes(remote)

    monkeypatch.setattr(dist, "all_reduce", reduce_layout)
    assert _global_mps_layout(state) == (
        (2, 4, 2),
        (tensor_nbytes(remote), local_bytes),
    )
    assert calls == 1


def test_tensor_bytes_land_on_the_wire_that_owns_them(process_group: None) -> None:
    state = _owned_state()

    assert global_mps_tensor_bytes(state) == tuple(
        tensor_nbytes(state.local_tensors[wire]) for wire in range(N_WIRES)
    )


def test_an_unowned_wire_reports_no_bytes(process_group: None) -> None:
    state = _owned_state(drop=2)

    sizes = global_mps_tensor_bytes(state)

    assert sizes[2] == 0
    assert all(sizes[wire] > 0 for wire in (0, 1, 3))


def test_bond_dimensions_land_on_the_bond_that_owns_them(
    process_group: None,
) -> None:
    state = _owned_state()

    assert global_mps_bond_dimensions(state) == tuple(
        int(state.local_tensors[wire].shape[3]) for wire in range(N_WIRES - 1)
    )


def test_an_unowned_site_reports_no_bond(process_group: None) -> None:
    state = _owned_state(drop=1)

    dimensions = global_mps_bond_dimensions(state)

    assert dimensions[1] == 0
    assert dimensions[0] > 0


def test_an_unbounded_threshold_does_not_rebalance(process_group: None) -> None:
    """An infinite threshold cannot be crossed, so it migrates nothing.

    Compiled site kernels require exactly this threshold, and their buckets are
    sized for the plan, so the decision is settled before any footprint is
    collected. The ownership is compared so a future early return that also
    moved sites would fail here.
    """

    state = _owned_state()
    before = state.ownership

    assert rebalance_mps_if_needed(state, float("inf")) == (False, 0, 0)
    assert state.ownership == before


def _two_site_circuit(gate_count: int) -> fq.Circuit:
    circuit = fq.Circuit(4)
    for index in range(gate_count):
        left = index % 3
        circuit.rxx(left, left + 1, theta=0.01 * (index + 1))
    return circuit


def test_structural_plan_rebalances_skewed_two_site_work() -> None:
    circuit = fq.Circuit(8)
    for layer in range(8):
        for left in range(layer % 2, 3, 2):
            circuit.rxx(left, left + 1, theta=0.01 * (layer + left + 1))
    ir = ensure_circuit_ir(circuit)

    planned = _plan_mps_rebalance(
        ir.instructions,
        n_qubits=8,
        world_size=4,
        batch_size=1,
        element_size=8,
        max_bond=16,
        cutoff=0.0,
        threshold=1.5,
    )

    assert planned is not None
    assert planned == (10, ((0,), (1,), (2,), (3, 4, 5, 6, 7)))
    gate_index, ownership = planned
    assert 1 <= gate_index < 16
    assert tuple(site for shard in ownership for site in shard) == tuple(range(8))
    assert all(ownership)


def test_structural_plan_refuses_data_dependent_cutoff() -> None:
    ir = ensure_circuit_ir(_two_site_circuit(4))

    assert (
        _plan_mps_rebalance(
            ir.instructions,
            n_qubits=4,
            world_size=2,
            batch_size=1,
            element_size=8,
            max_bond=4,
            cutoff=1e-12,
            threshold=1.5,
        )
        is None
    )


def test_untruncated_execution_avoids_runtime_rebalance_probes(
    process_group: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_probe(*args: object, **kwargs: object) -> tuple[bool, int, int]:
        raise AssertionError("untruncated execution must use its structural plan")

    monkeypatch.setattr(mps_forward, "rebalance_mps_if_needed", fail_probe)

    mps_forward.execute_torch_distributed_mps_forward(_two_site_circuit(6))


def test_canonicalization_reports_each_counter_in_its_own_column(
    process_group: None,
) -> None:
    state = _owned_state()

    metrics = canonicalize_rank_owned_mps(state)

    assert metrics.center == N_WIRES - 1
    assert metrics.messages_by_rank == (ACCOUNTING_MESSAGES,)
    assert metrics.bytes_by_rank == (ACCOUNTING_BYTES,)
    # The canonicalization sweeps touch site tensors far larger than the three
    # scalars they report, so the temporary column has to be the largest of the
    # three; a transposed column would put the scalar here instead.
    assert metrics.temporary_bytes_by_rank[0] > metrics.bytes_by_rank[0]
    assert len(metrics.state_norms) == state.bsz
    assert all(value > 0.0 for value in metrics.state_norms)
    assert metrics.residual >= 0.0


@pytest.mark.parametrize("batch", [1, 7, 4096, 4097])
def test_canonical_metrics_pack_small_batches(process_group, monkeypatch, batch):
    site = (
        torch.arange(batch * 2, dtype=torch.float64)
        .view(batch, 1, 2, 1)
        .to(torch.complex128)
    )
    state = RankOwnedMPSState(1, batch, 0, 1, MPSConfig(), {0: site}, ((0,),))
    calls = []
    gather, broadcast = dist.all_gather, dist.broadcast

    def collect(rows, row, **kwargs):
        calls.append(row.numel())
        return gather(rows, row, **kwargs)

    def send(norms, **kwargs):
        calls.append(norms.numel())
        return broadcast(norms, **kwargs)

    monkeypatch.setattr(dist, "all_gather", collect)
    monkeypatch.setattr(dist, "broadcast", send)
    result = canonicalize_rank_owned_mps(state)
    assert calls == ([4 + batch] if batch <= 4096 else [4, batch])
    assert result.messages_by_rank == (len(calls),)
    assert result.bytes_by_rank == ((batch + 4) * 8,)
    assert result.residual == 0
    assert result.state_norms == tuple(site.abs().square().sum((1, 2, 3)).tolist())


def test_balanced_product_work_skips_migration_search(monkeypatch):
    from flagquantum.runtime.executors.mps import distribution

    circuit = fq.Circuit(16)
    for q in range(0, 16, 2):
        circuit.rxx(q, q + 1, 0.3)
    gates = circuit.to_ir().instructions
    splits = distribution.plan_pauli_product_splits(gates, 16)

    def unnecessary(*args):
        pytest.fail("a balanced plan already reaches the gate-work lower bound")

    monkeypatch.setattr(distribution, "_weighted_ownership", unnecessary)
    assert (
        _plan_mps_rebalance(
            gates,
            n_qubits=16,
            world_size=4,
            batch_size=1,
            element_size=8,
            max_bond=None,
            cutoff=0,
            threshold=1.01,
            product_splits=splits,
        )
        is None
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("width", [1, 2, 3])
def test_independent_canonical_prefix_preserves_state_and_vjp(
    process_group, dtype, width
):
    from flagquantum.runtime.executors.mps.canonicalization import _independent_prefix

    gen = torch.Generator().manual_seed(741)
    batch = 3
    n = 5 * width
    sites = {
        q: torch.randn(
            batch,
            1 if q % width == 0 else 2,
            2,
            1 if (q + 1) % width == 0 else 2,
            generator=gen,
            dtype=dtype,
            requires_grad=True,
        )
        for q in range(n)
    }
    state = RankOwnedMPSState(
        n, batch, 0, 1, MPSConfig(), dict(sites), (tuple(range(n)),)
    )
    probe = RankOwnedMPSState(
        n, batch, 0, 1, MPSConfig(), dict(sites), (tuple(range(n)),)
    )
    end, scale, peak = _independent_prefix(probe, 0, n - 1)
    assert end == 4 * width and scale.shape == (batch, 1, 1) and peak > 0
    result = canonicalize_rank_owned_mps(state, independent_components=True)
    assert result.residual < 2e-5

    def amplitude(mapping):
        x = torch.ones(batch, 1, 1, dtype=dtype)
        for q in range(n):
            x = x @ mapping[q][:, :, q % 2, :]
        return x.flatten()

    expected = amplitude(sites)
    actual = amplitude(state.local_tensors)
    tol = 5e-5 if dtype == torch.complex64 else 1e-11
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    inputs = tuple(sites.values())
    grad = torch.randn(batch, generator=gen, dtype=dtype)
    got = torch.autograd.grad(actual, inputs, grad)
    ref = torch.autograd.grad(expected, inputs, grad)
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("terminal", [False, True])
def test_independent_shard_scale_and_gradient(
    dtype: torch.dtype, width: int, terminal: bool
) -> None:
    from flagquantum.runtime.executors.mps.canonicalization import _independent_prefix

    gen = torch.Generator().manual_seed(160)
    batch, size = 3, 4 * width
    first = int(terminal)
    stop = first + size
    sites = {
        first
        + i: torch.randn(
            batch,
            2 if i % width else 1,
            2,
            2 if (i + 1) % width else 1,
            dtype=dtype,
            generator=gen,
            requires_grad=True,
        )
        for i in range(size)
    }
    owned = tuple(sites)
    ownership = ((0,), owned) if terminal else (owned, (stop,))
    state = RankOwnedMPSState(
        size + 1, batch, first, 2, MPSConfig(), dict(sites), ownership
    )
    result = _independent_prefix(state, first, stop)
    assert result is not None
    end, scale, peak = result
    assert end == stop - int(terminal) and peak > 0
    incoming = torch.randn(batch, 1, 1, generator=gen, dtype=dtype)

    def contract(values: dict[int, torch.Tensor], factor: torch.Tensor) -> torch.Tensor:
        for q in owned:
            factor = factor @ values[q][:, :, q % 2, :]
        return factor.flatten()

    actual = contract(state.local_tensors, incoming * scale)
    expected = contract(sites, incoming)
    tol = 5e-5 if dtype == torch.complex64 else 1e-11
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    inputs = tuple(sites.values())
    grad = torch.randn(batch, generator=gen, dtype=dtype)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        rtol=tol,
        atol=tol,
    )


def test_independent_prefix_repeats_bounded_chunks(process_group, monkeypatch):
    from flagquantum.runtime.executors.mps import canonicalization as canonical

    n = 521
    site = torch.tensor([0.6j, 0.8], dtype=torch.complex128).view(1, 1, 2, 1)
    state = RankOwnedMPSState(
        n, 1, 0, 1, MPSConfig(), dict.fromkeys(range(n), site), (tuple(range(n)),)
    )
    batches = []
    factor = canonical.factor_left_canonical_site

    def capture(tensor):
        batches.append(tensor.shape[0])
        return factor(tensor)

    monkeypatch.setattr(canonical, "factor_left_canonical_site", capture)
    result = canonicalize_rank_owned_mps(state, independent_components=True)
    assert batches == [256, 256, 8]
    assert result.residual < 1e-12
    assert abs(result.state_norms[0] - 1) < 1e-12


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"other": 1},
        {"discarded_weight": float("nan")},
        {"method": "svd"},
        {"original_rank": 8},
    ],
)
def test_forward_report_uses_shared_fallback_for_unknown_records(change):
    from flagquantum.runtime.executors.mps.distribution import _ForwardReport

    owners = ((0,), (1, 2))
    slots = [[], [0, 1]]
    a = RankOwnedMPSState(
        3,
        1,
        0,
        2,
        MPSConfig(),
        {0: torch.zeros(1, 1, 2, 2, dtype=torch.complex64)},
        owners,
    )
    b = RankOwnedMPSState(
        3,
        1,
        1,
        2,
        MPSConfig(),
        {
            1: torch.zeros(1, 2, 2, 3, dtype=torch.complex64),
            2: torch.zeros(1, 3, 2, 1, dtype=torch.complex64),
        },
        owners,
    )
    record = {
        "method": "qr",
        "source": "rank_boundary_gate",
        "bond": 0,
        "discarded_weight": 0.0,
        "rank": 2,
        "original_rank": 2,
    }
    records = [
        record,
        {
            **record,
            "method": "exact_autograd",
            "source": "rank_local_gate",
            "bond": 1,
            **change,
        },
    ]
    first = _ForwardReport.prepare(a, slots, [], backend="gloo")
    second = _ForwardReport.prepare(b, slots, records, backend="gloo")
    rows = [first.pack(a), second.pack(b)]
    assert len(rows[0]) == len(rows[1])
    for state, report in ((a, first), (b, second)):
        report.unpack(state, rows)
        assert report.layout == ((2, 3), (32, 144))
        assert report.measured == (None if change else ([], records))
    assert (
        _ForwardReport.prepare(a, [[], list(range(2000))], [], backend="gloo") is None
    )


@pytest.mark.parametrize("batch", [1, 4097])
def test_forward_report_separates_norms_from_layout(process_group, batch):
    from flagquantum.runtime.executors.mps.distribution import _ForwardReport

    site = torch.ones(batch, 1, 2, 1, dtype=torch.complex128)
    state = RankOwnedMPSState(1, batch, 0, 1, MPSConfig(), {0: site}, ((0,),))
    report = _ForwardReport.prepare(state, [[]], [], backend="gloo")
    result = canonicalize_rank_owned_mps(state, report=report)
    assert report.layout == ((), (batch * 32,))
    assert result.state_norms == (2.0,) * batch
    assert result.residual == 0


@pytest.mark.parametrize(
    "size,backend,enabled",
    [(510, "gloo", True), (511, "gloo", False), (511, "nccl", True)],
)
def test_large_layout_only_report_policy(size, backend, enabled):
    from flagquantum.runtime.executors.mps.distribution import _ForwardReport

    owners = (tuple(range(size)), (size,))
    state = RankOwnedMPSState(size + 1, 1, 1, 2, MPSConfig(), {}, owners)
    report = _ForwardReport.prepare(state, [[], []], [], backend=backend)
    assert (report is not None) == enabled
    assert _ForwardReport.prepare(state, [[0], []], [], backend=backend) is not None


@pytest.mark.parametrize(
    "batch,expected", [(1, [64, 5]), (16384, [2] * 34 + [1]), (65536, [1] * 69)]
)
def test_plan_migration_batch_limits(batch, expected):
    from flagquantum.runtime.executors.mps.distribution import _plan_migration_batches

    ownership = ((0,), tuple(range(1, 140)))
    batches = _plan_migration_batches([], {}, 0, ownership, 140, batch, 16)
    assert [len(b.wires) for b in batches] == expected
    assert all((b.source, b.target) == (0, 1) for b in batches)
    assert [q for b in batches for q in b.wires] == list(range(1, 70))


def test_exact_migration_payload_shapes_and_order(monkeypatch):
    from flagquantum.runtime.executors.mps import distribution

    n = 12
    owners = initial_mps_ownership(n, 3)
    target = ((0,), (1, 2), tuple(range(3, n)))
    # Wire 3 crosses two rank boundaries. Subsequent gates must not
    # affect any predicted shape at the third two-site checkpoint.
    moves = distribution._plan_migration_batches(
        [(1, 1), (3, 3), (4, 2), (8, 6)], {1: 2, 3: 2, 8: 2}, 3, target, n, 2, 16
    )
    assert [(m.source, m.target, m.wires) for m in moves] == [
        (0, 1, (1, 2)),
        (0, 2, (3,)),
        (1, 2, (4, 5, 6, 7)),
    ]
    dims = [1, 1, 2, 4, 2] + [1] * 8
    tensors = {
        q: torch.randn(2, 2, dims[q], dims[q + 1], dtype=torch.complex128).transpose(
            1, 2
        )
        for q in range(n)
    }
    queue = {}
    group = object()
    rank = 0

    def exchange(tensor, *, peer, sending, process_group, logical_count):
        assert process_group is group and tensor.is_contiguous()
        if sending:
            queue[rank, peer] = tensor.flatten().clone(), logical_count
        else:
            payload, count = queue.pop((peer, rank))
            assert count == logical_count
            tensor.copy_(payload)

    monkeypatch.setattr(distribution, "_known_shape_p2p", exchange)
    totals = []
    for rank in range(3):
        state = RankOwnedMPSState(
            n, 2, rank, 3, MPSConfig(), {q: tensors[q] for q in owners[rank]}, owners
        )
        totals.append(distribution._migrate_exact_batches(state, target, moves, group))
        assert state.ownership == target
        assert sorted(state.local_tensors) == list(target[rank])
        for q, t in state.local_tensors.items():
            assert torch.equal(t, tensors[q])
    assert not queue
    assert sum(a for a, _ in totals) == 14
    assert sum(b for _, b in totals) == 2 * sum(
        tensor_nbytes(tensors[q]) for q in range(1, 8)
    )


@pytest.mark.parametrize("driver", [None, "gram_eigh_fp64", "gesvd"])
def test_capped_report_preserves_double_diagnostics(driver: str | None) -> None:
    from flagquantum.runtime.executors.mps.distribution import _ForwardReport

    site = torch.ones(1, 1, 2, 1, dtype=torch.complex64)
    state = RankOwnedMPSState(2, 1, 0, 2, MPSConfig(), {0: site}, ((0,), (1,)))
    record = {
        "method": "svd",
        "source": "rank_boundary_gate",
        "bond": 0,
        "rank": 64,
        "original_rank": 128,
        "discarded_weight": 1.234567890123456e-88,
        "singular_value_gap": 0.1234567890123456,
        "gradient_method": "none",
        **({"svd_driver": driver} if driver else {}),
    }
    report = _ForwardReport.prepare(
        state, [[], []], [record], backend="gloo", capped_counts=[1, 0]
    )
    assert report is not None
    report.unpack(state, [report.pack(state), [16, 1, 1] + [0] * 6])
    assert report.measured == ([record], [])
    record["gradient_method"] = "projected_stop_subspace"
    assert report.pack(state)[1] == 0
    record["gradient_method"] = "none"
    record["singular_value_gap"] = float("inf")
    assert report.pack(state)[1] == 0
    assert (
        _ForwardReport.prepare(
            state, [[], []], [], backend="nccl", capped_counts=[700, 0]
        )
        is None
    )


@pytest.mark.parametrize(
    "batch,dtype,limit", [(3, torch.complex64, 1024), (128, torch.complex128, 256)]
)
def test_forward_zero_sites_bound_storage(
    batch: int, dtype: torch.dtype, limit: int
) -> None:
    owned = tuple(range(13, 13 + limit + 1))
    sites = mps_forward._zero_product_sites(owned, batch, dtype, torch.device("cpu"))
    assert tuple(sites) == owned
    first, last, tail = (sites[owned[i]] for i in (0, limit - 1, limit))
    assert all(site.is_contiguous() for site in sites.values())
    assert first.untyped_storage().nbytes() == limit * first.nbytes
    assert tail.untyped_storage().nbytes() == tail.nbytes
    assert first.untyped_storage().data_ptr() == last.untyped_storage().data_ptr()
    first.zero_()
    last[:, :, 1, :].fill_(2)
    assert torch.count_nonzero(first) == 0
    expected = torch.tensor([1, 0], dtype=dtype).expand(batch, 2)
    torch.testing.assert_close(tail.reshape(batch, 2), expected)
    torch.testing.assert_close(sites[owned[1]].reshape(batch, 2), expected)
