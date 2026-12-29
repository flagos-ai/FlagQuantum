import pytest
import torch

from flagquantum.runtime.executors.mps.reverse_planning import plan_mps_gradient_buckets

pytestmark = pytest.mark.unit


def test_thousand_parameters_collapse_to_owner_dtype_buckets():
    parameters = tuple(torch.empty((), dtype=torch.float32) for _ in range(1000))
    owners = tuple(index % 8 for index in range(1000))
    buckets = plan_mps_gradient_buckets(parameters, owners, max_bucket_bytes=4096)
    assert len(buckets) == 8
    assert {owner for _, owner, _ in buckets} == set(range(8))
    assert sum(len(pieces) for _, _, pieces in buckets) == 1000


def test_bucket_layout_splits_large_parameters_and_separates_dtype():
    parameters = (
        torch.empty(9, dtype=torch.float32),
        torch.empty(3, dtype=torch.float64),
    )
    buckets = plan_mps_gradient_buckets(parameters, (0, 0), max_bucket_bytes=16)
    assert all(
        sum(
            (end - start) * torch.empty((), dtype=dtype).element_size()
            for _, start, end in pieces
        )
        <= 16
        for dtype, _, pieces in buckets
    )
    assert {dtype for dtype, _, _ in buckets} == {torch.float32, torch.float64}
    with pytest.raises(ValueError, match="match"):
        plan_mps_gradient_buckets(parameters, (0,), max_bucket_bytes=16)
    with pytest.raises(ValueError, match="positive"):
        plan_mps_gradient_buckets(parameters, (0, 0), max_bucket_bytes=0)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ],
)
@pytest.mark.parametrize("missing", [0, 2, 4])
def test_scalar_bucket_round_trip_and_accumulation(dtype, missing):
    from flagquantum.runtime.executors.mps.reverse_replay import (
        _pack_scalar_gradients,
        _write_scalar_gradients,
    )

    device = torch.device("cpu")
    parameters = [torch.zeros((), dtype=dtype, requires_grad=True) for _ in range(4)]
    pieces = [(index, 0, 1) for index in (3, 1, 0, 2)]
    gradients = [
        (
            None
            if i < missing
            else torch.tensor(
                complex(i + 0.25, -i) if dtype.is_complex else i + 0.25, dtype=dtype
            )
        )
        for i in range(4)
    ]
    expected = [
        torch.zeros_like(p) if g is None else g.clone()
        for p, g in zip(parameters, gradients, strict=True)
    ]
    flat = _pack_scalar_gradients(gradients, pieces, dtype, device)
    assert flat.is_contiguous() and flat.shape == (4,)
    assert torch.equal(flat, torch.stack([expected[i] for i, _, _ in pieces]))
    _write_scalar_gradients(parameters, pieces, flat)
    grads = [p.grad for p in parameters]
    assert len({v.data_ptr() for v in (*grads, flat)}) == 5
    flat.fill_(1)
    for g, e in zip(grads, expected, strict=True):
        assert g.shape == () and g.dtype == dtype and torch.equal(g, e)
        g.detach_()
    parameters[1].grad = None
    _write_scalar_gradients(parameters, pieces, flat)
    for i, p in enumerate(parameters):
        if i == 1:
            assert p.grad.item() == 1
        else:
            assert p.grad is grads[i]
            assert torch.equal(p.grad, expected[i] + 1)
    assert all(
        g is None or torch.equal(g, e) for g, e in zip(gradients, expected, strict=True)
    )


def test_scalar_bucket_allocates_one_zero_for_sparse_values(monkeypatch):
    from flagquantum.runtime.executors.mps.reverse_replay import _pack_scalar_gradients

    calls = []
    original = torch.zeros

    def track(size, **kwargs):
        calls.append(size)
        return original(size, **kwargs)

    monkeypatch.setattr(torch, "zeros", track)
    pieces = [(i, 0, 1) for i in range(1024)]
    grads = [None] * len(pieces)
    for index in (None, 711):
        if index is not None:
            grads[index] = torch.tensor(2.0)
        result = _pack_scalar_gradients(
            grads, pieces, torch.float32, torch.device("cpu")
        )
        assert result.sum().item() == (0 if index is None else 2)
    assert calls == [1024, ()]


def test_owner_scatter_preserves_precision_and_bucket_bound() -> None:
    from flagquantum.runtime.executors.mps.records import MPSParameterGradientOwnership
    from flagquantum.runtime.executors.mps.reverse_planning import (
        _gradient_scatter_width,
    )

    def width(
        owners: tuple[int, ...],
        *,
        limit: int = 1024,
        backend: str = "gloo",
        dtype: torch.dtype = torch.float64,
        shared: bool = False,
        vector: bool = False,
    ) -> int:
        parameters = tuple(
            torch.empty(1 if vector else (), dtype=dtype) for _ in owners
        )
        buckets = plan_mps_gradient_buckets(parameters, owners, max_bucket_bytes=limit)
        ownership = tuple(
            MPSParameterGradientOwnership(
                i, (0, 1) if shared else (0,), 1, "reduce_sum_to_optimizer_owner"
            )
            for i in range(len(owners))
        )
        return _gradient_scatter_width(
            parameters,
            buckets,
            ownership,
            world_size=3,
            max_bucket_bytes=limit,
            backend=backend,
        )

    owners = (2, 1, 0, 1)
    assert width(owners, limit=48) == 2
    assert width(owners, limit=47) == 0
    assert width(owners, limit=24, backend="nccl", dtype=torch.float32) == 2
    assert width(owners, backend="unknown") == 0
    assert width(owners, dtype=torch.float16) == 0
    assert width(owners, shared=True) == 0
    assert width(owners, vector=True) == 0
    assert width((0, 0, 1)) == 0
    assert width((0, 0, 0, 0, 0, 1, 2)) == 0


@pytest.mark.parametrize("modern", [True, False])
def test_owner_scatter_padding_and_accumulation(
    monkeypatch: pytest.MonkeyPatch, modern: bool
) -> None:
    from flagquantum.runtime.executors.mps import reverse_replay as replay

    def scatter(
        out: torch.Tensor, packed: torch.Tensor, *, op: object, group: object
    ) -> None:
        assert op == torch.distributed.ReduceOp.SUM and group is None
        assert packed.tolist() == [3.0, 0.0, 0.0, 4.0, 1.0, 0.0]
        out.copy_(torch.tensor([5.0, 4.0]))

    monkeypatch.setattr(replay.dist, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(replay.dist, "reduce_scatter_tensor", scatter)
    if modern:
        monkeypatch.setattr(
            replay.dist, "reduce_scatter_single", scatter, raising=False
        )
    else:
        monkeypatch.delattr(replay.dist, "reduce_scatter_single", raising=False)
    parameters = tuple(torch.tensor(0.0, requires_grad=True) for _ in range(4))
    buckets = plan_mps_gradient_buckets(parameters, (2, 1, 0, 1), max_bucket_bytes=24)
    for param in parameters:
        param.grad = torch.tensor(10.0)
    saved = parameters[1].grad
    replay._scatter_scalar_gradients(
        parameters,
        [torch.tensor(1.0), None, torch.tensor(3.0), torch.tensor(4.0)],
        buckets,
        scatter_width=2,
        rank=1,
        device=torch.device("cpu"),
        process_group=None,
    )
    assert parameters[0].grad is None and parameters[2].grad is None
    assert parameters[1].grad is saved and saved.item() == 15.0
    assert parameters[3].grad.item() == 14.0


def test_local_buckets_require_every_piece_and_respect_fused_scatter() -> None:
    from flagquantum.runtime.executors.mps.reverse_planning import (
        _local_gradient_buckets,
    )

    params = tuple(torch.empty(()) for _ in range(4))
    buckets = plan_mps_gradient_buckets(params, (1, 0, 1, 0), max_bucket_bytes=64)
    assert _local_gradient_buckets(buckets, frozenset(), 0) == set()
    partial = frozenset({0, 1, 2})
    assert _local_gradient_buckets(buckets, partial, 0) == {0}
    assert _local_gradient_buckets(buckets, partial, 2) == set()
    assert _local_gradient_buckets(buckets, frozenset(range(4)), 2) == {0, 1}

    split = plan_mps_gradient_buckets(
        (torch.empty(5), torch.empty(2)), (0, 0), max_bucket_bytes=12
    )
    assert _local_gradient_buckets(split, frozenset({0}), 0) == {0, 1}


def test_local_reduction_requires_exclusive_production_or_proven_zero() -> None:
    from flagquantum.runtime.executors.mps.records import MPSParameterGradientOwnership
    from flagquantum.runtime.executors.mps.reverse_planning import (
        _local_gradient_buckets,
    )

    params = (torch.empty(5), torch.empty(2), torch.empty(2))
    owners = (0, 0, 1)
    layout = plan_mps_gradient_buckets(params, owners, max_bucket_bytes=12)
    ownership = tuple(
        MPSParameterGradientOwnership(i, ranks, 2, "reduce_sum_to_optimizer_owner")
        for i, ranks in enumerate(((0,), (0, 1), (0,)))
    )
    # Two pieces from parameter zero, a shared parameter and a remote parameter.
    assert _local_gradient_buckets(layout, frozenset(), 0, ownership) == {0, 1}
    assert _local_gradient_buckets(layout, frozenset({1}), 0, ownership) == {0, 1, 2}
    replicated = plan_mps_gradient_buckets(params, None, max_bucket_bytes=12)
    assert not _local_gradient_buckets(replicated, frozenset(), 0, ownership)
    mixed = plan_mps_gradient_buckets(params, owners, max_bucket_bytes=64)
    assert not _local_gradient_buckets(mixed, frozenset(), 0, ownership)
    assert _local_gradient_buckets(mixed, frozenset({1}), 0, ownership) == {0}
    assert not _local_gradient_buckets(mixed, frozenset({1}), 2, ownership)
    assert _local_gradient_buckets(mixed, frozenset({1, 2}), 2, ownership) == {0, 1}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_small_gloo_scatter_routes_padded_rows_and_accumulates(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps import reverse_replay as replay

    monkeypatch.setattr(replay.dist, "get_backend", lambda group: "gloo")

    def exchange(out: torch.Tensor, packed: torch.Tensor, *, group: object) -> None:
        assert group is None
        assert packed.tolist() == [3.0, 0.0, 0.0, 4.0, 1.0, 0.0]
        # Incoming rows in producer order. The second scalar is local.
        out.copy_(packed.new_tensor([0.0, 0.0, 0.0, 4.0, -5.0, 0.0]))

    monkeypatch.setattr(replay.dist, "all_to_all_single", exchange)
    parameters = tuple(
        torch.zeros((), dtype=dtype, requires_grad=True) for _ in range(4)
    )
    buckets = plan_mps_gradient_buckets(parameters, (2, 1, 0, 1), max_bucket_bytes=48)
    for param in parameters:
        param.grad = torch.full_like(param, 10.0)
    previous = parameters[1].grad
    replay._scatter_scalar_gradients(
        parameters,
        [torch.tensor(v, dtype=dtype) if v else None for v in (1, 0, 3, 4)],
        buckets,
        scatter_width=2,
        rank=1,
        device=torch.device("cpu"),
        process_group=None,
    )
    assert parameters[0].grad is None and parameters[2].grad is None
    assert parameters[1].grad is previous and previous.item() == 5.0
    assert parameters[3].grad.item() == 14.0


@pytest.mark.parametrize(
    "world,width,direct", [(8, 8192, True), (8, 8193, False), (9, 1, False)]
)
def test_gloo_scatter_bounds_extra_receive_buffer(
    world: int, width: int, direct: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps import reverse_replay as replay

    monkeypatch.setattr(replay.dist, "get_backend", lambda group: "gloo")
    calls = []

    def exchange(out: torch.Tensor, packed: torch.Tensor, *, group: object) -> None:
        assert out.nbytes == packed.nbytes == 512 * 1024
        out.zero_()
        calls.append(True)

    def scatter(
        out: torch.Tensor, packed: torch.Tensor, *, op: object, group: object
    ) -> None:
        out.zero_()
        calls.append(False)

    monkeypatch.setattr(replay.dist, "all_to_all_single", exchange)
    monkeypatch.setattr(replay.dist, "reduce_scatter_single", scatter, raising=False)
    parameters = tuple(torch.zeros((), dtype=torch.float64) for _ in range(world))
    buckets = plan_mps_gradient_buckets(
        parameters, tuple(range(world)), max_bucket_bytes=512 * 1024
    )
    replay._scatter_scalar_gradients(
        parameters,
        [None] * world,
        buckets,
        scatter_width=width,
        rank=0,
        device=torch.device("cpu"),
        process_group=None,
    )
    assert calls == [direct]
