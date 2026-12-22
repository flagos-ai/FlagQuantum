"""Independent complex128 SVD checks for the guarded forward projection."""

from __future__ import annotations

from functools import partial

import pytest
import torch

from flagquantum.simulation.mps import factorization, wide_projection
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def _random() -> torch.Tensor:
    return torch.randn(
        2,
        1,
        128,
        128,
        generator=torch.Generator().manual_seed(36),
        dtype=torch.complex64,
    )


def _check(matrix: torch.Tensor, *, refine: bool = False) -> None:
    result = wide_projection._project(matrix, refine=refine)
    assert result is not None
    left, right, diagnostics = result
    assert left.dtype == right.dtype == matrix.dtype
    u, s, vh = torch.linalg.svd(matrix.cpu().to(torch.complex128), full_matrices=False)
    left_ref = left.cpu().to(u.dtype)
    right_ref = right.cpu().to(u.dtype)
    expected = (u[..., :64] * s[..., :64].unsqueeze(-2)) @ vh[..., :64, :]
    torch.testing.assert_close(left_ref @ right_ref, expected, rtol=2e-6, atol=1e-6)
    diagonal = torch.diag_embed(s[..., :64]).to(u.dtype)
    torch.testing.assert_close(left_ref.mH @ left_ref, diagonal, atol=1e-6, rtol=2e-6)
    torch.testing.assert_close(right_ref @ right_ref.mH, diagonal, atol=1e-6, rtol=2e-6)
    for (gap, weight), values in zip(diagnostics, s.reshape(-1, 128), strict=True):
        assert gap == pytest.approx(float(values[63] - values[64]), abs=1e-10)
        assert weight == pytest.approx(
            float(values[64:].square().sum()), rel=1e-10, abs=1e-18
        )


def test_noncontiguous_and_rank_limited():
    _check(_random().mT)
    _check(
        torch.diag(torch.cat((torch.ones(64), torch.zeros(64)))).to(torch.complex64)[
            None
        ]
    )


@pytest.mark.parametrize("kind", ["null", "deficient", "tied", "near", "inf", "nan"])
def test_one_bad_sample_rejects_entire_group(kind: str):
    matrix = _random()
    bad = matrix[1, 0]
    if kind in ("inf", "nan"):
        bad[0, 1] = float(kind)
    else:
        bad.zero_()
        if kind == "deficient":
            bad.diagonal()[:63] = 1
        elif kind in ("tied", "near"):
            bad.diagonal()[:65] = 1
            if kind == "near":
                bad[64, 64] = 1 - 1e-6
    assert wide_projection._project(matrix) is None


def test_eigensolver_failure_and_wrong_vectors(monkeypatch: pytest.MonkeyPatch):
    def fail(x):
        raise torch.linalg.LinAlgError("did not converge")

    monkeypatch.setattr(torch.linalg, "eigh", fail)
    x = _random()
    assert wide_projection._project(x) is None
    monkeypatch.setattr(
        torch.linalg, "eigh", lambda g: (g.diagonal(dim1=-2, dim2=-1).real, g)
    )
    assert wide_projection._project(x) is None


def test_cpu_dispatch_stays_on_regular_solver(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    with torch.no_grad():
        assert (
            wide_projection.try_wide_projection(
                _random(), MPSConfig(max_bond=64), "gesvd"
            )
            is None
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_cuda_projection_guards_and_fallback(monkeypatch: pytest.MonkeyPatch):
    x = _random().cuda()
    cfg = MPSConfig(max_bond=64)
    solve = partial(wide_projection.try_wide_projection, sharded=True)
    monkeypatch.delenv("FQ_MPS_AUTO", raising=False)
    assert wide_projection.try_wide_projection(x, cfg, "gesvd") is None
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    local = wide_projection.try_wide_projection(x, cfg, "gesvd")
    assert (local is not None) == torch.cuda.get_device_name(x.device).startswith(
        "NVIDIA A800"
    )
    monkeypatch.setenv("FQ_MPS_WIDE_PROJECTION", "0")
    assert wide_projection.try_wide_projection(x, cfg, "gesvd") is None
    monkeypatch.setenv("FQ_MPS_WIDE_PROJECTION", "1")
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "0")
    assert solve(x, cfg, "gesvd") is None
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    assert solve(x, cfg, "gesvd") is not None
    _check(x)
    assert solve(x[0], cfg, "gesvd") is not None
    assert solve(x, cfg, "gesvdj") is None
    assert solve(x, MPSConfig(max_bond=63), "gesvd") is None
    assert solve(x, MPSConfig(max_bond=64, cutoff=1e-5), "gesvd") is None
    assert solve(x[:, :, :63], cfg, "gesvd") is None
    assert solve(x[:, :, :64], cfg, "gesvd") is not None
    rectangle = wide_projection.try_wide_projection(x[:, :, :64], cfg, "gesvd")
    assert (rectangle is not None) == (local is not None)
    assert solve(x.to(torch.complex128), cfg, "gesvd") is None
    assert solve(x.detach().requires_grad_(), cfg, "gesvd") is None
    with torch.enable_grad():
        assert solve(x, cfg, "gesvd") is None
    with torch.inference_mode():
        assert solve(x, cfg, "gesvd") is None
    tied = torch.eye(128, dtype=x.dtype, device=x.device)[None]
    assert solve(tied, cfg, "gesvd") is None
    for sharded in [False, True]:
        pair = factorization._split_pair_matrix(
            tied, left_dim=64, right_dim=64, config=cfg, balanced=True, sharded=sharded
        )
        if not sharded:
            baseline = pair
        else:
            for i in range(2):
                torch.testing.assert_close(pair[i], baseline[i], atol=0, rtol=0)
            assert pair[2] == baseline[2]


@pytest.mark.parametrize("shape", sorted(wide_projection._SHAPES - {(128, 128)}))
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@torch.no_grad()
def test_rectangular_projection_preserves_balance(
    shape: tuple[int, int], device: str
) -> None:
    m, n = shape
    x = _random()[:, :, :m, :n].to(device)
    original = x.clone()
    result = wide_projection._project(x)
    assert result is not None
    left, right, diagnostics = result
    assert torch.equal(original, x)
    assert left.is_contiguous() and right.is_contiguous()
    assert not left.is_conj() and not right.is_conj()
    lhs = left.cpu().to(torch.complex128)
    rhs = right.cpu().to(torch.complex128)
    ref = original.cpu().to(torch.complex128)
    torch.testing.assert_close(lhs @ rhs, ref, atol=1e-6, rtol=2e-6)
    singular = torch.linalg.svdvals(ref)
    diagonal = torch.diag_embed(singular).to(ref.dtype)
    torch.testing.assert_close(lhs.mH @ lhs, diagonal, atol=1e-6, rtol=2e-6)
    torch.testing.assert_close(rhs @ rhs.mH, diagonal, atol=1e-6, rtol=2e-6)
    for (gap, weight), values in zip(diagnostics, singular[:, 0], strict=True):
        assert weight == 0.0
        assert gap == pytest.approx(float(values[-1]), abs=1e-10)
    x[1].zero_()
    assert wide_projection._project(x) is None


def test_last_chunk_can_reject_entire_bucket(monkeypatch: pytest.MonkeyPatch):
    size = wide_projection._CHUNK_SIZE
    x = _random()[:1].repeat(size + 1, 1, 1, 1)
    seen = []
    project = torch.linalg.eigh

    def record(part: torch.Tensor):
        seen.append(len(part))
        return project(part)

    monkeypatch.setattr(torch.linalg, "eigh", record)
    result = wide_projection._project(x)
    assert seen == [size, 1] and result is not None
    assert len(result[2]) == size + 1
    x[-1].zero_()
    assert wide_projection._project(x) is None


@pytest.mark.parametrize("cap", [32, 64])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@torch.no_grad()
def test_medium_square_projection(
    cap: int, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = _random()[:, :, :64, :64].to(device)
    cfg = MPSConfig(max_bond=cap)
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    solve = wide_projection.try_wide_projection
    assert solve(x, cfg, "gesvd") is None
    assert solve(x, MPSConfig(max_bond=31), "gesvd", sharded=True) is None
    if device == "cuda":
        result = solve(x, cfg, "gesvd", sharded=True)
        assert solve(x[0], cfg, "gesvd", sharded=True) is not None
    else:
        assert solve(x, cfg, "gesvd", sharded=True) is None
        result = wide_projection._project(x, cap)
    assert result is not None
    a, b, details = result
    u, s, vh = torch.linalg.svd(x.cpu().cdouble(), full_matrices=False)
    expected = (u[..., :cap] * s[..., :cap].unsqueeze(-2)) @ vh[..., :cap, :]
    left, right = a.cpu().cdouble(), b.cpu().cdouble()
    diagonal = torch.diag_embed(s[..., :cap]).cdouble()
    for actual, ref in [
        (left @ right, expected),
        (left.mH @ left, diagonal),
        (right @ right.mH, diagonal),
    ]:
        torch.testing.assert_close(actual, ref, rtol=2e-6, atol=2e-6)
    for (gap, tail), values in zip(details, s[:, 0], strict=True):
        assert tail == pytest.approx(float(values[cap:].square().sum()), rel=1e-10)
        assert gap == pytest.approx(
            float(values[cap - 1] - (values[cap] if cap < 64 else 0.0)), abs=1e-10
        )
    x[1].zero_()
    x[1, 0].diagonal()[: (33 if cap == 32 else 63)] = 1
    assert wide_projection._project(x, cap) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "rows,cols,cap", [(128, 128, 64), (64, 64, 32), (128, 32, 64), (32, 128, 64)]
)
@pytest.mark.parametrize("gram_graphs", [True, False])
@torch.no_grad()
def test_projection_replay_storage_and_checks(
    monkeypatch, rows, cols, cap, gram_graphs
):
    monkeypatch.setenv("FQ_MPS_GRAM_GRAPHS", str(int(gram_graphs)))
    cache = wide_projection._ProjectionCache()
    monkeypatch.setattr(wide_projection, "_cache", cache)
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_PROJECTION_GRAPHS", "1")
    monkeypatch.setenv("FQ_MPS_WIDE_PROJECTION", "1")
    solve = partial(
        wide_projection.try_wide_projection,
        config=MPSConfig(max_bond=cap),
        driver="gesvd",
        sharded=True,
    )
    x = _random().cuda()[..., :rows, :cols]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert solve(x.clone()) is not None
    assert not cache.entries and not cache.grams
    first = solve(x)
    assert len(cache.grams) == int(gram_graphs)
    assert first is not None and len(cache.entries) == 1
    before = [v.clone() for v in first[:2]]
    for other in (x.flip(-1), x * 0.5):
        expected = wide_projection._project(other, cap)
        actual = solve(other)
        assert actual is not None and expected is not None
        for a, b in zip(actual[:2], expected[:2], strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        for pair, ref in zip(actual[2], expected[2], strict=True):
            assert pair == pytest.approx(ref, rel=1e-10, abs=1e-10)
    for bad in (0.0, float("nan")):
        assert solve(torch.full_like(x, bad)) is None
    assert len(cache.entries) == 1
    for a, b in zip(first[:2], before, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize(
    "sites,cap,allowed",
    [
        (256, 64, True),
        (257, 64, False),
        (512, 64, False),
        (1024, 64, False),
        (1024, 16, True),
        (64, None, True),
    ],
)
def test_shard_projection_limit(sites: int, cap: int | None, allowed: bool) -> None:
    assert wide_projection.allow_shard_projection(sites, cap) is allowed


def test_projection_veto_survives_a_structural_split() -> None:
    from flagquantum.simulation.mps.controlled import controlled_split_config

    config = MPSConfig(max_bond=64, allow_wide_projection=False)
    reduced = controlled_split_config(config, 16, 32, 32)
    assert reduced.max_bond == 32
    assert not reduced.allow_wide_projection
    assert MPSConfig(max_bond=64).allow_wide_projection


@pytest.mark.parametrize(
    "sites,allowed",
    [(256, False), (257, True), (512, True), (1024, True), (1025, False)],
)
def test_partial_shard_policy(
    monkeypatch: pytest.MonkeyPatch, sites: int, allowed: bool
) -> None:
    for key in (
        "FQ_MPS_SHARD_PARTIAL_PROJECTION",
        "FQ_MPS_SHARD_STREAMS",
        "FQ_MPS_WIDE_PROJECTION",
    ):
        monkeypatch.delenv(key, raising=False)
    limit = wide_projection.limit_shard_projection
    assert not limit(sites, 64)
    monkeypatch.setenv("FQ_MPS_SHARD_PARTIAL_PROJECTION", "1")
    assert not limit(sites, 64)
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    assert limit(sites, 64) is allowed
    assert not limit(sites, 32)
    monkeypatch.setenv("FQ_MPS_WIDE_PROJECTION", "0")
    assert not limit(sites, 64)


@pytest.mark.parametrize(
    "shape,enabled,batched",
    [
        ((1, 64, 64), True, True),
        ((1, 128, 128), True, True),
        ((1, 32, 32), True, False),
        ((1, 64, 64), False, False),
        ((2, 1, 64, 64), True, False),
    ],
)
def test_singleton_eigh_broadcast_keeps_input_and_output_shape(
    monkeypatch, shape, enabled, batched
):
    gram = torch.eye(shape[-1], dtype=torch.complex128).expand(shape).clone()
    seen = []

    def solve(x):
        seen.append((x.shape, x.data_ptr()))
        return x.diagonal(dim1=-2, dim2=-1).real.clone(), x.clone()

    monkeypatch.setattr(torch.linalg, "eigh", solve)
    values, vectors = wide_projection._bounded_eigh(gram, batch_single=enabled)
    assert seen == [((2, *shape[1:]) if batched else shape, gram.data_ptr())]
    assert values.shape == shape[:-1] and vectors.shape == shape
    torch.testing.assert_close(vectors, gram)


@pytest.mark.parametrize(
    "rows,cols,cap", [(128, 128, 64), (64, 64, 32), (64, 128, 64), (128, 64, 64)]
)
@torch.no_grad()
def test_singleton_eigh_preserves_checked_truncation(rows, cols, cap):
    matrix = _random()[0, :, :rows, :cols]
    result = wide_projection._project(matrix, cap, batch_single=True)
    assert result is not None
    left, right, stats = result
    u, s, vh = torch.linalg.svd(matrix.cdouble(), full_matrices=False)
    expected = (u[..., :cap] * s[..., :cap].unsqueeze(-2)) @ vh[..., :cap, :]
    torch.testing.assert_close(
        left.cdouble() @ right.cdouble(), expected, rtol=2e-6, atol=1e-6
    )
    assert len(stats) == 1
    assert stats[0][1] == pytest.approx(s[..., cap:].square().sum().item(), abs=1e-10)
    for bad in (0.0, float("nan")):
        assert (
            wide_projection._project(
                torch.full_like(matrix, bad), cap, batch_single=True
            )
            is None
        )


def test_singleton_eigh_rejects_unresolved_gap_and_solver_error(monkeypatch):
    matrix = torch.eye(64, dtype=torch.complex64)[None]
    assert wide_projection._project(matrix, 32, batch_single=True) is None

    def fail(x):
        raise torch.linalg.LinAlgError("failed")

    monkeypatch.setattr(torch.linalg, "eigh", fail)
    assert wide_projection._project(matrix, 32, batch_single=True) is None


@pytest.mark.parametrize("minimum", [0.0, 1.0e-7, 1.0e-5])
def test_untruncated_balance_certificate_preserves_small_directions(minimum):
    matrix = torch.eye(64, dtype=torch.complex64)[None]
    matrix[0, -1, -1] = minimum
    assert wide_projection._project(matrix) is None
    result = wide_projection._project(matrix, check_balance=True)
    assert result is not None
    left, right, stats = result
    assert left.shape == right.shape == matrix.shape
    assert stats[0][1] == 0.0
    torch.testing.assert_close(left @ right, matrix, atol=0.0, rtol=1.0e-6)
    torch.testing.assert_close(left.mH @ left, right @ right.mH, atol=0.0, rtol=1.0e-6)


def test_full_balance_never_bypasses_truncation_gap_or_invalid_inputs():
    eye = torch.eye(64, dtype=torch.complex64)[None]
    assert wide_projection._project(eye, 32, check_balance=True) is None
    for bad in (0.0, float("inf"), float("nan")):
        matrix = torch.stack((eye, torch.full_like(eye, bad)))
        assert wide_projection._project(matrix, check_balance=True) is None
    rect = torch.cat((eye, eye), -1)
    rect[:, -1, :] = 0.0
    assert wide_projection._project(rect, check_balance=True) is None


def test_full_balance_rejects_inaccurate_small_singular_subspace(monkeypatch):
    matrix = torch.eye(64, dtype=torch.complex64)[None]
    matrix[0, 0, 0] = 1.0e-7
    matrix[0, 1, 1] = 3.0e-7
    original = torch.linalg.eigh

    def rotate(gram):
        values, vectors = original(gram)
        # Reconstruction and Gram residual alone tolerate the rotation.
        # The resulting two rows are not balanced at the requested scale.
        rotation = gram.new_tensor([[0.8, -0.6], [0.6, 0.8]])
        vectors[..., :2] = vectors[..., :2] @ rotation
        return values, vectors

    monkeypatch.setattr(torch.linalg, "eigh", rotate)
    assert wide_projection._project(matrix, check_balance=True) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_balance_graph_does_not_change_default_replay(monkeypatch):
    cache = wide_projection._ProjectionCache()
    monkeypatch.setattr(wide_projection, "_cache", cache)
    for flag in ("SHARD_STREAMS", "PROJECTION_GRAPHS", "WIDE_PROJECTION"):
        monkeypatch.setenv("FQ_MPS_" + flag, "1")
    matrix = torch.eye(64, dtype=torch.complex64, device="cuda")[None]
    matrix[:, -1, -1] = 0
    for enable in (False, True, False, True):
        monkeypatch.setenv("FQ_MPS_FULL_BALANCE", str(int(enable)))
        out = wide_projection.try_wide_projection(
            matrix, MPSConfig(max_bond=64), "gesvd", sharded=True
        )
        assert (out is not None) == enable
    assert len(cache.entries) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_gram_graphs_bound_and_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = wide_projection._ProjectionCache()
    monkeypatch.setattr(wide_projection, "_cache", cache)
    for flag in ("SHARD_STREAMS", "GRAM_GRAPHS", "WIDE_PROJECTION"):
        monkeypatch.setenv("FQ_MPS_" + flag, "1")
    monkeypatch.setenv("FQ_MPS_PROJECTION_GRAPHS", "0")
    solve = partial(
        wide_projection.try_wide_projection,
        config=MPSConfig(max_bond=64),
        driver="gesvd",
        sharded=True,
    )
    x = torch.randn(6, 1, 64, 64, dtype=torch.complex64, device="cuda")
    assert solve(x) is not None and not cache.grams
    for size in (5, 4, 3, 2, 1):
        for value in (x[:size], x[:size].mH):
            ref = wide_projection._project(value)
            actual = solve(value)
            assert ref is not None and actual is not None
            assert actual[2] == ref[2]
            for a, b in zip(actual[:2], ref[:2], strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert len(cache.grams) == 8 and not cache.entries
    x[4].fill_(float("inf"))
    assert solve(x[:5]) is None
    x[4].copy_(x[0])
    assert solve(x[:5]) is not None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_refinement_and_double_retry(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(wide_projection, "_cache", wide_projection._ProjectionCache())
    solve = wide_projection._bounded_eigh
    calls = []
    corrupt = False

    def record(g, **kwargs):
        calls.append(g.dtype)
        values, v = solve(g, **kwargs)
        if corrupt and g.dtype == torch.complex64:
            # An exact eigenbasis with the largest direction hidden in
            # the discarded block still has a tiny eigenpair residual.
            v[..., [0, 127]] = v[..., [127, 0]]
        return values, v

    monkeypatch.setattr(wide_projection, "_bounded_eigh", record)
    matrix = torch.diag(torch.arange(1, 129, device=device).cfloat())[None]
    for corrupt in (False, True, False):
        calls.clear()
        result = wide_projection._project(matrix, refine=True, replay=device == "cuda")
        assert calls == (
            [torch.complex64, torch.complex128] if corrupt else [torch.complex64]
        )
        assert result is not None
        left, right, _ = result
        torch.testing.assert_close(
            left @ right, matrix * (torch.arange(128, device=device) >= 64)
        )
    if device == "cuda":
        assert len(wide_projection._cache.entries) == 2


def test_refinement_reference_and_invalid_inputs():
    _check(_random(), refine=True)
    for value in (0.0, 1.0, float("nan")):
        matrix = torch.eye(128, dtype=torch.complex64)[None] * value
        assert wide_projection._project(matrix, refine=True) is None


@pytest.mark.parametrize("short", [False, True])
def test_refinement_certificate_with_short_schedule(short: bool) -> None:
    wp = wide_projection
    matrix = torch.diag(torch.arange(1, 129).cfloat())[None]
    a, e, g = wp._prepare(matrix)
    w, v = wp._bounded_eigh((g / e[:, None, None]).cfloat())

    def solve(v: torch.Tensor):
        return wp._finish(
            wp._Inputs(a, e, g, w, v), 64, False, torch.complex64, short=short
        )

    good = solve(v)
    assert good.diagnostics[0, 0] == 1
    torch.testing.assert_close(
        good.left @ good.right, matrix * (torch.arange(128) >= 64)
    )
    v[..., [0, 127]] = v[..., [127, 0]]
    assert solve(v).diagnostics[0, 0] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("count", [1, 3, 5])
@torch.no_grad()
def test_linked_refresh_and_group_retry(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    wp = wide_projection
    monkeypatch.setattr(wp, "_cache", wp._ProjectionCache())
    monkeypatch.setenv("FQ_TRITON_MPS_SHARDED", "1")
    monkeypatch.setenv("FQ_MPS_LINKED_PROJECTION", "1")
    solve = wp._bounded_eigh
    calls = []
    corrupt = False

    def observe(g, **kw):
        calls.append(g.dtype)
        w, v = solve(g, **kw)
        if corrupt and g.dtype == torch.complex64:
            v[-1, ..., [0, 127]] = v[-1, ..., [127, 0]]
        return w, v

    monkeypatch.setattr(wp, "_bounded_eigh", observe)
    project = partial(
        wp._project, refine=True, replay=True, gram_graphs=True, batch_single=count == 1
    )
    seed = torch.arange(1, 129, device="cuda")
    base = torch.diag(seed.cfloat()).expand(count, -1, -1)
    if count > 1:
        base = base.unsqueeze(1)
    saved = []
    for scale, corrupt in [(1, False), (2, True), (3, False)]:
        calls.clear()
        matrix = (base * scale).mH
        result = project(matrix)
        assert result is not None
        x, y, diagnostics = result
        assert len(diagnostics) == count
        assert calls == (
            [torch.complex64, torch.complex128] if corrupt else [torch.complex64]
        )
        saved.append((x, y, matrix * (seed > 64)))
    assert len(wp._cache.linked) == 1
    assert project(torch.full_like(base, float("nan"))) is None
    assert project(base) is not None
    for x, y, expected in saved:
        torch.testing.assert_close(x @ y, expected)
    monkeypatch.setenv("FQ_MPS_LINKED_PROJECTION", "0")
    assert project(base) is not None
    assert len(wp._cache.entries) == 2


@pytest.mark.parametrize("sites", [256, 257, 512, 513, 1024, 1025])
def test_half_shard_policy(monkeypatch: pytest.MonkeyPatch, sites: int) -> None:
    half = wide_projection.half_shard_projection
    keys = (
        "FQ_MPS_WIDE_PROJECTION",
        "FQ_MPS_SHARD_STREAMS",
        "FQ_MPS_SHARD_PARTIAL_PROJECTION",
        "FQ_MPS_HALF_PROJECTION",
    )
    for key in keys:
        monkeypatch.setenv(key, "1")
    assert half(sites, 64) is (256 < sites <= 512)
    assert not half(sites, 32)
    for key in keys:
        monkeypatch.setenv(key, "0")
        assert not half(sites, 64)
        monkeypatch.setenv(key, "1")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_local_capped_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wide_projection, "_auto_enabled", lambda device: True)
    monkeypatch.delenv("FQ_MPS_LOCAL_PROJECTION_32", raising=False)
    x = _random()[:, :, :64, :64].cuda()
    cfg = MPSConfig(max_bond=32)
    solve = wide_projection.try_wide_projection
    assert solve(x, cfg, "gesvd") is None
    monkeypatch.setenv("FQ_MPS_LOCAL_PROJECTION_32", "1")
    assert solve(x[:1], cfg, "gesvd") is None
    assert solve(x[0], cfg, "gesvd") is None
    assert solve(x, MPSConfig(max_bond=64), "gesvd") is None
    assert solve(x, cfg, "gesvdj") is None
    assert solve(x, MPSConfig(max_bond=32, cutoff=1e-5), "gesvd") is None
    assert solve(x.cdouble(), cfg, "gesvd") is None
    with torch.enable_grad():
        assert solve(x, cfg, "gesvd") is None
    with torch.inference_mode():
        assert solve(x, cfg, "gesvd") is None
    result = solve(x, cfg, "gesvd")
    assert result is not None
    left, right, _ = result
    u, s, vh = torch.linalg.svd(x.cpu().cdouble(), full_matrices=False)
    expected = (u[..., :32] * s[..., :32].unsqueeze(-2)) @ vh[..., :32, :]
    torch.testing.assert_close(
        left.cpu().cdouble() @ right.cpu().cdouble(), expected, rtol=2e-6, atol=2e-6
    )
    x[1].zero_()
    x[1, 0].diagonal()[:33] = 1
    assert solve(x, cfg, "gesvd") is None


@pytest.mark.parametrize("cap", [32, 64])
@torch.no_grad()
def test_local_projection_uses_circuit_cap(monkeypatch, cap):
    calls = []

    def project(matrix, config, *args, **kwargs):
        calls.append("projection")
        return None

    def jacobi(matrix, config, *args, **kwargs):
        assert matrix.shape == (2, 1, 64, 64)
        assert config.max_bond == 32
        calls.append("jacobi")
        return None

    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.delenv("FQ_MPS_FIXED_RANK_QR", raising=False)
    monkeypatch.setattr(factorization, "try_wide_projection", project)
    monkeypatch.setattr(factorization, "_try_bucket_jacobi", jacobi)
    bonds = (1, 32, 16, 32, 16, 32, 1)
    rng = torch.Generator().manual_seed(16)
    sites = [
        torch.randn(1, left, 2, right, dtype=torch.complex64, generator=rng)
        for left, right in zip(bonds[:-1], bonds[1:], strict=True)
    ]
    state = MPSState(sites, config=MPSConfig(max_bond=cap))
    state._structural_rank = True
    state.apply_two_bucket([torch.eye(4, dtype=torch.complex64)] * 2, [1, 3])
    assert calls == (["jacobi"] if cap == 64 else ["projection", "jacobi"])
    assert state.config.max_bond == cap
