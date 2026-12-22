"""Numerical and routing checks for short-bond forward splits."""

import pytest
import torch

from flagquantum.simulation.mps import factorization, svd_dispatch
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@torch.no_grad()
def test_jacobi_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    x = torch.randn(1, 4, 4, dtype=torch.complex64)
    config = MPSConfig(max_bond=2)
    assert svd_dispatch._try_jacobi(x, config) is None
    if torch.cuda.is_available():
        x = x.cuda()
        for invalid in (
            x.expand(2, -1, -1),
            x.cdouble(),
            x.repeat(1, 5, 1),
            x.detach().requires_grad_(),
        ):
            assert svd_dispatch._try_jacobi(invalid, config) is None
        for unsuitable in (
            MPSConfig(),
            MPSConfig(max_bond=9),
            MPSConfig(max_bond=2, svd_driver="gesvdj"),
            MPSConfig(max_bond=2, cutoff=1e-6),
        ):
            assert svd_dispatch._try_jacobi(x, unsuitable) is None
        with torch.enable_grad():
            assert svd_dispatch._try_jacobi(x, config) is None
        monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "0")
        assert svd_dispatch._try_jacobi(x, config) is None


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@pytest.mark.parametrize(
    "rows,cols,rank",
    [
        (2, 2, 2),
        (8, 16, 8),
        (16, 8, 5),
        (7, 13, 3),
        (16, 16, 8),
        (32, 32, 16),
        (32, 16, 16),
        (16, 32, 12),
        (16, 64, 16),
        (64, 16, 16),
        (32, 64, 32),
        (64, 32, 32),
    ],
)
def test_balanced_jacobi(rows: int, cols: int, rank: int) -> None:
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(1, cols, rows, generator=rng, dtype=torch.complex64).cuda().mH
    result = svd_dispatch._jacobi_launcher()(x, rank)
    assert result is not None
    left, right, gap, weight = result
    u, s, vh = torch.linalg.svd(x.cdouble(), full_matrices=False, driver="gesvd")
    target = (u[:, :, :rank] * s[:, None, :rank]) @ vh[:, :rank]
    diag = torch.diag_embed(s[:, :rank]).cdouble()
    for actual, expected in (
        (left.cdouble() @ right.cdouble(), target),
        (left.cdouble().mH @ left.cdouble(), diag),
        (right.cdouble() @ right.cdouble().mH, diag),
    ):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert weight == pytest.approx(float(s[:, rank:].square().sum()), rel=1e-9)
    if rank < min(rows, cols):
        assert gap == pytest.approx(float(s[0, rank - 1] - s[0, rank]), rel=1e-9)


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
def test_jacobi_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    config = MPSConfig(max_bond=2)
    x = torch.eye(4, device="cuda", dtype=torch.complex64)[None]
    solve = svd_dispatch._jacobi_launcher()
    assert solve(x, 2) is None
    for value in (float("nan"), float("inf")):
        assert solve(x * value, 2) is None
    for singular in ([0, 0, 0, 0], [4, 0, 0, 0], [4, 3, 2, 1], [1, 1, 1, 1]):
        matrix = x * torch.tensor(singular, device=x.device)
        assert (solve(matrix, 2) is None) == (singular == [1, 1, 1, 1])
        left, right, info = factorization._split_pair_matrix(
            matrix, left_dim=2, right_dim=2, config=config, balanced=True
        )
        assert info["rank"] == 2 and info["original_rank"] == 4
        assert info["singular_value_gap"] == pytest.approx(singular[1] - singular[2])
        tail = sum(v * v for v in singular[2:])
        assert info["discarded_weight"] == pytest.approx(tail)
        error = left.reshape(1, 4, 2) @ right.reshape(1, 2, 4) - matrix
        assert float(error.abs().square().sum()) == pytest.approx(tail, abs=1e-6)


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
def test_jacobi_bypasses_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("well-separated spectrum should use the fused split")

    monkeypatch.setattr(factorization, "_cuda_svd", unexpected)
    x = torch.diag(torch.arange(4, device="cuda")).cfloat()[None]
    _, _, info = factorization._split_pair_matrix(
        x, left_dim=2, right_dim=2, config=MPSConfig(max_bond=2), balanced=True
    )
    assert info["discarded_weight"] == pytest.approx(1.0)


@torch.no_grad()
def test_jacobi_bucket_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    route = svd_dispatch._try_bucket_jacobi
    x = torch.randn(8, 1, 4, 4, dtype=torch.complex64)
    config = MPSConfig(max_bond=2)
    assert route(x, config, "gesvd") is None
    if torch.cuda.is_available():
        x = x.cuda()
        for invalid in (
            x[:1],
            x[:, 0],
            x.expand(-1, 2, -1, -1),
            x.cdouble(),
            x.repeat(1, 1, 17, 1),
            x[:7].repeat(1, 1, 16, 16),
            x.detach().requires_grad_(),
        ):
            assert route(invalid, config, "gesvd") is None
        for policy in (
            MPSConfig(),
            MPSConfig(max_bond=65),
            MPSConfig(max_bond=2, cutoff=1e-6),
        ):
            assert route(x, policy, "gesvd") is None
        assert route(x, config, "gesvdj") is None
        with torch.enable_grad():
            assert route(x, config, "gesvd") is None
        monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "0")
        assert route(x, config, "gesvd") is None


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
@pytest.mark.parametrize(
    "bonds,rows,cols,rank",
    [
        (3, 2, 2, 2),
        (5, 8, 16, 8),
        (7, 26, 26, 13),
        (12, 32, 32, 16),
        (8, 64, 64, 32),
        (9, 64, 32, 16),
    ],
)
def test_jacobi_bucket(
    monkeypatch: pytest.MonkeyPatch, bonds: int, rows: int, cols: int, rank: int
) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    rng = torch.Generator().manual_seed(777)
    x = (
        torch.randn(bonds, 1, cols, rows, dtype=torch.complex64, generator=rng)
        .cuda()
        .mH
    )
    u, s, vh = torch.linalg.svd(x.cdouble(), full_matrices=False, driver="gesvd")
    expected = (u[..., :rank] * s[..., :rank].unsqueeze(-2)) @ vh[..., :rank, :]

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("a well-separated bucket should use the fused solver")

    monkeypatch.setattr(factorization, "_cuda_svd", unexpected)
    parts = factorization._split_pair_matrix_bucket(
        x,
        left_dim=rows // 2,
        right_dim=cols // 2,
        config=MPSConfig(max_bond=rank),
        balanced=True,
    )
    assert len(parts) == bonds
    for i, (left, right, info) in enumerate(parts):
        assert left.shape == (1, rows // 2, 2, rank) and right.shape == (
            1,
            rank,
            2,
            cols // 2,
        )
        assert info["rank"] == rank and info["original_rank"] == min(rows, cols)
        lmat = left.flatten(1, 2).cdouble()
        rmat = right.flatten(2, 3).cdouble()
        torch.testing.assert_close(lmat @ rmat, expected[i], atol=3e-6, rtol=3e-6)
        diag = torch.diag_embed(s[i, :, :rank]).cdouble()
        for gram in (lmat.mH @ lmat, rmat @ rmat.mH):
            torch.testing.assert_close(gram, diag, atol=3e-6, rtol=3e-6)
        assert info["discarded_weight"] == pytest.approx(
            float(s[i, :, rank:].square().sum()), rel=1e-8
        )
        if rank < min(rows, cols):
            assert info["singular_value_gap"] == pytest.approx(
                float(s[i, 0, rank - 1] - s[i, 0, rank]), rel=1e-8
            )
        else:
            assert "singular_value_gap" not in info


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
def test_jacobi_bucket_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    x = torch.diag(torch.arange(4, device="cuda")).cfloat().repeat(3, 1, 1, 1)
    solve = svd_dispatch._bucket_jacobi_launcher()
    assert solve(x, 2) is not None
    x[1] = torch.eye(4, device="cuda")
    assert solve(x, 2) is None
    parts = factorization._split_pair_matrix_bucket(
        x, left_dim=2, right_dim=2, config=MPSConfig(max_bond=2), balanced=True
    )
    assert [info["discarded_weight"] for _, _, info in parts] == pytest.approx(
        [1.0, 2.0, 1.0]
    )
    x[1] = 0
    assert solve(x, 2) is not None
    x[1, 0, 0, 0] = float("nan")
    assert solve(x, 2) is None


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
def test_jacobi_small_separated_tail() -> None:
    solve = svd_dispatch._bucket_jacobi_launcher()
    spectrum = torch.zeros(32, dtype=torch.float32, device="cuda")
    spectrum[0] = 1.0
    spectrum[1] = 1e-8
    spectrum[2] = 1e-11
    x = torch.diag(spectrum).cfloat().repeat(3, 1, 1, 1)
    result = solve(x, 2)
    assert result is not None
    left, right, values = result
    for gap, tail in values:
        assert gap == pytest.approx(1e-8 - 1e-11, abs=1e-14)
        assert tail == pytest.approx(1e-22, abs=1e-28)
    torch.testing.assert_close(
        (left @ right)[0, 0, 1, 1].real, spectrum[1], atol=1e-14, rtol=1e-6
    )
    # Even a tiny discarded norm cannot justify splitting a tie.
    x[0, 0, 1, 1] = 1e-11
    assert solve(x, 2) is None
    x[0, 0, 1, 1] = 1e-8
    x[0, 0, 2, 2] = 2e-9
    assert solve(x, 2) is None


@torch.no_grad()
@pytest.mark.parametrize(
    "outer,auto,batch,expected",
    [(8, True, 1, False), (8, False, 1, True), (16, True, 1, True), (8, True, 2, True)],
)
def test_narrow_pair_dispatch(
    monkeypatch: pytest.MonkeyPatch, outer: int, auto: bool, batch: int, expected: bool
) -> None:
    from flagquantum.simulation.mps import state

    calls = []

    def lookup(*args: object) -> None:
        calls.append(True)

    monkeypatch.setattr(state, "_auto_enabled", lambda device: auto)
    monkeypatch.setattr(state, "_mps_two_site_implementation", lookup)
    monkeypatch.setenv("FQ_TRITON_MPS_TWO_SITE", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    left = torch.randn(batch, outer, 2, 16, dtype=torch.complex64)
    right = torch.randn(batch, 16, 2, 32, dtype=torch.complex64)
    pair = state.MPSState([left, right], config=MPSConfig(max_bond=32))
    pair.apply_two(torch.eye(4, dtype=left.dtype), 0)
    assert bool(calls) == expected
    actual = pair.tensors[0].flatten(1, 2) @ pair.tensors[1].flatten(2, 3)
    torch.testing.assert_close(
        actual, left.flatten(1, 2) @ right.flatten(2, 3), atol=3e-5, rtol=3e-5
    )


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
@pytest.mark.parametrize("reverse", [False, True])
def test_shard_pair_dispatch(monkeypatch: pytest.MonkeyPatch, reverse: bool) -> None:
    from unittest.mock import Mock

    from flagquantum.simulation.mps import rank_local

    rng = torch.Generator().manual_seed(302)
    left, right, gate = [
        torch.randn(*shape, generator=rng, dtype=torch.complex64).cuda()
        for shape in ((1, 16, 2, 16), (1, 16, 2, 16), (4, 4))
    ]
    config = MPSConfig(max_bond=16)
    apply = rank_local.apply_two_mps_tensors_with_info
    fused = Mock(wraps=rank_local._apply_cataloged_mps_two_site)
    solver = Mock(wraps=svd_dispatch._jacobi_launcher())
    monkeypatch.setattr(rank_local, "_apply_cataloged_mps_two_site", fused)
    monkeypatch.setattr(svd_dispatch, "_jacobi_launcher", lambda: solver)
    monkeypatch.setenv("FQ_TRITON_MPS_SHARDED", "0")
    a, b, ref = apply(left, right, gate, config, balanced=True, reverse=reverse)
    assert not fused.called and not solver.called
    monkeypatch.setenv("FQ_TRITON_MPS_SHARDED", "1")
    c, d, info = apply(left, right, gate, config, balanced=True, reverse=reverse)
    assert fused.call_count == int(not reverse)
    solver.assert_called_once()
    assert info["rank"] == ref["rank"] == 16
    assert info["discarded_weight"] == pytest.approx(ref["discarded_weight"], rel=1e-5)
    expected = a.flatten(1, 2) @ b.flatten(2)
    actual = c.flatten(1, 2) @ d.flatten(2)
    assert torch.linalg.norm(actual - expected) < 5e-5 * torch.linalg.norm(expected)
    with torch.enable_grad():
        apply(left, right, gate, config, balanced=True)
    assert fused.call_count == int(not reverse)
    solver.assert_called_once()


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[cuda, pytest.mark.gpu, pytest.mark.triton])],
)
@torch.no_grad()
def test_shard_bucket_distinct_gates(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from benchmarks.mps_forward_parity import Case
    from benchmarks.mps_sharded_forward import make_circuit
    from flagquantum.simulation.mps import rank_local

    rng = torch.Generator().manual_seed(319)
    gates = [
        ((2 * i, 2 * i + 1), torch.randn(4, 4, generator=rng, dtype=torch.complex64))
        for i in range(3)
    ]
    ir = make_circuit(Case("brickwork", 6, 1, 16), gates, torch.device(device)).to_ir()
    sites = [
        tuple(
            torch.randn(1, 16, 2, 16, generator=rng, dtype=torch.complex64).to(device)
            for _ in range(2)
        )
        for _ in gates
    ]
    config = MPSConfig(max_bond=16)
    if device == "cuda":
        solve = Mock(wraps=svd_dispatch._bucket_jacobi_launcher())
        monkeypatch.setattr(svd_dispatch, "_bucket_jacobi_launcher", lambda: solve)
    outputs = rank_local._apply_rank_bucket(ir.instructions, sites, config)
    if device == "cuda":
        solve.assert_called_once()
    assert len(outputs) == len(gates)
    for result, (left, right), (_, gate) in zip(outputs, sites, gates, strict=True):
        assert len(result) == 3
        a, b, info = result
        theta = torch.einsum(
            "blsm,bmtr->blstr", left.cdouble(), right.cdouble()
        ).reshape(1, 16, 4, 16)
        x = torch.einsum("ij,bljr->blir", gate.to(device).cdouble(), theta).reshape(
            1, 32, 32
        )
        u, s, v = torch.linalg.svd(x, full_matrices=False)
        expected = (u[:, :, :16] * s[:, None, :16]) @ v[:, :16]
        actual = a.cdouble().flatten(1, 2) @ b.cdouble().flatten(2)
        assert torch.linalg.norm(actual - expected) < 5e-5 * torch.linalg.norm(expected)
        assert info["rank"] == 16
        assert info["discarded_weight"] == pytest.approx(
            float(s[:, 16:].square().sum()), rel=1e-5
        )


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@pytest.mark.parametrize(
    "m,n", [(8, 32), (32, 8), (13, 29), (29, 13), (6, 15), (15, 6)]
)
@pytest.mark.parametrize("truncate", [True, False])
@torch.no_grad()
def test_rectangular_bucket_transposed_layout(m: int, n: int, truncate: bool) -> None:
    rng = torch.Generator().manual_seed(39)
    x = torch.randn(3, 1, n, m, generator=rng, dtype=torch.complex64).cuda().mH
    rank = min(m, n) - (2 if truncate else 0)
    result = svd_dispatch._bucket_jacobi_launcher()(x, rank)
    assert result is not None
    left, right, details = result
    original = x.cpu().cdouble()
    u, s, vh = torch.linalg.svd(original, full_matrices=False)
    expected = (u[..., :rank] * s[..., :rank].unsqueeze(-2)) @ vh[..., :rank, :]
    diagonal = torch.diag_embed(s[..., :rank]).cdouble()
    a, b = left.cpu().cdouble(), right.cpu().cdouble()
    for actual, reference in [
        (a @ b, expected),
        (a.mH @ a, diagonal),
        (b @ b.mH, diagonal),
    ]:
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-6)
    for (gap, tail), values in zip(details, s[:, 0], strict=True):
        assert tail == pytest.approx(float(values[rank:].square().sum()), rel=1e-9)
        if truncate:
            assert gap == pytest.approx(
                float(values[rank - 1] - values[rank]), rel=1e-9
            )
    x[1].fill_(float("nan"))
    assert svd_dispatch._bucket_jacobi_launcher()(x, rank) is None


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
def test_narrow_shard_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = MPSConfig(max_bond=64)
    matrix = torch.eye(16, 64, device="cuda", dtype=torch.complex64)[None]
    try_split = svd_dispatch._try_narrow_jacobi
    for key in ("FQ_MPS_SHARD_STREAMS", "FQ_MPS_NARROW_JACOBI"):
        monkeypatch.setenv(key, "0")
    assert try_split(matrix, cfg) is None
    monkeypatch.setenv("FQ_MPS_NARROW_JACOBI", "1")
    assert try_split(matrix, cfg) is None
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    for x in (
        matrix.expand(2, -1, -1),
        matrix.cdouble(),
        matrix.repeat(1, 1, 2),
        matrix.detach().requires_grad_(),
        matrix * float("nan"),
    ):
        assert try_split(x, cfg) is None
    for config in (
        MPSConfig(max_bond=8),
        MPSConfig(max_bond=64, cutoff=1e-6),
        MPSConfig(max_bond=64, allow_wide_projection=False),
        MPSConfig(max_bond=64, limit_shard_projection=True),
        MPSConfig(max_bond=64, svd_driver="gesvdj"),
    ):
        assert try_split(matrix, config) is None
    with torch.inference_mode():
        assert try_split(matrix, cfg) is None
    with torch.enable_grad():
        assert try_split(matrix, cfg) is None
    launch = svd_dispatch._jacobi_launcher()
    assert launch(matrix, 8) is None
    assert launch(matrix.repeat(1, 1, 2), 16) is None
    for x in (matrix, matrix.mH, matrix * 0, matrix[:, :, :1].expand_as(matrix)):
        result = try_split(x, cfg)
        assert result is not None
        a, b, _, loss = result
        assert loss == 0.0
        torch.testing.assert_close(a @ b, x, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize(
    "sharded,accepted", [(True, True), (True, False), (False, False)]
)
@torch.no_grad()
def test_narrow_split_precedence(monkeypatch, sharded, accepted):
    x = torch.eye(16, 64, dtype=torch.complex64)[None]
    calls = []

    def narrow(matrix, config):
        calls.append("narrow")
        return (matrix[:, :, :16], matrix, 1.0, 0.0) if accepted else None

    def original(matrix, *args, **kwargs):
        calls.append("projection")
        return (matrix[:, :, :16], matrix, [(1.0, 0.0)])

    monkeypatch.setattr(factorization, "_try_narrow_jacobi", narrow)
    monkeypatch.setattr(factorization, "try_wide_projection", original)
    a, b, info = factorization._split_pair_matrix(
        x,
        left_dim=8,
        right_dim=32,
        config=MPSConfig(max_bond=64),
        balanced=True,
        sharded=sharded,
    )
    assert calls == (["narrow"] if sharded else []) + (
        [] if accepted else ["projection"]
    )
    assert info["rank"] == info["original_rank"] == 16
    assert info["discarded_weight"] == 0.0
    assert "singular_value_gap" not in info
    torch.testing.assert_close(a.reshape(1, 16, 16) @ b.reshape(1, 16, 64), x)


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
@pytest.mark.parametrize("rows,cols,rank", [(6, 10, 3), (14, 8, 7), (16, 16, 8)])
def test_double_jacobi_dispatch(
    monkeypatch: pytest.MonkeyPatch, rows: int, cols: int, rank: int
) -> None:
    rng = torch.Generator().manual_seed(421)
    x = torch.randn(1, cols, rows, dtype=torch.complex128, generator=rng).cuda().mH
    config = MPSConfig(max_bond=rank)
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    monkeypatch.delenv("FQ_TRITON_MPS_JACOBI_DOUBLE", raising=False)
    assert svd_dispatch._try_jacobi(x, config) is None
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "1")
    assert svd_dispatch._try_jacobi(x, config, sharded=True) is None
    result = svd_dispatch._try_jacobi(x, config)
    assert result is not None
    a, b, _, tail = result
    u, s, vh = torch.linalg.svd(x.contiguous(), full_matrices=False, driver="gesvd")
    target = (u[:, :, :rank] * s[:, None, :rank]) @ vh[:, :rank]
    torch.testing.assert_close(a @ b, target, rtol=1e-10, atol=1e-11)
    assert tail == pytest.approx(float(s[:, rank:].square().sum()), rel=1e-10)
    assert svd_dispatch._try_jacobi(x.repeat(1, 4, 1), config) is None


def test_double_jacobi_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FQ_TRITON_MPS_JACOBI_DOUBLE", raising=False)
    assert svd_dispatch._jacobi_dtype_enabled(torch.complex64)
    assert not svd_dispatch._jacobi_dtype_enabled(torch.complex128)
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "1")
    assert svd_dispatch._jacobi_dtype_enabled(torch.complex128)
    assert not svd_dispatch._jacobi_dtype_enabled(torch.float64)


@pytest.mark.parametrize("policy", ["auto", "1", "roundoff"])
@pytest.mark.parametrize("rank", [3, 4])
@torch.no_grad()
def test_roundoff_fallback(
    monkeypatch: pytest.MonkeyPatch, policy: str, rank: int
) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", policy)
    x = torch.diag(torch.tensor([1.0, 2e-14, 3e-15, 1e-15], dtype=torch.complex128))[
        None
    ]
    a, b, info = factorization._split_pair_matrix(
        x, left_dim=2, right_dim=2, config=MPSConfig(max_bond=rank), balanced=True
    )
    restored = a.reshape(4, rank) @ b.reshape(rank, 4)
    kept = 2 if policy == "roundoff" else rank
    expected = x[0].clone()
    expected[kept:] = 0
    assert info["rank"] == rank
    torch.testing.assert_close(restored, expected, atol=1e-30, rtol=1e-13)
    lost = float(x[0, kept:].abs().square().sum())
    assert info["discarded_weight"] == pytest.approx(lost, abs=1e-42, rel=1e-12)


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
@pytest.mark.parametrize("rank", [3, 4])
def test_roundoff_weight(monkeypatch: pytest.MonkeyPatch, rank: int) -> None:
    x = torch.diag(
        torch.tensor([1.0, 2e-14, 3e-15, 1e-15], dtype=torch.complex128, device="cuda")
    )[None]
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    for mode in ("1", "roundoff", "1"):
        monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", mode)
        result = svd_dispatch._try_jacobi(x, MPSConfig(max_bond=rank))
        assert result is not None
        a, b, _, tail = result
        kept = 2 if mode == "roundoff" else rank
        expected = x.clone()
        expected[:, kept:] = 0
        torch.testing.assert_close(a @ b, expected, rtol=1e-12, atol=1e-30)
        lost = float(x[:, kept:].abs().square().sum())
        assert tail == pytest.approx(lost, rel=1e-12, abs=1e-42)


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
@pytest.mark.parametrize("rows,cols,rank", [(8, 16, 8), (32, 32, 16), (32, 16, 13)])
def test_double_bucket_dispatch(
    monkeypatch: pytest.MonkeyPatch, rows: int, cols: int, rank: int
) -> None:
    rng = torch.Generator().manual_seed(421)
    x = torch.randn(5, 1, cols, rows, dtype=torch.complex128, generator=rng).cuda().mH
    config = MPSConfig(max_bond=rank)
    route = svd_dispatch._try_bucket_jacobi
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "roundoff")
    monkeypatch.delenv("FQ_MPS_DOUBLE_BUCKET", raising=False)
    assert route(x, config, "gesvd") is None
    monkeypatch.setenv("FQ_MPS_DOUBLE_BUCKET", "1")
    assert route(x, config, "gesvd", sharded=True) is None
    assert route(x, config, "gesvdj") is None
    assert route(x.repeat(1, 1, 5, 1), config, "gesvd") is None
    result = route(x, config, "gesvd")
    assert result is not None
    a, b, diagnostics = result
    u, s, vh = torch.linalg.svd(x.contiguous(), full_matrices=False, driver="gesvd")
    target = (u[..., :rank] * s[..., None, :rank]) @ vh[..., :rank, :]
    torch.testing.assert_close(a @ b, target, rtol=1e-10, atol=1e-11)
    for i, (_, tail) in enumerate(diagnostics):
        expected = float(s[i, :, rank:].square().sum())
        assert tail == pytest.approx(expected, rel=1e-10, abs=1e-24)
    bad = x.clone()
    bad[2, 0, 0, 0] = float("nan")
    assert route(bad, config, "gesvd") is None
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "1")
    assert route(x, config, "gesvd") is None
