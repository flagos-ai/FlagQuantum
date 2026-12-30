from __future__ import annotations

import pytest
import torch

import flagquantum as fq
import flagquantum.runtime.executors.mps.factorization as runtime_factorization
import flagquantum.runtime.executors.mps.forward as forward
from flagquantum.runtime.executors.mps.factorization import (
    FactorizationWorkspacePolicy,
)
from flagquantum.simulation.mps import factorization as mps_factorization
from flagquantum.simulation.mps.factorization import (
    _balanced_projected_factors,
    _gram_eigh_projected_svd,
    _resolve_mps_factorization_driver,
    _split_pair_matrix,
    _split_pair_matrix_bucket,
)
from flagquantum.simulation.mps.models import MPS_SVD_DRIVERS, MPSConfig

pytestmark = pytest.mark.unit


def _enable_simulated_cuda(
    monkeypatch: pytest.MonkeyPatch, *, capturing: bool = False
) -> None:
    monkeypatch.setattr(mps_factorization, "_is_cuda_tensor", lambda _matrix: True)
    monkeypatch.setattr(
        mps_factorization,
        "cuda_stream_is_capturing",
        lambda _device: capturing,
    )


@pytest.mark.parametrize(
    ("dtype", "reconstruction_tolerance", "orthogonality_tolerance"),
    [
        (torch.complex64, 3e-6, 5e-6),
        (torch.complex128, 1e-12, 1e-12),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [(3, 8, 12), (3, 12, 8), (3, 8, 8)],
)
@pytest.mark.parametrize("rank_limit", [None, 4])
@pytest.mark.parametrize("use_fp64", [False, True])
def test_gram_eigh_projected_factorization_matches_best_rank_projection(
    dtype: torch.dtype,
    reconstruction_tolerance: float,
    orthogonality_tolerance: float,
    shape: tuple[int, int, int],
    rank_limit: int | None,
    use_fp64: bool,
) -> None:
    generator = torch.Generator().manual_seed(41)
    matrix = torch.randn(shape, generator=generator, dtype=dtype)
    left, singular, right = _gram_eigh_projected_svd(
        matrix,
        use_fp64=use_fp64,
        rank_limit=rank_limit,
    )
    retained = left.shape[-1]
    assert retained == (min(shape[-2:]) if rank_limit is None else rank_limit)
    assert left.shape == (*shape[:-2], shape[-2], retained)
    assert right.shape == (*shape[:-2], retained, shape[-1])
    assert singular.shape == (*shape[:-2], min(shape[-2:]))
    assert singular.dtype == (
        torch.float32 if dtype == torch.complex64 else torch.float64
    )

    reference_left, reference_singular, reference_vh = torch.linalg.svd(
        matrix, full_matrices=False
    )
    torch.testing.assert_close(singular, reference_singular)
    projection_tolerance = 3e-6 if dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(
        right,
        left.mH @ matrix,
        atol=projection_tolerance,
        rtol=projection_tolerance,
    )
    identity = torch.eye(retained, dtype=dtype).expand(*shape[:-2], retained, retained)
    assert float((left.mH @ left - identity).abs().max()) < (orthogonality_tolerance)
    best_projection = reference_left[..., :retained] @ (
        reference_singular[..., :retained, None] * reference_vh[..., :retained, :]
    )
    residual = torch.linalg.vector_norm(left @ right - best_projection)
    scale = torch.linalg.vector_norm(matrix)
    assert float(residual / scale) < reconstruction_tolerance


def test_balanced_projected_factors_keep_zero_singular_values_finite() -> None:
    identity = torch.eye(2, dtype=torch.complex64)
    singular = torch.tensor([4.0, 0.0], dtype=torch.float32)
    projected = torch.diag(torch.tensor([4.0, 0.0], dtype=torch.complex64))
    left, right = _balanced_projected_factors(identity, singular, projected, 2)
    expected = torch.diag(torch.tensor([2.0, 0.0], dtype=torch.complex64))
    assert bool(torch.isfinite(left).all() & torch.isfinite(right).all())
    torch.testing.assert_close(left, expected)
    torch.testing.assert_close(right, expected)


@pytest.mark.parametrize("bucketed", [False, True])
@pytest.mark.parametrize("driver", ["gram_eigh", "gram_eigh_fp64"])
@pytest.mark.parametrize("balanced", [False, True])
def test_projected_split_uses_gram_path_and_reports_driver(
    monkeypatch: pytest.MonkeyPatch,
    bucketed: bool,
    driver: str,
    balanced: bool,
) -> None:
    _enable_simulated_cuda(monkeypatch)
    generator = torch.Generator().manual_seed(82)
    matrices = torch.randn(3, 2, 8, 8, generator=generator, dtype=torch.complex64)
    config = MPSConfig(max_bond=4, cutoff=0.0, svd_driver=driver)
    mps_factorization.reset_mps_gram_eigh_stats()
    mps_factorization.reset_mps_svd_fallback_stats()

    with torch.no_grad():
        if bucketed:
            results = _split_pair_matrix_bucket(
                matrices,
                left_dim=4,
                right_dim=4,
                config=config,
                balanced=balanced,
            )
            left, right, info = results[0]
            source = matrices[0]
        else:
            left, right, info = _split_pair_matrix(
                matrices[0],
                left_dim=4,
                right_dim=4,
                config=config,
                balanced=balanced,
            )
            source = matrices[0]

    assert info["method"] == "svd"
    assert info["rank"] == 4
    assert info["svd_driver"] == driver
    assert mps_factorization.mps_gram_eigh_stats() == {
        "selected": 1,
        "selected_fp64": int(driver == "gram_eigh_fp64"),
        "fp64_retries": 0,
        "fallbacks": 0,
        "ineligible_requests": 0,
        "nonfinite_outputs": 0,
    }
    assert mps_factorization.mps_svd_fallback_stats() == {
        "requested_driver_failures": 0,
        "gesvd_driver_fallbacks": 0,
        "isolated_gesvd_retries": 0,
        "isolated_gesvd_matrices": 0,
        "nonfinite_svd_outputs": 0,
    }
    reconstructed = left.reshape(2, 8, 4) @ right.reshape(2, 4, 8)
    u, s, vh = torch.linalg.svd(source, full_matrices=False)
    projected = u[:, :, :4] @ (s[:, :4, None] * vh[:, :4, :])
    torch.testing.assert_close(reconstructed, projected, atol=3e-6, rtol=3e-6)


def test_bucket_gram_split_preserves_per_bond_cutoff_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_simulated_cuda(monkeypatch)
    spectra = torch.tensor(
        [
            [0.9, 0.01, 0.001, 0.0001],
            [0.8, 0.5, 0.3, 0.002],
        ],
        dtype=torch.float32,
    )
    matrix = torch.diag_embed(spectra).to(torch.complex64).unsqueeze(1)
    config = MPSConfig(cutoff=0.05, svd_driver="gram_eigh")
    mps_factorization.reset_mps_gram_eigh_stats()

    with torch.no_grad():
        results = _split_pair_matrix_bucket(
            matrix,
            left_dim=2,
            right_dim=2,
            config=config,
        )

    assert [item[2]["rank"] for item in results] == [1, 3]
    assert all(item[2]["svd_driver"] == "gram_eigh" for item in results)
    assert mps_factorization.mps_gram_eigh_stats()["selected"] == 1
    for source, (left, right, info) in zip(matrix, results, strict=True):
        rank = int(info["rank"])
        reconstructed = left.reshape(
            source.shape[0], source.shape[-2], rank
        ) @ right.reshape(source.shape[0], rank, source.shape[-1])
        expected = torch.zeros_like(source)
        expected[:, :rank, :rank] = source[:, :rank, :rank]
        torch.testing.assert_close(reconstructed, expected, atol=3e-6, rtol=3e-6)


def test_gram_failure_falls_back_to_gesvd_and_updates_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_simulated_cuda(monkeypatch)
    matrix = torch.eye(8, dtype=torch.complex64).expand(2, 8, 8).clone()
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    calls = []

    def failing_gram(*args, **kwargs):
        raise torch.linalg.LinAlgError("synthetic Gram failure")

    def fake_svd(source, *, driver, validate=None):
        calls.append((tuple(source.shape), driver))
        return u, s, vh

    monkeypatch.setattr(mps_factorization, "_gram_eigh_projected_svd", failing_gram)
    monkeypatch.setattr(mps_factorization, "_cuda_svd", fake_svd)
    mps_factorization.reset_mps_gram_eigh_stats()

    with torch.no_grad():
        _, _, info = _split_pair_matrix(
            matrix,
            left_dim=4,
            right_dim=4,
            config=MPSConfig(max_bond=4, svd_driver="gram_eigh_fp64"),
        )

    assert calls == [((2, 8, 8), "gesvd")]
    assert info["svd_driver"] == "gesvd"
    assert mps_factorization.mps_gram_eigh_stats() == {
        "selected": 0,
        "selected_fp64": 0,
        "fp64_retries": 0,
        "fallbacks": 1,
        "ineligible_requests": 0,
        "nonfinite_outputs": 0,
    }


def test_gram_fp32_convergence_failure_retries_in_fp64_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = torch.randn(
        2,
        8,
        8,
        generator=torch.Generator().manual_seed(117),
        dtype=torch.complex64,
    )
    original_eigh = torch.linalg.eigh
    calls = []

    def convergence_failing_eigh(gram):
        calls.append(gram.dtype)
        if gram.dtype == torch.complex64:
            raise torch.linalg.LinAlgError("synthetic FP32 convergence failure")
        return original_eigh(gram)

    monkeypatch.setattr(torch.linalg, "eigh", convergence_failing_eigh)
    mps_factorization.reset_mps_gram_eigh_stats()

    left, singular, right = _gram_eigh_projected_svd(
        matrix,
        use_fp64=False,
        rank_limit=4,
    )

    assert calls == [torch.complex64, torch.complex128]
    assert left.dtype == matrix.dtype
    assert singular.dtype == torch.float32
    assert right.dtype == matrix.dtype
    torch.testing.assert_close(right, left.mH @ matrix)
    assert mps_factorization.mps_gram_eigh_stats() == {
        "selected": 0,
        "selected_fp64": 0,
        "fp64_retries": 1,
        "fallbacks": 0,
        "ineligible_requests": 0,
        "nonfinite_outputs": 0,
    }


def test_nonfinite_gram_fp32_outputs_retry_in_fp64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = torch.eye(4, dtype=torch.complex64)
    original_eigh = torch.linalg.eigh
    calls = []

    def nonfinite_eigh(gram):
        calls.append(gram.dtype)
        values, vectors = original_eigh(gram)
        if gram.dtype == torch.complex64:
            vectors = vectors.clone()
            vectors[0, 0] = float("nan")
        return values, vectors

    monkeypatch.setattr(torch.linalg, "eigh", nonfinite_eigh)
    mps_factorization.reset_mps_gram_eigh_stats()

    left, singular, right = _gram_eigh_projected_svd(matrix)

    assert calls == [torch.complex64, torch.complex128]
    assert left.dtype == matrix.dtype
    assert singular.dtype == torch.float32
    assert right.dtype == matrix.dtype
    torch.testing.assert_close(right, left.mH @ matrix)
    stats = mps_factorization.mps_gram_eigh_stats()
    assert stats["fp64_retries"] == 1
    assert stats["nonfinite_outputs"] == 0


def test_nonfinite_gram_fp64_outputs_are_counted_and_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = torch.eye(4, dtype=torch.complex64)
    original_eigh = torch.linalg.eigh

    def nonfinite_eigh(gram):
        values, vectors = original_eigh(gram)
        vectors = vectors.clone()
        vectors[0, 0] = float("nan")
        return values, vectors

    monkeypatch.setattr(torch.linalg, "eigh", nonfinite_eigh)
    mps_factorization.reset_mps_gram_eigh_stats()
    with pytest.raises(torch.linalg.LinAlgError, match="returned non-finite factors"):
        _gram_eigh_projected_svd(matrix)
    stats = mps_factorization.mps_gram_eigh_stats()
    assert stats["fp64_retries"] == 1
    assert stats["nonfinite_outputs"] == 1


@pytest.mark.parametrize(
    "ineligible",
    ["grad_enabled", "requires_grad", "inference_mode", "capturing"],
)
def test_gram_eligibility_fails_closed(
    monkeypatch: pytest.MonkeyPatch, ineligible: str
) -> None:
    _enable_simulated_cuda(monkeypatch, capturing=ineligible == "capturing")
    matrix = torch.eye(8, dtype=torch.complex64)
    if ineligible == "requires_grad":
        matrix.requires_grad_(True)
    mps_factorization.reset_mps_gram_eigh_stats()

    if ineligible == "inference_mode":
        with torch.inference_mode():
            resolved, selected = _resolve_mps_factorization_driver(
                matrix,
                driver="gram_eigh",
                balanced=False,
            )
    elif ineligible == "grad_enabled":
        resolved, selected = _resolve_mps_factorization_driver(
            matrix,
            driver="gram_eigh",
            balanced=False,
        )
    else:
        with torch.no_grad():
            resolved, selected = _resolve_mps_factorization_driver(
                matrix,
                driver="gram_eigh",
                balanced=False,
            )

    assert (resolved, selected) == ("gesvd", False)
    assert mps_factorization.mps_gram_eigh_stats()["ineligible_requests"] == 1


def test_gram_eligibility_rejects_compile_and_function_transforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_simulated_cuda(monkeypatch)
    matrix = torch.eye(8, dtype=torch.complex64)
    mps_factorization.reset_mps_gram_eigh_stats()

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        assert _resolve_mps_factorization_driver(
            matrix, driver="gram_eigh", balanced=False
        ) == ("gesvd", False)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(torch._C, "_are_functorch_transforms_active", lambda: True)
    with torch.no_grad():
        assert _resolve_mps_factorization_driver(
            matrix, driver="gram_eigh", balanced=False
        ) == ("gesvd", False)
    assert mps_factorization.mps_gram_eigh_stats()["ineligible_requests"] == 2


def test_gram_rejects_non_cuda_and_grad_enabled_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = torch.eye(8, dtype=torch.complex64)
    mps_factorization.reset_mps_gram_eigh_stats()
    with torch.no_grad():
        assert _resolve_mps_factorization_driver(
            matrix, driver="gram_eigh", balanced=False
        ) == ("gesvd", False)

    _enable_simulated_cuda(monkeypatch)
    assert _resolve_mps_factorization_driver(
        matrix, driver="gram_eigh", balanced=False
    ) == ("gesvd", False)
    assert mps_factorization.mps_gram_eigh_stats()["ineligible_requests"] == 2


def test_auto_routes_only_measured_cuda_gram_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_simulated_cuda(monkeypatch)
    mps_factorization.reset_mps_gram_eigh_stats()
    small = torch.empty((2, 32, 32), dtype=torch.complex64, device="meta")
    measured = torch.empty((2, 64, 64), dtype=torch.complex64, device="meta")
    oversized = torch.empty((2048, 64, 64), dtype=torch.complex64, device="meta")

    with torch.no_grad():
        assert _resolve_mps_factorization_driver(
            small, driver="auto", balanced=False
        ) == ("gesvd", False)
        assert _resolve_mps_factorization_driver(
            measured, driver="auto", balanced=False
        ) == ("gram_eigh_fp64", True)
        assert _resolve_mps_factorization_driver(
            oversized, driver="auto", balanced=False
        ) == ("gesvd", False)

    stats = mps_factorization.mps_gram_eigh_stats()
    assert stats["ineligible_requests"] == 0


def test_default_gesvd_driver_does_not_select_gram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_simulated_cuda(monkeypatch)
    matrix = torch.eye(8, dtype=torch.complex64)
    mps_factorization.reset_mps_gram_eigh_stats()
    with torch.no_grad():
        assert _resolve_mps_factorization_driver(
            matrix, driver=MPSConfig().svd_driver, balanced=False
        ) == ("gesvd", False)
    assert all(value == 0 for value in mps_factorization.mps_gram_eigh_stats().values())


@pytest.mark.parametrize(
    "driver",
    [
        None,
        "gesvd",
        "gesvdj",
        "gesvda",
        "gram_eigh",
        "gram_eigh_fp64",
        "auto",
    ],
)
def test_config_and_runtime_policy_accept_known_drivers(
    driver: str | None,
) -> None:
    assert MPSConfig(svd_driver=driver).svd_driver == driver
    assert FactorizationWorkspacePolicy(svd_driver=driver).svd_driver == driver
    assert driver in MPS_SVD_DRIVERS


@pytest.mark.parametrize("driver", ["unknown", "gesvd-auto"])
def test_config_and_runtime_policy_reject_unknown_drivers(driver: str) -> None:
    with pytest.raises(ValueError, match="unsupported CUDA SVD driver"):
        MPSConfig(svd_driver=driver)
    with pytest.raises(ValueError, match="unsupported CUDA SVD driver"):
        FactorizationWorkspacePolicy(svd_driver=driver)


def test_rank_owned_forward_propagates_policy_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str | None] = []

    def capture_canonicalization(state, *, center, transport):
        del center, transport
        captured.append(state.config.svd_driver)
        return {}

    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(forward.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(forward.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(forward.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(forward._placement, "resolve_local_world_size", lambda _: 1)
    monkeypatch.setattr(forward.dist, "all_gather", lambda *args, **kwargs: None)
    monkeypatch.setattr(forward, "all_gather_json", lambda _: [[]])
    monkeypatch.setattr(
        forward, "canonicalize_rank_owned_mps", capture_canonicalization
    )
    monkeypatch.setattr(forward, "_global_mps_layout", lambda _: ((), (0,)))

    forward.execute_torch_distributed_mps_forward(
        fq.Circuit(1),
        rebalance_threshold=float("inf"),
        factorization_workspace_policy=FactorizationWorkspacePolicy(
            svd_driver="gram_eigh_fp64"
        ),
    )

    assert captured == ["gram_eigh_fp64"]


def test_rank_owned_forward_uses_environment_driver_without_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str | None] = []

    def capture_canonicalization(state, *, center, transport):
        del center, transport
        captured.append(state.config.svd_driver)
        return {}

    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(forward.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(forward.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(forward.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(forward._placement, "resolve_local_world_size", lambda _: 1)
    monkeypatch.setattr(forward.dist, "all_gather", lambda *args, **kwargs: None)
    monkeypatch.setattr(forward, "all_gather_json", lambda _: [[]])
    monkeypatch.setattr(
        forward, "canonicalize_rank_owned_mps", capture_canonicalization
    )
    monkeypatch.setattr(forward, "_global_mps_layout", lambda _: ((), (0,)))
    monkeypatch.setattr(runtime_factorization, "mps_svd_driver", lambda _device: "auto")

    forward.execute_torch_distributed_mps_forward(
        fq.Circuit(1),
        rebalance_threshold=float("inf"),
    )

    assert captured == ["auto"]


@pytest.mark.parametrize("rows,cols", [(8, 8), (8, 12), (12, 8)])
@pytest.mark.parametrize("cutoff,rank", [(0.01, 3), (0.3, 2)])
def test_capped_gram_projection_keeps_tail_diagnostics(
    monkeypatch: pytest.MonkeyPatch, rows: int, cols: int, cutoff: float, rank: int
) -> None:
    _enable_simulated_cuda(monkeypatch)
    spectrum = torch.tensor(
        [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125]
    )
    matrix = torch.zeros(1, rows, cols, dtype=torch.complex64)
    matrix[0].diagonal().copy_(spectrum)
    config = MPSConfig(max_bond=3, cutoff=cutoff, svd_driver="gram_eigh_fp64")
    limit = mps_factorization._projected_rank_limit(8, config=config)
    assert limit == 3
    with torch.no_grad():
        left, right, info = _split_pair_matrix(
            matrix, left_dim=rows // 2, right_dim=cols // 2, config=config
        )
    assert info["svd_driver"] == "gram_eigh_fp64"
    assert info["rank"] == rank and info["original_rank"] == 8
    assert info["singular_value_gap"] == pytest.approx(
        float(spectrum[rank - 1] - spectrum[rank])
    )
    lost = float(spectrum[rank:].square().sum())
    assert info["discarded_weight"] == pytest.approx(lost)
    projected = left.reshape(rows, rank) @ right.reshape(rank, cols)
    assert float((matrix[0] - projected).norm().square()) == pytest.approx(lost)


@pytest.mark.parametrize(
    "shape,eligible",
    [((1, 8192, 8192), True), ((1, 8193, 4096), False), ((2, 4096, 4096), False)],
)
def test_large_gram_requires_explicit_singleton_fp64(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...], eligible: bool
) -> None:
    _enable_simulated_cuda(monkeypatch)
    matrix = torch.empty(shape, dtype=torch.complex64, device="meta")
    with torch.no_grad():
        for driver in ("auto", "gram_eigh", "gram_eigh_fp64"):
            actual = _resolve_mps_factorization_driver(
                matrix, driver=driver, balanced=False
            )
            assert actual == (
                (driver, True)
                if eligible and driver == "gram_eigh_fp64"
                else ("gesvd", False)
            )


def test_capped_forward_driver_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FQ_MPS_SVD_DRIVER", raising=False)
    monkeypatch.delenv("FQ_MPS_AUTO", raising=False)
    monkeypatch.setattr(
        runtime_factorization, "cuda_stream_is_capturing", lambda _: False
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _: "NVIDIA A800-SXM4-80GB"
    )
    device = torch.device("cuda:0")

    def resolve(
        dtype: torch.dtype = torch.complex64,
        batch: int = 1,
        cap: int | None = 64,
        cutoff: float = 0.0,
        budget: float | None = None,
        policy: str = "unsupported",
        sweeps: bool = False,
        sectors: bool = False,
        dense: bool = False,
        layout: tuple[str, int, int] | None = None,
    ) -> str:
        return runtime_factorization._forward_svd_policy(
            device,
            dtype=dtype,
            batch_size=batch,
            max_bond=cap,
            cutoff=cutoff,
            global_error_budget=budget,
            truncation_gradient_policy=policy,
            canonical_sweeps=sweeps,
            parity_sectors=sectors,
            dense_center=dense,
            sweep_layout=layout,
        )[0]

    with torch.enable_grad():
        assert resolve() == "gesvd"
    with torch.inference_mode():
        assert resolve() == "gesvd"
    with torch.no_grad():
        assert resolve() == "auto"
        assert resolve(dtype=torch.complex128) == "gesvd"
        assert resolve(batch=2) == "gesvd"
        assert resolve(cap=None) == "gesvd"
        assert resolve(cap=32) == "gesvd"
        assert resolve(cutoff=1e-6) == "gesvd"
        assert resolve(budget=0.0) == "gesvd"
        assert resolve(policy="exact") == "gesvd"
        assert resolve(policy="approximate") == "gesvd"
        monkeypatch.setenv("FQ_MPS_AUTO", "0")
        assert resolve() == "gesvd"
        monkeypatch.delenv("FQ_MPS_AUTO")
        monkeypatch.setenv("FQ_MPS_SVD_DRIVER", "gesvdj")
        assert resolve() == "gesvdj"
        monkeypatch.delenv("FQ_MPS_SVD_DRIVER")
        assert resolve(cap=128, sweeps=True) == "gesvd"
        monkeypatch.setattr(
            torch.cuda, "get_device_name", lambda _: "NVIDIA A100-SXM4-40GB"
        )
        _enable_simulated_cuda(monkeypatch)
        for cap in (8, 16, 32, 64, 128, 256, 512):
            driver = resolve(cap=cap, sweeps=True)
            # The general auto driver rejects matrices smaller than 64.
            assert driver == ("gram_eigh_fp64" if cap < 32 else "auto")
            pair = torch.empty(
                (1, 2 * cap, 2 * cap), dtype=torch.complex64, device="meta"
            )
            assert _resolve_mps_factorization_driver(
                pair, driver=driver, balanced=False
            ) == ("gram_eigh_fp64", True)
            assert resolve(cap=cap) == "gesvd"
            assert resolve(cap=cap, sweeps=True, budget=1e-5) == "gesvd"
            assert resolve(cap=cap, sweeps=True, dtype=torch.complex128) == "gesvd"
            for batch in (2, 4):
                expected = "auto" if cap in (128, 256, 512) else "gesvd"
                assert resolve(cap=cap, sweeps=True, batch=batch) == expected
                assert resolve(cap=cap, batch=batch) == "gesvd"
                assert resolve(cap=cap, sweeps=True, batch=batch, budget=0.0) == "gesvd"
            assert resolve(cap=cap, sweeps=True, batch=3) == "gesvd"
            assert resolve(cap=cap, sweeps=True, cutoff=1e-6) == "gesvd"
        for ranks in (2, 4, 8):
            for sites in (24, 26, 32, 48, 64):
                layout = ("nccl", ranks, sites)
                assert resolve(cap=1024, sweeps=True, layout=layout) == "gram_eigh_fp64"
                assert resolve(cap=1024, layout=layout) == "gesvd"
                assert resolve(cap=1024, sweeps=True, layout=layout, batch=2) == "gesvd"
        for layout in (("gloo", 4, 24), ("nccl", 3, 24), ("nccl", 8, 23)):
            assert resolve(cap=1024, sweeps=True, layout=layout) == "gesvd"
        for cap, sites in ((96, 15), (320, 19), (640, 21), (768, 21), (1024, 23)):
            layout = ("nccl", 2, sites)
            expected = "auto" if cap <= 512 else "gram_eigh_fp64"
            assert resolve(cap=cap, sweeps=True, layout=layout) == expected
            assert (
                resolve(cap=cap, sweeps=True, layout=("nccl", 2, sites - 1)) == "gesvd"
            )
            assert resolve(cap=cap, sweeps=True, layout=("gloo", 2, sites)) == "gesvd"
            assert resolve(cap=cap, sweeps=True, layout=layout, budget=0.0) == "gesvd"
        for cap in (96, 160, 192):
            layout = ("nccl", 1, 48)
            assert resolve(cap=cap, sweeps=True, layout=layout) == "auto"
            assert resolve(cap=cap, sweeps=True, layout=("nccl", 1, 23)) == "gesvd"
            assert resolve(cap=cap, sweeps=True, layout=layout, budget=0.0) == "gesvd"
        assert resolve(cap=320, sweeps=True, layout=("nccl", 1, 48)) == "gesvd"
        layout = ("nccl", 2, 32)
        for cap in (96, 160, 192, 320, 384, 640, 768, 992):
            expected = "auto" if cap <= 512 else "gram_eigh_fp64"
            assert resolve(cap=cap, sweeps=True, layout=layout) == expected
            assert resolve(cap=cap, sweeps=True, layout=layout, batch=2) == "gesvd"
            assert resolve(cap=cap, sweeps=True, layout=layout, budget=0.0) == "gesvd"
            assert resolve(cap=cap, sweeps=True, layout=("gloo", 2, 32)) == "gesvd"
        for cap in (48, 97, 1056):
            assert resolve(cap=cap, sweeps=True, layout=layout) == "gesvd"
        dense = resolve(cap=1024, sweeps=True, dense=True)
        assert dense == "gram_eigh_fp64"
        center = torch.empty((1, 2048, 2048), dtype=torch.complex64, device="meta")
        assert _resolve_mps_factorization_driver(
            center, driver=dense, balanced=False
        ) == (dense, True)
        assert _resolve_mps_factorization_driver(
            center, driver="auto", balanced=False
        ) == ("gesvd", False)
        assert resolve(cap=1024, dense=True) == "gesvd"
        assert resolve(cap=1024, sweeps=True, dense=True, batch=2) == "gesvd"
        assert resolve(cap=1024, sweeps=True, dense=True, budget=0.0) == "gesvd"
        assert resolve(cap=1024, sweeps=True, dense=True, cutoff=1e-7) == "gesvd"
        assert resolve(cap=1024, sweeps=True, sectors=True) == "auto"
        assert resolve(cap=1024, sweeps=False, sectors=True) == "gesvd"
        assert resolve(cap=1024, sweeps=True, sectors=True, batch=2) == "gesvd"
        for cap in (4, 12, 24, 48, 96, 192, 1024):
            assert resolve(cap=cap, sweeps=True) == "gesvd"
        monkeypatch.setenv("FQ_MPS_SVD_DRIVER", "gesvd")
        assert resolve(cap=128, sweeps=True) == "gesvd"
        assert resolve(cap=16, sweeps=True) == "gesvd"
        monkeypatch.delenv("FQ_MPS_SVD_DRIVER")
        monkeypatch.setenv("FQ_MPS_AUTO", "0")
        assert resolve(cap=16, sweeps=True) == "gesvd"
        monkeypatch.delenv("FQ_MPS_AUTO")
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "NVIDIA A100")
        assert resolve() == "gesvd"
        monkeypatch.setattr(
            torch.cuda, "get_device_name", lambda _: "NVIDIA A800-SXM4-80GB"
        )
        monkeypatch.setattr(
            runtime_factorization, "cuda_stream_is_capturing", lambda _: True
        )
        assert resolve() == "gesvd"


@pytest.mark.parametrize(
    "dtype", [torch.complex64, torch.complex128, torch.float32, torch.float64]
)
@pytest.mark.parametrize("shape", [(1, 8, 12), (1, 12, 8)])
def test_fixed_gram_statistics_match_original_reductions(
    dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    matrix = torch.randn(
        *shape, generator=torch.Generator().manual_seed(89), dtype=dtype
    )
    stats: list[tuple[int, float | None, float]] = []
    _, spectrum, _ = _gram_eigh_projected_svd(
        matrix, use_fp64=True, rank_limit=3, statistics=stats
    )
    expected = mps_factorization._bucket_truncation(
        spectrum.unsqueeze(0), MPSConfig(max_bond=3)
    )
    assert stats == list(zip(*expected, strict=True))


@pytest.mark.parametrize("factor", [0, 1, 2])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_gram_statistics_do_not_leak_into_fallback(
    factor: int,
    invalid: float,
) -> None:
    factors = (
        torch.ones(1, 8, 3, dtype=torch.complex64),
        torch.ones(1, 8),
        torch.ones(1, 3, 8, dtype=torch.complex64),
    )
    value = factors[factor]
    value.reshape(-1)[0] = complex(0, invalid) if value.is_complex() else invalid
    stats: list[tuple[int, float | None, float]] = []
    assert not mps_factorization._checked_gram_statistics(factors, 3, stats)
    assert not stats


def test_gram_statistics_check_components_before_magnitude_overflow() -> None:
    large = torch.finfo(torch.float32).max
    left = torch.full((1, 4, 2), complex(large, large), dtype=torch.complex64)
    factors = (left, torch.ones(1, 4), left.mH)
    stats: list[tuple[int, float | None, float]] = []
    assert mps_factorization._checked_gram_statistics(factors, 2, stats)
    assert stats == [(2, 0.0, 2.0)]


def test_nonfinite_fixed_gram_recomputes_statistics_after_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_simulated_cuda(monkeypatch)
    matrix = (
        torch.diag(torch.arange(8, 0, -1, dtype=torch.float32))
        .to(torch.complex64)
        .unsqueeze(0)
    )
    eigh = torch.linalg.eigh

    def invalid_basis(gram: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values, vectors = eigh(gram)
        vectors[..., 0, -1] = complex(0, float("nan"))
        return values, vectors

    def fallback(
        source: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert kwargs["driver"] == "gesvd"
        return torch.linalg.svd(source, full_matrices=False)

    monkeypatch.setattr(torch.linalg, "eigh", invalid_basis)
    monkeypatch.setattr(mps_factorization, "_cuda_svd", fallback)
    mps_factorization.reset_mps_gram_eigh_stats()
    with torch.no_grad():
        _, _, info = _split_pair_matrix(
            matrix,
            left_dim=4,
            right_dim=4,
            config=MPSConfig(max_bond=4, svd_driver="gram_eigh_fp64"),
        )
    assert info["svd_driver"] == "gesvd"
    assert info["singular_value_gap"] == 1.0
    assert info["discarded_weight"] == 30.0
    assert mps_factorization.mps_gram_eigh_stats()["nonfinite_outputs"] == 1


@pytest.mark.parametrize("cap", [8, 16, 32, 64])
@torch.no_grad()
def test_small_sweep_projection_matches_direct_svd(
    monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    _enable_simulated_cuda(monkeypatch)
    monkeypatch.delenv("FQ_MPS_AUTO", raising=False)
    monkeypatch.delenv("FQ_MPS_SVD_DRIVER", raising=False)
    monkeypatch.setattr(
        runtime_factorization, "cuda_stream_is_capturing", lambda _: False
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _: "NVIDIA A100-SXM4-40GB"
    )
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu126")
    driver, paired = runtime_factorization._forward_svd_policy(
        torch.device("cuda:0"),
        dtype=torch.complex64,
        batch_size=1,
        max_bond=cap,
        cutoff=0.0,
        global_error_budget=None,
        truncation_gradient_policy="unsupported",
        canonical_sweeps=True,
    )
    assert paired == (cap in (32, 64))
    calls = []
    eigh = torch.linalg.eigh

    def observe(gram: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(tuple(gram.shape))
        return eigh(gram)

    monkeypatch.setattr(torch.linalg, "eigh", observe)
    generator = torch.Generator().manual_seed(54)
    matrix = torch.randn(
        1, 2 * cap, 2 * cap, generator=generator, dtype=torch.complex64
    )
    matrix /= matrix.norm()
    left, right, info = _split_pair_matrix(
        matrix,
        left_dim=cap,
        right_dim=cap,
        config=MPSConfig(max_bond=cap, svd_driver=driver, paired_eigh=paired),
    )
    assert info["svd_driver"] == "gram_eigh_fp64"
    assert calls == [(2 if paired else 1, 2 * cap, 2 * cap)]
    u, s, vh = torch.linalg.svd(matrix[0].to(torch.complex128), full_matrices=False)
    expected = (u[:, :cap] * s[:cap]) @ vh[:cap]
    actual = left.flatten(1, 2)[0] @ right.flatten(2)[0]
    torch.testing.assert_close(actual, expected.to(actual.dtype), atol=1e-6, rtol=1e-5)
    assert info["discarded_weight"] == pytest.approx(
        s[cap:].square().sum().item(), abs=1e-6
    )


@torch.no_grad()
def test_wide_complex_gram_isolates_samples_and_keeps_bucket_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_simulated_cuda(monkeypatch)
    original = torch.linalg.eigh
    calls = []

    def check_single(gram: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(tuple(gram.shape))
        assert gram.shape == (1, 256, 256)
        return original(gram)

    monkeypatch.setattr(torch.linalg, "eigh", check_single)
    generator = torch.Generator().manual_seed(407)
    matrix = torch.randn(2, 2, 256, 256, generator=generator, dtype=torch.complex64)
    matrix /= matrix.norm(dim=(-1, -2), keepdim=True)
    statistics = []
    left, singular, right = _gram_eigh_projected_svd(
        matrix, use_fp64=True, rank_limit=128, statistics=statistics
    )
    assert len(calls) == 4 and not statistics
    assert left.shape == (2, 2, 256, 128)
    assert singular.shape == (2, 2, 256)
    assert right.shape == (2, 2, 128, 256)
    error = (matrix - left @ right).abs().square().sum((-1, -2))
    torch.testing.assert_close(
        error, singular[..., 128:].square().sum(-1), atol=1e-6, rtol=1e-5
    )
