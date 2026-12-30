"""QR/SVD factorization and truncation numerics for MPS tensors."""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable

import torch

from ...errors import CapabilityError
from ..kernels.dispatch import _opt_in_environment_flag
from ._profiling import record_function
from .models import MPSConfig, MpsSplitInfo
from .qr_dispatch import _allow_pair_qr_recovery, _try_pair_qr
from .svd_dispatch import _bucket_projection, _svd_validator
from .svd_streams import _streamed_svd
from .training_policy import cuda_stream_is_capturing

_TRUNCATED_GRADIENT_REFUSAL = (
    "a truncated MPS bond split cannot supply an exact gradient: the split keeps "
    "the retained subspace fixed and differentiates U_r^H A with U_r held "
    "constant, so the derivative of the forward map is missing the term by which "
    "that subspace responds to the input. The recorded gradient is not a "
    "derivative of the computation that ran. Reduce the truncation (raise "
    "max_bond or lower cutoff) so the split keeps the full rank, or authorize that "
    "approximate gradient explicitly with truncated_gradient='projected_stop_subspace' "
    "and read gradient_exactness from the state summary."
)


class _FrozenSubspaceProjection(torch.autograd.Function):
    """Return the frozen-subspace projection and refuse to differentiate it.

    The forward is the arithmetic the truncated split already performs. The
    backward is where the answer would be wrong, so the refusal lives there: a
    caller who only needs a forward value keeps working, and one who asks for a
    derivative is told the rule is not exact instead of being handed a number
    that is not one.
    """

    @staticmethod
    def forward(
        ctx: object, retained_u: torch.Tensor, matrix: torch.Tensor
    ) -> torch.Tensor:
        return torch.matmul(torch.conj(retained_u).transpose(-2, -1), matrix)

    @staticmethod
    def backward(ctx: object, grad_output: torch.Tensor) -> tuple[None, None]:
        raise CapabilityError(_TRUNCATED_GRADIENT_REFUSAL)


def _project_through_frozen_subspace(
    retained_u: torch.Tensor,
    matrix: torch.Tensor,
    *,
    config: MPSConfig,
) -> torch.Tensor:
    """Apply the retained-subspace projection under the configured policy."""

    if config.truncated_gradient == "projected_stop_subspace":
        return torch.matmul(torch.conj(retained_u).transpose(-2, -1), matrix)
    # Annotating the binding rather than calling ``.apply`` directly keeps this
    # typed against torch builds whose stubs leave ``Function.apply`` untyped.
    apply: Callable[[torch.Tensor, torch.Tensor], object] = (
        _FrozenSubspaceProjection.apply
    )
    projected = apply(retained_u, matrix)
    if not isinstance(projected, torch.Tensor):
        raise TypeError("truncated-gradient projection must return a tensor")
    return projected


_DENSE_Z_SUM_WEIGHT_CACHE: dict[
    tuple[int, tuple[int, ...], str, torch.dtype], torch.Tensor
] = {}
_SVD_FALLBACK_STATS = {
    "requested_driver_failures": 0,
    "gesvd_driver_fallbacks": 0,
    "isolated_gesvd_retries": 0,
    "isolated_gesvd_matrices": 0,
    "nonfinite_svd_outputs": 0,
}
_GRAM_EIGH_STATS = {
    "selected": 0,
    "selected_fp64": 0,
    "fp64_retries": 0,
    "fallbacks": 0,
    "ineligible_requests": 0,
    "nonfinite_outputs": 0,
}
_GRAM_EIGH_DRIVERS = frozenset({"gram_eigh", "gram_eigh_fp64"})
_AUTO_GRAM_SVD_MIN_DIM = 64
_AUTO_GRAM_SVD_MAX_DIM = 1024
_AUTO_GRAM_SVD_MAX_GRAM_ELEMENTS = 8_000_000
_EXPLICIT_FP64_MAX_DIM = 8192


def _z_sum_dense_weights(
    n_wires: int,
    wires: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (int(n_wires), tuple(int(wire) for wire in wires), str(device), dtype)
    cached = _DENSE_Z_SUM_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    indices = torch.arange(2 ** int(n_wires), device=device)
    weights = torch.zeros(2 ** int(n_wires), device=device, dtype=dtype)
    for wire in wires:
        bits = (indices >> (int(n_wires) - 1 - int(wire))) & 1
        weights = weights + (1 - 2 * bits.to(dtype))
    _DENSE_Z_SUM_WEIGHT_CACHE[key] = weights
    return weights


def _cuda_svd(
    matrix: torch.Tensor,
    *,
    driver: str | None,
    validate: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the requested CUDA SVD driver with a correctness-preserving fallback."""
    if driver == "auto":
        driver = "gesvd"
    if driver in _GRAM_EIGH_DRIVERS:
        raise ValueError(
            "Gram-eigh is a projected MPS factorization driver, not a general "
            "thin-SVD driver"
        )
    is_cuda = _is_cuda_tensor(matrix)
    requested = driver if is_cuda else None

    try:
        return _checked_svd(matrix, driver=requested, validate=validate)
    except RuntimeError as requested_error:
        _SVD_FALLBACK_STATS["requested_driver_failures"] += 1
        if not is_cuda:
            raise
        if requested not in (None, "gesvd"):
            try:
                result = _checked_svd(matrix, driver="gesvd", validate=validate)
                _SVD_FALLBACK_STATS["gesvd_driver_fallbacks"] += 1
                return result
            except RuntimeError:
                pass
        if matrix.ndim <= 2:
            raise requested_error
        flattened = matrix.reshape(-1, matrix.shape[-2], matrix.shape[-1])
        outputs = []
        try:
            for item in flattened:
                outputs.append(_checked_svd(item, driver="gesvd"))
        except RuntimeError as isolated_error:
            raise RuntimeError(
                "MPS strict SVD failed for batched and isolated CUDA gesvd; "
                f"batch_shape={tuple(matrix.shape[:-2])}, "
                f"matrix_shape={tuple(matrix.shape[-2:])}"
            ) from isolated_error
        _SVD_FALLBACK_STATS["isolated_gesvd_retries"] += 1
        _SVD_FALLBACK_STATS["isolated_gesvd_matrices"] += len(outputs)
        u, singular, vh = zip(*outputs, strict=True)
        batch_shape = matrix.shape[:-2]
        return (
            torch.stack(u).reshape(*batch_shape, *u[0].shape),
            torch.stack(singular).reshape(*batch_shape, *singular[0].shape),
            torch.stack(vh).reshape(*batch_shape, *vh[0].shape),
        )


def _check_cpu_svd_norm(
    matrix: torch.Tensor, u: torch.Tensor, singular: torch.Tensor, vh: torch.Tensor
) -> None:
    """Retry large complex CPU splits whose finite spectrum lost norm.

    A reduced SVD still contains the entire spectrum. Check before any
    truncation or reporting. The usual finite checks handle nonfinite output.
    """
    expected = torch.linalg.vector_norm(
        torch.view_as_real(matrix.resolve_conj()), dim=(-3, -2, -1), dtype=torch.float64
    )
    actual = torch.linalg.vector_norm(singular, dim=-1, dtype=torch.float64)
    bad = (
        torch.isfinite(expected)
        & torch.isfinite(actual)
        & ~torch.isclose(expected, actual, rtol=1e-4, atol=0.0)
    )
    if not bool(bad.any()):
        return
    failed = matrix[bad].to(torch.complex128)
    if matrix.dtype == torch.complex128:
        # Already at full precision. Change the reduction order instead.
        v, values, uh = torch.linalg.svd(failed.mH.contiguous(), full_matrices=False)
        left, right = uh.mH, v.mH
    else:
        left, values, right = torch.linalg.svd(failed, full_matrices=False)
    residual = (left * values.unsqueeze(-2)) @ right - failed
    error = torch.linalg.vector_norm(residual, dim=(-2, -1))
    scale = torch.linalg.vector_norm(failed, dim=(-2, -1))
    if not bool((error <= 1e-10 * scale).all()):
        raise RuntimeError("MPS CPU SVD failed reconstruction after complex128 retry")
    u[bad] = left.to(u.dtype)
    singular[bad] = values.to(singular.dtype)
    vh[bad] = right.to(vh.dtype)


def _checked_svd(
    matrix: torch.Tensor,
    *,
    driver: str | None,
    validate: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    factors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = _streamed_svd(
        matrix, driver
    )
    if factors is None:
        try:
            factors = torch.linalg.svd(matrix, full_matrices=False, driver=driver)
        except RuntimeError as error:
            if (
                matrix.device.type != "cpu"
                or driver is not None
                or not _is_linalg_error(error)
                or not bool(torch.isfinite(matrix).all())
            ):
                raise
            # CPU LAPACK can fail to converge on a nearly degenerate bond.
            # Factor the adjoint once and restore the original thin shapes.
            v, singular, uh = torch.linalg.svd(
                matrix.mH.contiguous(), full_matrices=False
            )
            factors = (uh.mH, singular, v.mH)
    u, singular, vh = factors
    if (
        matrix.device.type == "cpu"
        and driver is None
        and matrix.dtype in (torch.complex64, torch.complex128)
        and not torch.is_grad_enabled()
        and singular.shape[-1] >= 128
    ):
        _check_cpu_svd_norm(matrix, u, singular, vh)
    result = (u, singular, vh)
    if validate is not None:
        finite = validate(u, singular, vh)
    elif matrix.is_cuda:
        # Queue the checks together and read one flag instead of three.
        finite = bool(
            torch.isfinite(u).all()
            & torch.isfinite(singular).all()
            & torch.isfinite(vh).all()
        )
    else:
        finite = all(bool(torch.isfinite(value).all()) for value in result)
    if finite:
        return result
    _SVD_FALLBACK_STATS["nonfinite_svd_outputs"] += 1
    # PyTorch exposes this class at runtime but omits its typed export.
    error_type: object = getattr(torch.linalg, "LinAlgError")
    if not isinstance(error_type, type) or not issubclass(error_type, RuntimeError):
        raise TypeError("torch.linalg.LinAlgError must be a RuntimeError subclass")
    raise error_type("MPS SVD returned non-finite factors")


def _is_cuda_tensor(matrix: torch.Tensor) -> bool:
    return bool(matrix.is_cuda)


def reset_mps_svd_fallback_stats() -> None:
    for key in _SVD_FALLBACK_STATS:
        _SVD_FALLBACK_STATS[key] = 0


def mps_svd_fallback_stats() -> dict[str, int]:
    return dict(_SVD_FALLBACK_STATS)


def reset_mps_gram_eigh_stats() -> None:
    for key in _GRAM_EIGH_STATS:
        _GRAM_EIGH_STATS[key] = 0


def mps_gram_eigh_stats() -> dict[str, int]:
    return dict(_GRAM_EIGH_STATS)


def _all_tensors_finite(values: tuple[torch.Tensor, ...]) -> bool:
    finite = torch.isfinite(values[0]).all()
    for value in values[1:]:
        finite = finite & torch.isfinite(value).all()
    return bool(finite)


def _is_linalg_error(error: RuntimeError) -> bool:
    error_type: object = getattr(torch.linalg, "LinAlgError", None)
    return (
        isinstance(error_type, type)
        and issubclass(error_type, RuntimeError)
        and isinstance(error, error_type)
    )


def _auto_cuda_factorization_driver(matrix: torch.Tensor) -> str:
    rows = int(matrix.shape[-2])
    columns = int(matrix.shape[-1])
    minor_dim = min(rows, columns)
    if not (_AUTO_GRAM_SVD_MIN_DIM <= minor_dim <= _AUTO_GRAM_SVD_MAX_DIM):
        return "gesvd"
    batch_items = int(matrix.numel()) // max(rows * columns, 1)
    if batch_items * minor_dim * minor_dim > _AUTO_GRAM_SVD_MAX_GRAM_ELEMENTS:
        return "gesvd"
    return "gram_eigh_fp64"


def _gram_eigh_eligible(matrix: torch.Tensor, *, explicit_fp64: bool = False) -> bool:
    if (
        not _is_cuda_tensor(matrix)
        or matrix.requires_grad
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or torch.compiler.is_compiling()
        or torch._C._are_functorch_transforms_active()
        or matrix.ndim < 2
        or matrix.dtype
        not in (torch.complex64, torch.complex128, torch.float32, torch.float64)
    ):
        return False
    if cuda_stream_is_capturing(matrix.device):
        return False
    rows = int(matrix.shape[-2])
    columns = int(matrix.shape[-1])
    if rows < 1 or columns < 1:
        return False
    minor_dim = min(rows, columns)
    batch_items = int(matrix.numel()) // (rows * columns)
    # Expand only the explicitly requested singleton path. Keep the budget
    # for automatic routing and batches independent of the large-window tests.
    if (
        explicit_fp64
        and batch_items == 1
        and max(rows, columns) <= _EXPLICIT_FP64_MAX_DIM
    ):
        return True
    return batch_items * minor_dim * minor_dim <= _AUTO_GRAM_SVD_MAX_GRAM_ELEMENTS


def _resolve_mps_factorization_driver(
    matrix: torch.Tensor,
    *,
    driver: str | None,
    balanced: bool,
) -> tuple[str | None, bool]:
    """Resolve auto routing and fail closed to the standard CUDA SVD driver."""
    resolved = driver
    automatic = resolved == "auto"
    if automatic:
        resolved = (
            _auto_cuda_factorization_driver(matrix)
            if _is_cuda_tensor(matrix)
            else "gesvd"
        )
    if resolved not in _GRAM_EIGH_DRIVERS:
        return resolved, False
    if _gram_eigh_eligible(matrix, explicit_fp64=driver == "gram_eigh_fp64"):
        return resolved, True
    if not automatic or _is_cuda_tensor(matrix):
        _GRAM_EIGH_STATS["ineligible_requests"] += 1
    return "gesvd", False


def _checked_gram_statistics(
    factors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    rank: int,
    statistics: list[tuple[int, float | None, float]],
) -> bool:
    """Check a single capped split and read its diagnostics in one transfer."""
    spectrum = factors[1]
    gap = (spectrum[0, rank - 1] - spectrum[0, rank]).abs()
    error = spectrum[:, rank:].square().sum(dim=-1)[0]
    # aminmax propagates NaNs and exposes either sign of infinity. Check
    # real and imaginary components directly to avoid magnitude overflow.
    bounds: list[torch.Tensor] = []
    for value in factors:
        # Thin SVD outputs are usually column-major. The extrema used
        # here test only finiteness, independent of order and conjugation.
        if value.is_complex():
            if value.is_conj():
                value = value.conj()
            if value.stride(-2) == 1:
                value = value.transpose(-2, -1)
            value = torch.view_as_real(value)
        bounds.extend(torch.aminmax(value))
    gap_value, error_value, *limits = torch.stack((gap, error, *bounds)).tolist()
    if not all(math.isfinite(limit) for limit in limits):
        return False
    statistics.append((rank, gap_value, error_value))
    return True


def _gram_eigh_projected_svd(
    matrix: torch.Tensor,
    *,
    use_fp64: bool = False,
    rank_limit: int | None = None,
    statistics: list[tuple[int, float | None, float]] | None = None,
    paired_eigh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return an orthonormal left basis, spectrum, and projected right factor.

    The returned factorization satisfies ``left @ right = left @ left^H @ A``
    and ``right = left^H @ A``. It is a rank-projected factorization rather
    than a general thin SVD: the right factor is not orthonormal and its rows
    equal the retained singular values times a right singular basis.
    """
    # Wide, nearly rank-deficient complex CUDA batches can return finite
    # but non-orthogonal bases for later samples. Isolate each projection
    # before promotion to bound workspace. The caller reduces the complete
    # spectra across samples, so no single-sample statistics are appended.
    if (
        use_fp64
        and matrix.is_complex()
        and matrix.ndim >= 3
        and min(matrix.shape[-2:]) >= 256
        and math.prod(matrix.shape[:-2]) > 1
        and _is_cuda_tensor(matrix)
    ):
        batch = matrix.shape[:-2]
        parts = [
            _gram_eigh_projected_svd(
                item.unsqueeze(0), use_fp64=True, rank_limit=rank_limit
            )
            for item in matrix.flatten(0, -3).unbind()
        ]

        def restore(index: int) -> torch.Tensor:
            values = torch.cat([part[index] for part in parts])
            return values.reshape(*batch, *values.shape[1:])

        return restore(0), restore(1), restore(2)

    output_dtype = matrix.dtype
    work = matrix
    if use_fp64 and output_dtype in (torch.complex64, torch.float32):
        work = matrix.to(torch.complex128 if matrix.is_complex() else torch.float64)
    rows = int(work.shape[-2])
    columns = int(work.shape[-1])
    full_rank = min(rows, columns)
    factor_rank = full_rank
    if rank_limit is not None:
        requested = int(rank_limit)
        if requested < 1 or requested > full_rank:
            raise ValueError(
                "MPS Gram-eigh rank_limit must be between 1 and "
                f"{full_rank}, got {requested}"
            )
        factor_rank = requested

    if rows <= columns:
        gram = torch.matmul(work, work.conj().transpose(-2, -1))
        # Recast after the solver to keep its workspace disjoint from
        # the 64 MiB promoted center matrix.
        recast = work is not matrix and work.shape == (1, 2048, 2048)
        if recast:
            work = matrix
        try:
            if paired_eigh and use_fp64 and gram.shape in ((1, 64, 64), (1, 128, 128)):
                # A broadcast view selects the measured batched solver without
                # copying the input. Only the first eigensystem is consumed.
                values, bases = torch.linalg.eigh(gram.expand(2, -1, -1))
                eigenvalues, vectors = values[:1], bases[:1]
            else:
                eigenvalues, vectors = torch.linalg.eigh(gram)
        except RuntimeError as error:
            if (
                not use_fp64
                and output_dtype in (torch.complex64, torch.float32)
                and _is_linalg_error(error)
            ):
                _GRAM_EIGH_STATS["fp64_retries"] += 1
                return _gram_eigh_projected_svd(
                    matrix,
                    use_fp64=True,
                    rank_limit=rank_limit,
                )
            raise
        del gram
        eigenvalues = torch.flip(eigenvalues, dims=(-1,)).real
        left = torch.flip(vectors[..., -factor_rank:], dims=(-1,))
        del vectors
        if recast:
            work = matrix.to(left.dtype)
        singular = torch.sqrt(torch.clamp(eigenvalues, min=0.0))
    else:
        gram = torch.matmul(work.conj().transpose(-2, -1), work)
        try:
            eigenvalues, vectors = torch.linalg.eigh(gram)
        except RuntimeError as error:
            if (
                not use_fp64
                and output_dtype in (torch.complex64, torch.float32)
                and _is_linalg_error(error)
            ):
                _GRAM_EIGH_STATS["fp64_retries"] += 1
                return _gram_eigh_projected_svd(
                    matrix,
                    use_fp64=True,
                    rank_limit=rank_limit,
                )
            raise
        del gram
        eigenvalues = torch.flip(eigenvalues, dims=(-1,)).real
        singular = torch.sqrt(torch.clamp(eigenvalues, min=0.0))
        retained_vectors = torch.flip(vectors[..., -factor_rank:], dims=(-1,))
        del vectors
        projected = torch.matmul(work, retained_vectors)
        left, _ = torch.linalg.qr(projected, mode="reduced")
    right = torch.matmul(left.conj().transpose(-2, -1), work)

    singular_dtype = (
        torch.float32
        if output_dtype in (torch.complex64, torch.float32)
        else (
            torch.float64
            if output_dtype in (torch.complex128, torch.float64)
            else output_dtype
        )
    )
    result = (
        left.to(output_dtype),
        singular.to(singular_dtype),
        right.to(output_dtype),
    )
    if (
        statistics is not None
        and use_fp64
        and factor_rank < full_rank
        and matrix.ndim == 3
        and matrix.shape[0] == 1
    ):
        if _checked_gram_statistics(result, factor_rank, statistics):
            return result
    elif _all_tensors_finite(result):
        return result
    if not use_fp64 and output_dtype in (torch.complex64, torch.float32):
        _GRAM_EIGH_STATS["fp64_retries"] += 1
        return _gram_eigh_projected_svd(
            matrix,
            use_fp64=True,
            rank_limit=rank_limit,
        )
    _GRAM_EIGH_STATS["nonfinite_outputs"] += 1
    error_type: object = getattr(torch.linalg, "LinAlgError")
    if not isinstance(error_type, type) or not issubclass(error_type, RuntimeError):
        raise TypeError("torch.linalg.LinAlgError must be a RuntimeError subclass")
    raise error_type("MPS Gram-eigh factorization returned non-finite factors")


def _single_split_validator(
    matrix: torch.Tensor,
    config: MPSConfig,
    statistics: list[tuple[int, float | None, float]],
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool] | None:
    """Read factor validity, the gap and discarded weight in one transfer."""
    custom = _svd_validator(matrix, config, statistics)
    if custom is not None:
        return custom
    if (
        matrix.ndim != 3
        or matrix.shape[0] != 1
        or matrix.device.type not in ("cpu", "cuda")
        or matrix.dtype
        not in (torch.complex64, torch.complex128, torch.float32, torch.float64)
        or config.cutoff != 0
    ):
        return None
    rank = _projected_rank_limit(min(matrix.shape[-2:]), config=config)
    if rank is None:
        return None

    def validate(u: torch.Tensor, singular: torch.Tensor, vh: torch.Tensor) -> bool:
        return _checked_gram_statistics((u, singular, vh), rank, statistics)

    return validate


def _projected_rank_limit(full_rank: int, *, config: MPSConfig) -> int | None:
    # The cutoff can only lower the retained rank. Keep the complete spectrum
    # for rank selection, the boundary gap and discarded weight.
    if config.max_bond is None:
        return None
    requested = int(config.max_bond)
    if 1 <= requested < full_rank:
        return requested
    return None


def _recover_cpu_qr(
    matrix: torch.Tensor, q: torch.Tensor, r: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retry only failed complex64 CPU factorizations, preserving healthy gauges."""
    # Nonfinite components propagate through addition. An overflowing sum
    # of finite entries is only a reason to inspect the individual factors.
    if cmath.isfinite(q.sum().item()) and cmath.isfinite(r.sum().item()):
        return q, r
    bad = ~(torch.isfinite(q).all(dim=(-2, -1)) & torch.isfinite(r).all(dim=(-2, -1)))
    if not bool(bad.any()):
        return q, r
    failed = matrix[bad]
    if not bool(torch.isfinite(failed).all()):
        raise RuntimeError("MPS CPU QR received non-finite input")
    wide_q, wide_r = torch.linalg.qr(failed.to(torch.complex128), mode="reduced")
    new_q, new_r = wide_q.to(matrix.dtype), wide_r.to(matrix.dtype)
    if not bool(torch.isfinite(new_q).all() & torch.isfinite(new_r).all()):
        raise RuntimeError(
            "MPS CPU QR returned non-finite factors after complex128 retry"
        )
    q[bad] = new_q
    r[bad] = new_r
    return q, r


def _pair_qr(
    matrix: torch.Tensor, *, allow_triton: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover nonfinite QR factors in exact two-site splits."""
    if allow_triton:
        factors = _try_pair_qr(matrix)
        if factors is not None:
            return factors
    # Keep the single-matrix CUDA path free of device synchronization.
    if (
        not _is_cuda_tensor(matrix)
        or matrix.dtype != torch.complex64
        or matrix.numel() <= matrix.shape[-2] * matrix.shape[-1]
    ):
        q, r = torch.linalg.qr(matrix, mode="reduced")
        # The eager recovery check reads host scalars. Keep transformed
        # and compiled execution on the original tensor-only QR path.
        if (
            matrix.device.type == "cpu"
            and matrix.dtype == torch.complex64
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
        ):
            return _recover_cpu_qr(matrix, q, r)
        return q, r

    # Reading a device flag is illegal while capturing a CUDA graph.
    capturing = cuda_stream_is_capturing(matrix.device)
    if not capturing:
        # For a few small matrices, isolated QR avoids the unstable batched
        # solver and usually costs less than a failed launch followed by retry.
        rows, cols = matrix.shape[-2:]
        if matrix.numel() <= 4 * rows * cols and 16 <= min(rows, cols) <= 64:
            pairs = [
                torch.linalg.qr(item, mode="reduced")
                for item in matrix.reshape(-1, rows, cols)
            ]
            qs, rs = zip(*pairs, strict=True)
            q = torch.stack(qs).reshape(*matrix.shape[:-2], rows, min(rows, cols))
            r = torch.stack(rs).reshape(*matrix.shape[:-2], min(rows, cols), cols)
        else:
            q, r = torch.linalg.qr(matrix, mode="reduced")
        if bool(torch.isfinite(q).all() & torch.isfinite(r).all()):
            return q, r
        if not allow_triton and _allow_pair_qr_recovery():
            factors = _try_pair_qr(matrix)
            if factors is not None:
                triton_q, triton_r = factors
                if bool(
                    torch.isfinite(triton_q).all() & torch.isfinite(triton_r).all()
                ):
                    return triton_q, triton_r

    # Rank-deficient batches can produce NaNs even for finite complex64 inputs.
    # Keep reduced QR, the original rank, and the caller's storage precision.
    wide_q, wide_r = torch.linalg.qr(matrix.to(torch.complex128), mode="reduced")
    q, r = wide_q.to(matrix.dtype), wide_r.to(matrix.dtype)
    if not capturing and not bool(torch.isfinite(q).all() & torch.isfinite(r).all()):
        raise RuntimeError(
            "MPS batched QR returned non-finite factors after complex128 retry"
        )
    return q, r


def _balanced_forward(config: MPSConfig) -> bool:
    """Select the same gauge for every split, including full-rank ones."""
    return (
        not torch.is_grad_enabled()
        and config.max_bond is not None
        and config.cutoff == 0
        and _opt_in_environment_flag("FQ_MPS_BALANCED_SVD")
        and not _opt_in_environment_flag("FQ_MPS_FIXED_RANK_QR")
    )


def _balanced_factors(
    u: torch.Tensor, singular: torch.Tensor, vh: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # An exact QR or one-sided SVD changes the metric of a subsequent
    # local truncation. Use the same gauge even before the cap is reached.
    scale = singular[..., :rank].sqrt()
    return u[..., :rank] * scale.unsqueeze(-2), scale.unsqueeze(-1) * vh[..., :rank, :]


def _balanced_projected_factors(
    u: torch.Tensor,
    singular: torch.Tensor,
    projected: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balance projected Gram factors without materializing right singular vectors."""
    retained_singular = singular[..., :rank]
    scale = retained_singular.sqrt()
    positive = retained_singular > 0
    denominator = torch.where(positive, scale, torch.ones_like(scale))
    left = u[..., :rank] * scale.unsqueeze(-2)
    right = torch.where(
        positive.unsqueeze(-1),
        projected[..., :rank, :] / denominator.unsqueeze(-1),
        torch.zeros_like(projected[..., :rank, :]),
    )
    return left, right


def _split_pair_matrix(
    matrix: torch.Tensor,
    *,
    left_dim: int,
    right_dim: int,
    config: MPSConfig,
    allow_triton_qr: bool = False,
    balanced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]:
    """Split a two-site MPS matrix with an AD-friendly exact path."""

    full_rank = min(int(matrix.shape[-2]), int(matrix.shape[-1]))
    exact_split = config.cutoff <= 0 and (
        config.max_bond is None or int(config.max_bond) >= full_rank
    )
    balanced = balanced and not matrix.requires_grad and config.cutoff == 0
    if exact_split and not balanced:
        with record_function("flagquantum::mps::qr"):
            if matrix.requires_grad:
                return _split_pair_matrix_exact_autograd(
                    matrix,
                    left_dim=left_dim,
                    right_dim=right_dim,
                    full_rank=full_rank,
                )
            q, r = _pair_qr(matrix, allow_triton=allow_triton_qr)
            rank = int(q.shape[-1])
            return (
                q.reshape(matrix.shape[0], left_dim, 2, rank),
                r.reshape(matrix.shape[0], rank, 2, right_dim),
                {
                    "method": "qr",
                    "rank": full_rank,
                    "original_rank": full_rank,
                    "discarded_weight": 0.0,
                },
            )

    resolved_driver, use_gram = _resolve_mps_factorization_driver(
        matrix,
        driver=config.svd_driver,
        balanced=balanced,
    )
    statistics: list[tuple[int, float | None, float]] = []
    batched_vh: torch.Tensor | None = None
    projected_right: torch.Tensor | None = None
    with record_function("flagquantum::mps::svd"):
        if use_gram and resolved_driver in _GRAM_EIGH_DRIVERS:
            try:
                batched_u, batched_s, projected_right = _gram_eigh_projected_svd(
                    matrix,
                    use_fp64=resolved_driver == "gram_eigh_fp64",
                    rank_limit=_projected_rank_limit(full_rank, config=config),
                    # A positive cutoff can reduce the rank below the cap.
                    statistics=statistics if config.cutoff == 0 else None,
                    paired_eigh=config.paired_eigh,
                )
                _GRAM_EIGH_STATS["selected"] += 1
                if resolved_driver == "gram_eigh_fp64":
                    _GRAM_EIGH_STATS["selected_fp64"] += 1
            except RuntimeError:
                _GRAM_EIGH_STATS["fallbacks"] += 1
                resolved_driver = "gesvd"
                use_gram = False
        if not use_gram:
            # Gradients flow through the projection below, never through
            # this choice of singular vectors.
            batched_u, batched_s, batched_vh = _cuda_svd(
                matrix.detach() if matrix.requires_grad else matrix,
                driver=resolved_driver,
                validate=_single_split_validator(matrix, config, statistics),
            )
    original_rank = int(batched_s.shape[-1])
    if statistics:
        rank, singular_value_gap, step_error = statistics[0]
    else:
        ranks, gaps, errors = _bucket_truncation(
            batched_s.detach().unsqueeze(0), config
        )
        rank, singular_value_gap, step_error = ranks[0], gaps[0], errors[0]
    retained = batched_u[:, :, :rank]
    if matrix.requires_grad:
        # Freeze the phase-dependent singular vectors under the existing policy.
        retained = retained.detach()
        right = _project_through_frozen_subspace(retained, matrix, config=config)
    elif balanced:
        if projected_right is not None:
            retained, right = _balanced_projected_factors(
                batched_u,
                batched_s,
                projected_right,
                rank,
            )
        else:
            assert batched_vh is not None
            retained, right = _balanced_factors(batched_u, batched_s, batched_vh, rank)
    elif projected_right is not None:
        right = projected_right[:, :rank, :]
    else:
        assert batched_vh is not None
        right = batched_s[:, :rank, None] * batched_vh[:, :rank, :]
    info: MpsSplitInfo = {
        "method": "svd",
        "rank": int(rank),
        "original_rank": original_rank,
        "discarded_weight": float(step_error),
        "gradient_method": (
            "projected_stop_subspace" if matrix.requires_grad else "none"
        ),
    }
    if resolved_driver is not None:
        info["svd_driver"] = resolved_driver
    if singular_value_gap is not None:
        info["singular_value_gap"] = float(singular_value_gap)
    return (
        retained.contiguous().reshape(matrix.shape[0], left_dim, 2, rank),
        right.contiguous().reshape(matrix.shape[0], rank, 2, right_dim),
        info,
    )


def _bucket_truncation(
    spectra: torch.Tensor, config: MPSConfig
) -> tuple[list[int], list[float | None], list[float]]:
    """Reduce [bond, sample, value] to one rank and error bound per bond."""
    bonds, _, width = spectra.shape
    limit = width if config.max_bond is None else min(width, int(config.max_bond))
    if config.cutoff > 0:
        counts = (spectra > config.cutoff).sum(dim=-1).amax(dim=1)
        ranks: list[int] = counts.clamp(min=1, max=limit).tolist()
    else:
        ranks = [limit] * bonds
    if min(ranks) == width:
        return ranks, [None] * bonds, [0.0] * bonds
    if min(ranks) == max(ranks):
        rank = ranks[0]
        gap = (spectra[:, :, rank - 1] - spectra[:, :, rank]).abs().amin(dim=1)
        error = spectra[:, :, rank:].square().sum(dim=-1).amax(dim=1)
        gaps_uniform, errors_uniform = torch.stack((gap, error)).tolist()
        return ranks, gaps_uniform, errors_uniform
    # Keep the original tail reduction for each rank and transfer diagnostics once.
    diagnostics = []
    for item, rank in enumerate(ranks):
        if rank < width:
            values = spectra[item]
            gap = (values[:, rank - 1] - values[:, rank]).abs().amin()
            error = values[:, rank:].square().sum(dim=-1).amax()
            diagnostics.append(torch.stack((gap, error)))
    pairs = iter(torch.stack(diagnostics).tolist())
    gaps: list[float | None] = []
    errors: list[float] = []
    for rank in ranks:
        gap_value, error_value = next(pairs) if rank < width else (None, 0.0)
        gaps.append(gap_value)
        errors.append(error_value)
    return ranks, gaps, errors


def _split_pair_matrix_bucket(
    matrices: torch.Tensor,
    *,
    left_dim: int,
    right_dim: int,
    config: MPSConfig,
    svd_driver: str | None = None,
    allow_triton_qr: bool = False,
    balanced: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor, MpsSplitInfo], ...]:
    """Split independent equal-shape pairs with one batched QR/SVD launch.

    The leading dimension identifies independent brickwork bonds and the next
    dimension is the circuit batch. Outputs remain per bond because cutoff
    policies may choose different retained ranks.
    """

    if matrices.ndim != 4 or int(matrices.shape[0]) < 1:
        raise ValueError(
            "factorization bucket must have shape [bonds,batch,rows,columns]"
        )
    if (
        matrices.requires_grad
        and config.cutoff <= 0
        and (
            config.max_bond is None
            or int(config.max_bond)
            >= min(int(matrices.shape[-2]), int(matrices.shape[-1]))
        )
    ):
        return tuple(
            _split_pair_matrix(
                matrix,
                left_dim=left_dim,
                right_dim=right_dim,
                config=config,
            )
            for matrix in matrices
        )

    full_rank = min(int(matrices.shape[-2]), int(matrices.shape[-1]))
    exact_split = config.cutoff <= 0 and (
        config.max_bond is None or int(config.max_bond) >= full_rank
    )
    balanced = balanced and not matrices.requires_grad and config.cutoff == 0
    if exact_split and not balanced:
        with record_function("flagquantum::mps::batched_qr"):
            q, r = _pair_qr(matrices, allow_triton=allow_triton_qr)
        rank = int(q.shape[-1])
        return tuple(
            (
                q[index].reshape(q.shape[1], left_dim, 2, rank),
                r[index].reshape(r.shape[1], rank, 2, right_dim),
                {
                    "method": "qr",
                    "rank": rank,
                    "original_rank": full_rank,
                    "discarded_weight": 0.0,
                },
            )
            for index in range(int(matrices.shape[0]))
        )

    resolved_driver, use_gram = _resolve_mps_factorization_driver(
        matrices,
        driver=(svd_driver or config.svd_driver),
        balanced=balanced,
    )
    statistics: list[tuple[int, float | None, float]] = []
    projected_right: torch.Tensor | None = None
    vh: torch.Tensor | None = None
    with record_function("flagquantum::mps::batched_svd"):
        # The split freezes U and differentiates its projection of the
        # original matrices below. Keep the solver out of the autograd graph.
        if use_gram and resolved_driver in _GRAM_EIGH_DRIVERS:
            try:
                u, s, projected_right = _gram_eigh_projected_svd(
                    matrices,
                    use_fp64=resolved_driver == "gram_eigh_fp64",
                    rank_limit=_projected_rank_limit(full_rank, config=config),
                )
                _GRAM_EIGH_STATS["selected"] += 1
                if resolved_driver == "gram_eigh_fp64":
                    _GRAM_EIGH_STATS["selected_fp64"] += 1
            except RuntimeError:
                _GRAM_EIGH_STATS["fallbacks"] += 1
                resolved_driver = "gesvd"
                use_gram = False
        if not use_gram:
            u, s, vh = _cuda_svd(
                matrices.detach(),
                driver=resolved_driver,
                validate=_svd_validator(matrices, config, statistics),
            )
    if not statistics:
        ranks, gaps, errors = _bucket_truncation(s.detach(), config)
        statistics = list(zip(ranks, gaps, errors, strict=True))
    balanced_pair = None
    if balanced:
        if projected_right is not None:
            balanced_pair = _balanced_projected_factors(
                u,
                s,
                projected_right,
                statistics[0][0],
            )
        else:
            assert vh is not None
            balanced_pair = _balanced_factors(u, s, vh, statistics[0][0])
    projections = _bucket_projection(u, matrices, config, statistics)
    outputs: list[tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]] = []
    for item, (rank, singular_value_gap, step_error) in enumerate(statistics):
        retained_u = u[item, :, :, :rank]
        if matrices.requires_grad:
            retained_u = retained_u.detach()
            projected = (
                projections[item]
                if projections is not None
                else _project_through_frozen_subspace(
                    retained_u, matrices[item], config=config
                )
            )
            right = projected.reshape(matrices.shape[1], rank, 2, right_dim)
        elif balanced_pair is not None:
            retained_u = balanced_pair[0][item]
            right = balanced_pair[1][item].reshape(
                matrices.shape[1], rank, 2, right_dim
            )
        elif projected_right is not None:
            right = projected_right[item, :, :rank, :].reshape(
                matrices.shape[1], rank, 2, right_dim
            )
        else:
            assert vh is not None
            right = (s[item, :, :rank, None] * vh[item, :, :rank, :]).reshape(
                matrices.shape[1], rank, 2, right_dim
            )
        left = retained_u.reshape(matrices.shape[1], left_dim, 2, rank)
        info: MpsSplitInfo = {
            "method": "svd",
            "rank": int(rank),
            "original_rank": int(s.shape[-1]),
            "discarded_weight": float(step_error),
            "gradient_method": (
                "projected_stop_subspace" if matrices.requires_grad else "none"
            ),
        }
        if resolved_driver is not None:
            info["svd_driver"] = resolved_driver
        if singular_value_gap is not None:
            info["singular_value_gap"] = float(singular_value_gap)
        outputs.append((left, right, info))
    return tuple(outputs)


def _split_pair_matrix_exact_autograd(
    matrix: torch.Tensor,
    *,
    left_dim: int,
    right_dim: int,
    full_rank: int,
    left_physical: int = 2,
    right_physical: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]:
    bsz = int(matrix.shape[0])
    rows = int(matrix.shape[-2])
    cols = int(matrix.shape[-1])
    if rows <= cols:
        eye = torch.eye(rows, dtype=matrix.dtype, device=matrix.device).expand(
            bsz, rows, rows
        )
        left_tensor = eye.reshape(bsz, left_dim, left_physical, rows)
        right_tensor = matrix.reshape(bsz, rows, right_physical, right_dim)
        rank = rows
    else:
        left_tensor = matrix.reshape(bsz, left_dim, left_physical, cols)
        eye = torch.eye(cols, dtype=matrix.dtype, device=matrix.device).expand(
            bsz, cols, cols
        )
        right_tensor = eye.reshape(bsz, cols, right_physical, right_dim)
        rank = cols
    return (
        left_tensor,
        right_tensor,
        {
            "method": "exact_autograd",
            "rank": int(rank),
            "original_rank": int(full_rank),
            "discarded_weight": 0.0,
        },
    )


def _select_rank(values: torch.Tensor, max_bond: int | None, cutoff: float) -> int:
    rank = int(values.shape[0])
    if cutoff > 0:
        rank = int(torch.count_nonzero(values > cutoff).item())
        rank = max(rank, 1)
    if max_bond is not None:
        rank = min(rank, int(max_bond))
    return rank


def _discarded_weight(values: torch.Tensor, rank: int) -> float:
    if rank >= values.shape[0]:
        return 0.0
    discarded = values[rank:]
    return float(
        torch.sum(torch.real(discarded * torch.conj(discarded))).detach().cpu()
    )


def mps_qr_forward(
    left: torch.Tensor, right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a rank-local thin QR update without owning runtime state."""

    bsz, left_dim, physical, right_dim = left.shape
    matrix = left.reshape(bsz, left_dim * physical, right_dim)
    if right_dim <= 2:
        first = matrix[..., 0]
        r00 = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
        tiny = torch.finfo(first.real.dtype).tiny
        threshold = torch.finfo(first.real.dtype).eps * max(1, matrix.shape[-2])
        if torch.any(r00 <= threshold):
            raise ValueError("thin QR pullback is rank deficient in its first column")
        q0 = first / r00.clamp_min(tiny)
        columns = [q0]
        rows = [r00]
        if right_dim == 2:
            second = matrix[..., 1]
            r01 = torch.sum(q0.conj() * second, dim=-1, keepdim=True)
            residual = second - q0 * r01
            r11 = torch.linalg.vector_norm(residual, dim=-1, keepdim=True)
            scale = torch.maximum(
                r00, torch.linalg.vector_norm(second, dim=-1, keepdim=True)
            )
            if torch.any(r11 <= threshold * scale.clamp_min(1.0)):
                raise ValueError(
                    "thin QR pullback is rank deficient or near-degenerate"
                )
            q1 = residual / r11.clamp_min(tiny)
            columns.append(q1)
            rows = [
                torch.cat((r00, r01), dim=-1),
                torch.cat((torch.zeros_like(r11), r11), dim=-1),
            ]
        q = torch.stack(columns, dim=-1)
        transfer = (
            rows[0].unsqueeze(-2) if right_dim == 1 else torch.stack(rows, dim=-2)
        )
    else:
        q, transfer = torch.linalg.qr(matrix, mode="reduced")
    return q.reshape(bsz, left_dim, physical, q.shape[-1]), torch.einsum(
        "bij,bjsk->bisk", transfer, right
    )
