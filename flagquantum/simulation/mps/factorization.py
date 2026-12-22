"""QR/SVD factorization and truncation numerics for MPS tensors."""

from __future__ import annotations

import cmath
import os
from collections.abc import Callable

import torch
from torch.profiler import record_function

from ...errors import CapabilityError
from .models import MPSConfig, MpsSplitInfo
from .qr_dispatch import _try_pair_qr
from .svd_dispatch import (
    _bucket_projection,
    _svd_validator,
    _try_bucket_jacobi,
    _try_jacobi,
    _try_narrow_jacobi,
)
from .svd_streams import _streamed_svd
from .wide_projection import try_wide_projection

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
    "cpu_reconstruction_retries": 0,
}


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
    promote: bool = False,
    shard_streams: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the requested CUDA SVD driver with a correctness-preserving fallback."""
    is_cuda = _is_cuda_tensor(matrix)
    requested = driver if is_cuda else None

    try:
        return _checked_svd(
            matrix,
            driver=requested,
            validate=validate,
            promote=promote,
            shard_streams=shard_streams,
        )
    except RuntimeError as requested_error:
        _SVD_FALLBACK_STATS["requested_driver_failures"] += 1
        if not is_cuda:
            raise
        if requested not in (None, "gesvd"):
            try:
                result = _checked_svd(
                    matrix, driver="gesvd", validate=validate, promote=promote
                )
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
                outputs.append(_checked_svd(item, driver="gesvd", promote=promote))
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


def _bad_reconstruction(
    matrix: torch.Tensor, u: torch.Tensor, singular: torch.Tensor, vh: torch.Tensor
) -> torch.Tensor:
    """Check each full factorization before truncation, including zero inputs."""

    def norm(x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(
            torch.view_as_real(x.resolve_conj()), dim=(-3, -2, -1), dtype=torch.float64
        )

    residual = norm((u * singular.unsqueeze(-2)) @ vh - matrix)
    scale = norm(matrix)
    return ~(
        torch.isfinite(residual) & torch.isfinite(scale) & (residual <= 1e-5 * scale)
    )


def _repair_cpu_svd(
    matrix: torch.Tensor, u: torch.Tensor, singular: torch.Tensor, vh: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Some CPU complex64 solves return finite but incorrect singular vectors.

    Recompute only failing batch entries in double precision and verify
    the factors again after conversion to the original storage dtype.
    """
    failed = _bad_reconstruction(matrix, u, singular, vh)
    if not bool(failed.any()):
        return u, singular, vh
    rejected = matrix[failed]
    _SVD_FALLBACK_STATS["cpu_reconstruction_retries"] += rejected.shape[0]
    a, b, c = torch.linalg.svd(rejected.to(torch.complex128), full_matrices=False)
    a, b, c = a.to(u.dtype), b.to(singular.dtype), c.to(vh.dtype)
    if bool(_bad_reconstruction(rejected, a, b, c).any()):
        raise RuntimeError("MPS CPU SVD reconstruction failed after complex128 retry")
    # Never alter a successful factor or the original matrix.
    u[failed], singular[failed], vh[failed] = a, b, c
    return u, singular, vh


def _checked_svd(
    matrix: torch.Tensor,
    *,
    driver: str | None,
    validate: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool] | None = None,
    promote: bool = False,
    shard_streams: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Promote only the small solve. Check the factors after conversion to
    # the storage dtype, including on isolated solver retries.
    promote = promote or (
        matrix.device.type == "cpu"
        and matrix.dtype == torch.complex64
        and not torch.is_grad_enabled()
        and os.getenv("FQ_MPS_CPU_DOUBLE_SVD") == "1"
    )
    source = matrix.to(torch.complex128) if promote else matrix
    factors = _streamed_svd(source, driver, shard_streams=shard_streams)
    if factors is None:
        factors = torch.linalg.svd(source, full_matrices=False, driver=driver)
    u, singular, vh = factors
    if promote:
        u, singular, vh = (
            u.to(matrix.dtype),
            singular.to(matrix.real.dtype),
            vh.to(matrix.dtype),
        )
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
        if (
            matrix.device.type == "cpu"
            and matrix.dtype == torch.complex64
            and not torch.is_grad_enabled()
            and max(matrix.shape[-2:]) >= 64
            and validate is None
        ):
            return _repair_cpu_svd(matrix, u, singular, vh)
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
    capturing = torch.cuda.is_current_stream_capturing()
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

    # Rank-deficient batches can produce NaNs even for finite complex64 inputs.
    # Keep reduced QR, the original rank, and the caller's storage precision.
    wide_q, wide_r = torch.linalg.qr(matrix.to(torch.complex128), mode="reduced")
    q, r = wide_q.to(matrix.dtype), wide_r.to(matrix.dtype)
    if not capturing and not bool(torch.isfinite(q).all() & torch.isfinite(r).all()):
        raise RuntimeError(
            "MPS batched QR returned non-finite factors after complex128 retry"
        )
    return q, r


def _promote_balanced_svd(
    matrix: torch.Tensor, config: MPSConfig, balanced: bool
) -> bool:
    """Use higher precision throughout short-bond truncated trajectories."""
    return (
        balanced
        and not torch.is_grad_enabled()
        and matrix.dtype == torch.complex64
        and matrix.device.type in {"cpu", "cuda"}
        and config.max_bond is not None
        and 0 < config.max_bond <= 8
        and max(matrix.shape[-2:]) <= 16
    )


def _balanced_factors(
    u: torch.Tensor, singular: torch.Tensor, vh: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # An exact QR or one-sided SVD changes the metric of a subsequent
    # local truncation. Use the same gauge even before the cap is reached.
    scale = singular[..., :rank].sqrt()
    return u[..., :rank] * scale.unsqueeze(-2), scale.unsqueeze(-1) * vh[..., :rank, :]


def _split_pair_matrix(
    matrix: torch.Tensor,
    *,
    left_dim: int,
    right_dim: int,
    config: MPSConfig,
    allow_triton_qr: bool = False,
    sharded: bool = False,
    balanced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]:
    """Split a two-site MPS matrix with an AD-friendly exact path."""

    full_rank = min(int(matrix.shape[-2]), int(matrix.shape[-1]))
    exact_split = config.cutoff <= 0 and (
        config.max_bond is None or int(config.max_bond) >= full_rank
    )
    balanced = balanced and not matrix.requires_grad and config.cutoff == 0
    split = None
    if balanced and sharded and exact_split:
        split = _try_narrow_jacobi(matrix, config)
    if balanced and split is None:
        wide = (
            try_wide_projection(matrix, config, config.svd_driver, sharded=sharded)
            if config.max_bond == 64 or (sharded and config.max_bond == 32)
            else None
        )
        if wide is not None:
            a, b, diagnostics = wide
            split = (a, b, *diagnostics[0])
        else:
            split = _try_jacobi(matrix, config, sharded=sharded)
    if split is not None:
        left, right, gap, weight = split
        kept = left.shape[-1]
        details: MpsSplitInfo = {
            "method": "svd",
            "rank": kept,
            "original_rank": full_rank,
            "discarded_weight": weight,
            "gradient_method": "none",
        }
        if kept < full_rank:
            details["singular_value_gap"] = gap
        return (
            left.reshape(1, left_dim, 2, kept),
            right.reshape(1, kept, 2, right_dim),
            details,
        )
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

    statistics: list[tuple[int, float | None, float]] = []
    with record_function("flagquantum::mps::svd"):
        batched_u, batched_s, batched_vh = _cuda_svd(
            matrix,
            driver=config.svd_driver,
            validate=_svd_validator(matrix, config, statistics, sharded=sharded),
            promote=_promote_balanced_svd(matrix, config, balanced),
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
        if (
            matrix.dtype == torch.complex128
            and not sharded
            and not torch.is_grad_enabled()
            and config.max_bond in range(1, 9)
            and max(matrix.shape[-2:]) <= 16
            and matrix.shape[0] == 1
            and config.svd_driver == "gesvd"
            and os.getenv("FQ_TRITON_MPS_JACOBI_DOUBLE") == "roundoff"
        ):
            limit = 1e-14 * torch.linalg.vector_norm(batched_s, dim=-1, keepdim=True)
            tiny = batched_s <= limit
            removed = torch.where(tiny, batched_s, 0.0)[..., :rank]
            step_error += float(removed.square().sum())
            batched_s = batched_s.masked_fill(tiny, 0.0)
        retained, right = _balanced_factors(batched_u, batched_s, batched_vh, rank)
    else:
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
    sharded: bool = False,
    structural_cap: bool = False,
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
    pair = None
    if balanced:
        driver = svd_driver or config.svd_driver
        # An exact structural bound of 32 inside a wider circuit must
        # retain the Jacobi basis for subsequent full-width splits.
        if config.max_bond == 64 or (config.max_bond == 32 and not structural_cap):
            pair = try_wide_projection(matrices, config, driver, sharded=sharded)
        if pair is None:
            pair = _try_bucket_jacobi(matrices, config, driver, sharded=sharded)
    if pair is not None:
        lefts, rights, diagnostics = pair
        kept = lefts.shape[-1]
        solved = []
        for lsite, rsite, (gap, weight) in zip(
            lefts.reshape(-1, 1, left_dim, 2, kept),
            rights.reshape(-1, 1, kept, 2, right_dim),
            diagnostics,
            strict=True,
        ):
            details: MpsSplitInfo = {
                "method": "svd",
                "rank": kept,
                "original_rank": full_rank,
                "discarded_weight": weight,
                "gradient_method": "none",
            }
            if kept < full_rank:
                details["singular_value_gap"] = gap
            solved.append((lsite, rsite, details))
        return tuple(solved)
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

    statistics: list[tuple[int, float | None, float]] = []
    with record_function("flagquantum::mps::batched_svd"):
        # The split freezes U and differentiates its projection of the
        # original matrices below. Keep the solver out of the autograd graph.
        u, s, vh = _cuda_svd(
            matrices.detach(),
            driver=(svd_driver or config.svd_driver),
            validate=_svd_validator(matrices, config, statistics, sharded=sharded),
            promote=_promote_balanced_svd(matrices, config, balanced),
            shard_streams=sharded,
        )
    if not statistics:
        ranks, gaps, errors = _bucket_truncation(s.detach(), config)
        statistics = list(zip(ranks, gaps, errors, strict=True))
    balanced_pair = None
    if balanced:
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
        else:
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
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]:
    bsz = int(matrix.shape[0])
    rows = int(matrix.shape[-2])
    cols = int(matrix.shape[-1])
    if rows <= cols:
        eye = torch.eye(rows, dtype=matrix.dtype, device=matrix.device).expand(
            bsz, rows, rows
        )
        left_tensor = eye.reshape(bsz, left_dim, 2, rows)
        right_tensor = matrix.reshape(bsz, rows, 2, right_dim)
        rank = rows
    else:
        left_tensor = matrix.reshape(bsz, left_dim, 2, cols)
        eye = torch.eye(cols, dtype=matrix.dtype, device=matrix.device).expand(
            bsz, cols, cols
        )
        right_tensor = eye.reshape(bsz, cols, 2, right_dim)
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
