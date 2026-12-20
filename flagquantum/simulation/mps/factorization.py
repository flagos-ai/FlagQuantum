"""QR/SVD factorization and truncation numerics for MPS tensors."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.profiler import record_function

from ...errors import CapabilityError
from .models import MPSConfig, MpsSplitInfo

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

# Gram-eigh wins only once the Hermitian solve is large enough to amortize the
# extra GEMM and host dispatch.  The element cap keeps the fp64 Gram and eigh
# workspace bounded for wide or heavily batched factorizations.
_AUTO_GRAM_SVD_MIN_DIM = 64
_AUTO_GRAM_SVD_MAX_DIM = 1024
_AUTO_GRAM_SVD_MAX_GRAM_ELEMENTS = 8_000_000

# cuSOLVER's batched QR is not uniformly faster on the small matrices emitted by
# exact-rank MPS splits.  These thresholds come from two A800 microbenchmark
# rounds and deliberately round toward the sequential path near the crossover.
_EXACT_QR_BATCH_THRESHOLDS = (
    (8, 2),
    (16, 3),
    (32, 6),
    (64, 16),
)


def _all_tensors_finite(values: tuple[torch.Tensor, ...]) -> bool:
    """Fold finite checks into one device condition and one host read."""

    finite = torch.isfinite(values[0]).all()
    for value in values[1:]:
        finite = torch.logical_and(finite, torch.isfinite(value).all())
    return bool(finite)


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the requested CUDA SVD driver with a correctness-preserving fallback."""
    is_cuda = _is_cuda_tensor(matrix)
    if driver == "auto":
        driver = "gesvd"
    if driver in {"gram_eigh", "gram_eigh_fp64"}:
        raise ValueError(
            "Gram-eigh is a factorization-projection driver, not a general "
            "thin-SVD driver"
        )
    requested = driver if is_cuda else None

    try:
        return _checked_svd(matrix, driver=requested)
    except RuntimeError as requested_error:
        _SVD_FALLBACK_STATS["requested_driver_failures"] += 1
        if not is_cuda:
            raise
        if requested not in (None, "gesvd"):
            try:
                result = _checked_svd(matrix, driver="gesvd")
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


def _auto_cuda_factorization_driver(matrix: torch.Tensor) -> str:
    rows = int(matrix.shape[-2])
    columns = int(matrix.shape[-1])
    minor_dim = min(rows, columns)
    if not (
        _AUTO_GRAM_SVD_MIN_DIM <= minor_dim <= _AUTO_GRAM_SVD_MAX_DIM
    ):
        return "gesvd"
    batch_items = int(matrix.numel()) // max(rows * columns, 1)
    if batch_items * minor_dim * minor_dim > _AUTO_GRAM_SVD_MAX_GRAM_ELEMENTS:
        return "gesvd"
    return "gram_eigh_fp64"


def _should_batch_exact_qr(
    rows: int,
    columns: int,
    items: int,
    *,
    is_cuda: bool,
) -> bool:
    """Route independent exact-QR splits away from slow CUDA batch regimes."""

    if not is_cuda or items < 1:
        return True
    minor_dim = min(int(rows), int(columns))
    for maximum_dim, minimum_items in _EXACT_QR_BATCH_THRESHOLDS:
        if minor_dim <= maximum_dim:
            return int(items) >= minimum_items
    return True


def _projected_svd_factors(
    left: torch.Tensor,
    singular: torch.Tensor,
    vh: torch.Tensor,
    *,
    rank_limit: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    factor_rank = int(left.shape[-1])
    if rank_limit is not None:
        requested = int(rank_limit)
        if requested < 1 or requested > factor_rank:
            raise ValueError(
                "MPS factorization rank_limit must be between 1 and "
                f"{factor_rank}, got {requested}"
            )
        factor_rank = requested
    retained_left = left[..., :factor_rank]
    retained_right = (
        singular[..., :factor_rank, None] * vh[..., :factor_rank, :]
    )
    return retained_left, singular, retained_right


def _cuda_factorization(
    matrix: torch.Tensor,
    *,
    driver: str | None,
    rank_limit: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return an orthonormal left factor, singular values, and right factor.

    The right factor is ``left^H @ matrix``.  This is the exact rank-``k``
    projected factorization consumed by an MPS split after slicing both
    factors to ``k``; unlike a general thin SVD it does not promise
    singular-vector alignment or an orthonormal right factor.  ``singular``
    always retains the full spectrum, while a positive ``rank_limit`` limits
    only ``left`` columns and ``right`` rows.
    """

    is_cuda = _is_cuda_tensor(matrix)
    if is_cuda and driver == "auto":
        driver = _auto_cuda_factorization_driver(matrix)
    if is_cuda and driver in {"gram_eigh", "gram_eigh_fp64"}:
        try:
            return _gram_eigh_factorization(
                matrix,
                use_fp64=driver == "gram_eigh_fp64",
                rank_limit=rank_limit,
            )
        except RuntimeError:
            _SVD_FALLBACK_STATS["requested_driver_failures"] += 1
            u, singular, vh = _cuda_svd(matrix, driver="gesvd")
            _SVD_FALLBACK_STATS["gesvd_driver_fallbacks"] += 1
            return _projected_svd_factors(
                u, singular, vh, rank_limit=rank_limit
            )
    u, singular, vh = _cuda_svd(matrix, driver=driver)
    return _projected_svd_factors(u, singular, vh, rank_limit=rank_limit)


def _gram_eigh_factorization(
    matrix: torch.Tensor,
    *,
    use_fp64: bool = False,
    rank_limit: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a projected factorization through the smaller Hermitian Gram.

    A retained left subspace and ``left^H @ matrix`` reconstruct the same
    rank-truncated operator as SVD without dividing small singular vectors by
    near-zero singular values.  This matters because squaring the spectrum
    through the Gram matrix would otherwise amplify roundoff in nullspace
    vectors.  Square and wide inputs take the left factors directly from
    ``A A^H``; tall inputs project only the retained columns and orthogonalize
    that smaller matrix with QR.
    """

    output_dtype = matrix.dtype
    work = matrix
    if use_fp64:
        work = matrix.to(
            torch.complex128 if matrix.is_complex() else torch.float64
        )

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
        eigenvalues, vectors = torch.linalg.eigh(gram)
        eigenvalues = torch.flip(eigenvalues, dims=(-1,))
        left = torch.flip(
            vectors[..., -factor_rank:],
            dims=(-1,),
        )
        singular = torch.sqrt(torch.clamp(eigenvalues.real, min=0.0))
    else:
        gram = torch.matmul(work.conj().transpose(-2, -1), work)
        eigenvalues, vectors = torch.linalg.eigh(gram)
        eigenvalues = torch.flip(eigenvalues, dims=(-1,))
        singular = torch.sqrt(torch.clamp(eigenvalues.real, min=0.0))
        retained_vectors = torch.flip(
            vectors[..., -factor_rank:],
            dims=(-1,),
        )
        projected = torch.matmul(work, retained_vectors)
        left, _ = torch.linalg.qr(projected, mode="reduced")
    right = torch.matmul(left.conj().transpose(-2, -1), work)
    singular_dtype = (
        torch.float32
        if output_dtype == torch.complex64
        else torch.float64
        if output_dtype == torch.complex128
        else output_dtype
    )
    result = (
        left.to(output_dtype),
        singular.to(singular_dtype),
        right.to(output_dtype),
    )
    if _all_tensors_finite(result):
        return result
    _SVD_FALLBACK_STATS["nonfinite_svd_outputs"] += 1
    error_type: object = getattr(torch.linalg, "LinAlgError")
    if not isinstance(error_type, type) or not issubclass(error_type, RuntimeError):
        raise TypeError("torch.linalg.LinAlgError must be a RuntimeError subclass")
    raise error_type("MPS Gram-eigh factorization returned non-finite factors")


def _checked_svd(
    matrix: torch.Tensor,
    *,
    driver: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False, driver=driver)
    result = (u, singular, vh)
    if _all_tensors_finite(result):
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


def _safe_projected_rank(
    full_rank: int,
    *,
    config: MPSConfig,
    requires_grad: bool,
) -> int | None:
    if requires_grad or config.cutoff > 0.0 or config.max_bond is None:
        return None
    requested = int(config.max_bond)
    if requested < 1 or requested >= full_rank:
        return None
    return requested


def _factorization_metadata(
    singular: torch.Tensor,
    *,
    max_bond: int | None,
    cutoff: float,
) -> tuple[list[int], list[float], list[float | None]]:
    """Select ranks and summarize truncation for independent factorization groups.

    ``singular`` has shape ``[groups, batch, rank]``. Every batch entry in one
    group shares the output rank, so cutoff selection takes the largest
    per-batch rank. Discarded weight is the largest per-batch tail energy and
    singular-value gap is the smallest per-batch gap at the retained boundary.
    Keeping these reductions on device avoids one host synchronization per
    group and per batch entry.
    """

    if singular.ndim != 3 or any(int(size) < 1 for size in singular.shape):
        raise ValueError(
            "factorization metadata requires a non-empty "
            "[groups,batch,rank] tensor"
        )
    groups, batch_items, original_rank = (int(size) for size in singular.shape)
    detached = singular.detach()

    if cutoff <= 0.0:
        rank = original_rank
        if max_bond is not None:
            rank = min(rank, int(max_bond))
        if rank >= original_rank:
            return [int(rank)] * groups, [0.0] * groups, [None] * groups
        tail = detached[..., rank:]
        discarded = torch.sum(
            torch.real(tail * torch.conj(tail)), dim=-1
        ).amax(dim=-1)
        gaps = torch.abs(
            detached[..., rank - 1] - detached[..., rank]
        ).amin(dim=-1)
        rows = torch.stack((discarded, gaps), dim=-1).to("cpu").tolist()
        return (
            [int(rank)] * groups,
            [float(row[0]) for row in rows],
            [float(row[1]) for row in rows],
        )

    survivors = torch.count_nonzero(detached > cutoff, dim=-1).clamp_min(1)
    if max_bond is not None:
        survivors = survivors.clamp_max(int(max_bond))
    ranks_tensor = survivors.amax(dim=-1)
    positions = torch.arange(original_rank, device=detached.device)
    tail_mask = positions[None, None, :] >= ranks_tensor[:, None, None]
    energy = torch.real(detached * torch.conj(detached))
    discarded = (
        energy.masked_fill(~tail_mask, 0.0).sum(dim=-1).amax(dim=-1)
    )
    if original_rank > 1:
        safe_ranks = ranks_tensor.clamp(min=1, max=original_rank - 1)
        lower_indices = (safe_ranks - 1).reshape(groups, 1, 1)
        upper_indices = safe_ranks.reshape(groups, 1, 1)
        lower_indices = lower_indices.expand(groups, batch_items, 1)
        upper_indices = upper_indices.expand(groups, batch_items, 1)
        lower = torch.gather(detached, -1, lower_indices).squeeze(-1)
        upper = torch.gather(detached, -1, upper_indices).squeeze(-1)
        gaps = torch.abs(lower - upper).amin(dim=-1)
        gaps = torch.where(
            ranks_tensor < original_rank, gaps, torch.zeros_like(gaps)
        )
    else:
        gaps = torch.zeros_like(discarded)

    # Rank values are small integers, so float64 transfers them exactly while
    # allowing ranks, weights, and gaps to share one host copy.
    rows = torch.stack(
        (
            ranks_tensor.to(torch.float64),
            discarded.to(torch.float64),
            gaps.to(torch.float64),
        ),
        dim=-1,
    ).to("cpu").tolist()
    ranks = [int(row[0]) for row in rows]
    return (
        ranks,
        [float(row[1]) for row in rows],
        [
            float(row[2]) if rank < original_rank else None
            for rank, row in zip(ranks, rows, strict=True)
        ],
    )


def _split_pair_matrix(
    matrix: torch.Tensor,
    *,
    left_dim: int,
    right_dim: int,
    config: MPSConfig,
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]:
    """Split a two-site MPS matrix with an AD-friendly exact path."""

    full_rank = min(int(matrix.shape[-2]), int(matrix.shape[-1]))
    exact_split = config.cutoff <= 0 and (
        config.max_bond is None or int(config.max_bond) >= full_rank
    )
    if exact_split:
        with record_function("flagquantum::mps::qr"):
            if matrix.requires_grad:
                return _split_pair_matrix_exact_autograd(
                    matrix,
                    left_dim=left_dim,
                    right_dim=right_dim,
                    full_rank=full_rank,
                )
            q, r = torch.linalg.qr(matrix, mode="reduced")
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

    projected_rank = _safe_projected_rank(
        full_rank,
        config=config,
        requires_grad=bool(matrix.requires_grad),
    )
    with record_function("flagquantum::mps::svd"):
        batched_left, batched_s, batched_right = _cuda_factorization(
            matrix,
            driver=config.svd_driver,
            rank_limit=projected_rank,
        )
    factorizations = tuple(
        zip(batched_left, batched_s, batched_right, strict=True)
    )
    ranks, discarded_weights, singular_value_gaps = _factorization_metadata(
        batched_s.unsqueeze(0),
        max_bond=config.max_bond,
        cutoff=config.cutoff,
    )
    # A shared batch dimension must retain every sample's required subspace.
    rank = ranks[0]
    original_rank = int(batched_s.shape[-1])
    step_error = discarded_weights[0]
    singular_value_gap = singular_value_gaps[0]
    left_parts = []
    right_parts = []
    for batch_index, (left, _, right) in enumerate(factorizations):
        left = left[:, :rank]
        if matrix.requires_grad:
            # Complex singular vectors have an undefined phase, and their exact
            # derivative is singular at repeated singular values.  Keep the
            # optimal forward subspace but stop its gradient; the projected
            # factor remains differentiable with respect to the pair matrix.
            # This is a stable approximate gradient, not exact SVD autograd.
            left = left.detach()
            projected = _project_through_frozen_subspace(
                left, matrix[batch_index], config=config
            )
            left_parts.append(left.reshape(left_dim, 2, rank))
            right_parts.append(projected.reshape(rank, 2, right_dim))
        else:
            left_parts.append(left.reshape(left_dim, 2, rank))
            right_parts.append(right[:rank, :].reshape(rank, 2, right_dim))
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
        torch.stack(left_parts, dim=0),
        torch.stack(right_parts, dim=0),
        info,
    )


def _split_pair_matrix_bucket(
    matrices: torch.Tensor,
    *,
    left_dim: int,
    right_dim: int,
    config: MPSConfig,
    svd_driver: str | None = None,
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
    if exact_split:
        items = int(matrices.shape[0]) * int(matrices.shape[1])
        if not _should_batch_exact_qr(
            int(matrices.shape[-2]),
            int(matrices.shape[-1]),
            items,
            is_cuda=_is_cuda_tensor(matrices),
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
        with record_function("flagquantum::mps::batched_qr"):
            q, r = torch.linalg.qr(matrices, mode="reduced")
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

    projected_rank = _safe_projected_rank(
        full_rank,
        config=config,
        requires_grad=bool(matrices.requires_grad),
    )
    with record_function("flagquantum::mps::batched_svd"):
        left, s, right = _cuda_factorization(
            matrices,
            driver=(svd_driver or config.svd_driver),
            rank_limit=projected_rank,
        )
    ranks, discarded_weights, singular_value_gaps = _factorization_metadata(
        s,
        max_bond=config.max_bond,
        cutoff=config.cutoff,
    )
    outputs: list[tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]] = []
    for item in range(int(matrices.shape[0])):
        rank = ranks[item]
        step_error = discarded_weights[item]
        singular_value_gap = singular_value_gaps[item]
        retained_left = left[item, :, :, :rank]
        if matrices.requires_grad:
            retained_left = retained_left.detach()
            projected = _project_through_frozen_subspace(
                retained_left, matrices[item], config=config
            )
            right_item = projected.reshape(matrices.shape[1], rank, 2, right_dim)
        else:
            right_item = right[item, :, :rank, :].reshape(
                matrices.shape[1], rank, 2, right_dim
            )
        left_item = retained_left.reshape(matrices.shape[1], left_dim, 2, rank)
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
            info["singular_value_gap"] = singular_value_gap
        outputs.append((left_item, right_item, info))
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
