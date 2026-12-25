"""Shared real/imag fused kernels for complex MPS and TN contractions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from math import prod
from typing import Any, TypeAlias

import torch

from .catalog import KernelImplementation
from .triton.numerics import LayoutBMMRankError

_COMPILED_PAIR_CACHE: dict[tuple[Any, ...], Callable[..., torch.Tensor]] = {}
_COMPILE_FAILURES: set[tuple[Any, ...]] = set()
_FUSED_LAYOUT_BMM_SHAPES = frozenset({(16, 64, 1024, 64)})
_FUSED_LAYOUT_BMM_SIGNATURES = frozenset(
    {("azcb,czdb->zad", (64, 16, 64, 16), (64, 16, 64, 16))}
)
_FUSED_LAYOUT_BMM_SHAPES_BY_EQUATION = {
    equation: (left_shape, right_shape)
    for equation, left_shape, right_shape in _FUSED_LAYOUT_BMM_SIGNATURES
}
_NATIVE_EINSUM_RANK_CEILING = 25
_CanonicalBMMLayout: TypeAlias = tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, int, int],
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
]
_LayoutLabel: TypeAlias = int | str
_CANONICAL_LAYOUT_CACHE: dict[
    tuple[str, tuple[int, ...], tuple[int, ...]], _CanonicalBMMLayout | None
] = {}
_LAYOUT_MATERIALIZATION_CACHE: dict[tuple[Any, ...], bool] = {}


def _bmm_real_imag_eager(
    left_real: torch.Tensor,
    left_imag: torch.Tensor,
    right_real: torch.Tensor,
    right_imag: torch.Tensor,
) -> torch.Tensor:
    real = torch.bmm(left_real, right_real) - torch.bmm(left_imag, right_imag)
    imag = torch.bmm(left_real, right_imag) + torch.bmm(left_imag, right_real)
    return torch.stack((real, imag), dim=-1)


def _canonical_bmm_layout_by_labels(
    left_labels: Sequence[_LayoutLabel],
    right_labels: Sequence[_LayoutLabel],
    output_labels: Sequence[_LayoutLabel],
    left_shape: Sequence[int],
    right_shape: Sequence[int],
) -> _CanonicalBMMLayout | None:
    if len(left_labels) != len(left_shape) or len(right_labels) != len(right_shape):
        return None
    left_index = {label: index for index, label in enumerate(left_labels)}
    if len(left_index) != len(left_labels):
        return None
    right_index = {label: index for index, label in enumerate(right_labels)}
    if len(right_index) != len(right_labels):
        return None
    output_set = set(output_labels)
    batch: list[_LayoutLabel] = []
    left_free: list[_LayoutLabel] = []
    right_free: list[_LayoutLabel] = []
    batch_shape: list[int] = []
    left_free_shape: list[int] = []
    right_free_shape: list[int] = []
    append_batch = batch.append
    append_left_free = left_free.append
    append_right_free = right_free.append
    append_batch_shape = batch_shape.append
    append_left_free_shape = left_free_shape.append
    append_right_free_shape = right_free_shape.append
    for label in output_labels:
        left_position = left_index.get(label)
        right_position = right_index.get(label)
        if left_position is not None:
            if right_position is not None:
                left_dim = left_shape[left_position]
                if left_dim != right_shape[right_position]:
                    return None
                append_batch(label)
                append_batch_shape(left_dim)
            else:
                append_left_free(label)
                append_left_free_shape(left_shape[left_position])
        elif right_position is not None:
            append_right_free(label)
            append_right_free_shape(right_shape[right_position])
    contracted: list[_LayoutLabel] = []
    contracted_shape: list[int] = []
    append_contracted = contracted.append
    append_contracted_shape = contracted_shape.append
    for position, label in enumerate(left_labels):
        if label not in output_set:
            right_position = right_index.get(label)
            if right_position is None:
                return None
            left_dim = left_shape[position]
            if left_dim != right_shape[right_position]:
                return None
            append_contracted(label)
            append_contracted_shape(left_dim)
    for label in right_labels:
        if label not in output_set and label not in left_index:
            return None
    left_permutation = tuple(
        left_index[label] for label in (*batch, *left_free, *contracted)
    )
    right_permutation = tuple(
        right_index[label] for label in (*batch, *contracted, *right_free)
    )
    canonical_labels = (*batch, *left_free, *right_free)
    if len(output_set) == len(output_labels):
        canonical_pos = {label: index for index, label in enumerate(canonical_labels)}
        try:
            output_permutation = tuple(canonical_pos[label] for label in output_labels)
        except KeyError as error:
            # Match the ValueError raised by the former tuple.index lookup.
            canonical_labels.index(error.args[0])
            raise
    else:
        # Duplicate output labels resolve to their first canonical position.
        output_permutation = tuple(
            canonical_labels.index(label) for label in output_labels
        )
    b = prod(batch_shape) or 1
    m = prod(left_free_shape) or 1
    n = prod(right_free_shape) or 1
    return (
        left_permutation,
        right_permutation,
        (b, m, n),
        (*batch_shape, *left_free_shape, *right_free_shape),
        output_permutation,
        (
            tuple(batch_shape),
            tuple(left_free_shape),
            tuple(contracted_shape),
            tuple(right_free_shape),
        ),
    )


def _canonical_bmm_layout(
    equation: str, left: torch.Tensor, right: torch.Tensor
) -> _CanonicalBMMLayout | None:
    cache_key = (equation, tuple(left.shape), tuple(right.shape))
    if cache_key in _CANONICAL_LAYOUT_CACHE:
        layout = _CANONICAL_LAYOUT_CACHE[cache_key]
        return layout
    inputs, output = equation.split("->")
    left_labels, right_labels = inputs.split(",")
    layout = _canonical_bmm_layout_by_labels(
        left_labels,
        right_labels,
        output,
        left.shape,
        right.shape,
    )
    _CANONICAL_LAYOUT_CACHE[cache_key] = layout
    return layout


def _group_axes(
    tensor: torch.Tensor, permutation: tuple[int, ...], shape: tuple[int, ...]
) -> torch.Tensor:
    """Reorder ``tensor``'s axes and group them, whatever rank it carries.

    Grouping an operand that is already in the target order is a view. Grouping
    one that must first be transposed materializes a copy, and PyTorch performs
    that copy through ``TensorIterator``, which refuses more than twenty-five
    dimensions. A sliced wide network reaches that rank in both operands: an
    unsliced twenty-four-qubit grid contracts a twenty-nine dimensional tensor
    against a thirty dimensional one, and the second of the two is not in the
    canonical order.

    Above the ceiling the same copy is taken one slab at a time, with the
    leading target axes fixed, which keeps every individual copy inside the
    bound. The slabs are concatenated in row-major order over those axes, so the
    result is the flat order the single copy would have produced.
    """

    reordered = tensor.permute(permutation)
    if reordered.is_contiguous():
        return reordered.reshape(shape)
    head = reordered.ndim - _NATIVE_EINSUM_RANK_CEILING
    if head <= 0:
        return reordered.reshape(shape)
    leading = [range(extent) for extent in reordered.shape[:head]]
    return torch.cat(
        [reordered[index].reshape(-1) for index in product(*leading)]
    ).reshape(shape)


def _canonical_bmm_inputs(
    equation: str, left: torch.Tensor, right: torch.Tensor
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...], tuple[int, ...]] | None:
    layout = _canonical_bmm_layout(equation, left, right)
    if layout is None:
        return None
    (
        left_permutation,
        right_permutation,
        (b, m, n),
        canonical_shape,
        output_permutation,
        _,
    ) = layout
    k = left.numel() // (b * m)
    left_matrix = _group_axes(left, left_permutation, (b, m, k))
    right_matrix = _group_axes(right, right_permutation, (b, k, n))
    return (left_matrix, right_matrix), canonical_shape, output_permutation


def _canonical_layout_requires_materialization(
    left: torch.Tensor,
    right: torch.Tensor,
    layout: _CanonicalBMMLayout,
) -> bool:
    left_permutation, right_permutation, (b, m, n), _, _, _ = layout
    k = left.numel() // (b * m)
    cache_key = (
        tuple(left.shape),
        tuple(left.stride()),
        tuple(right.shape),
        tuple(right.stride()),
        left_permutation,
        right_permutation,
        b,
        m,
        k,
        n,
    )
    cached = _LAYOUT_MATERIALIZATION_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        left.permute(left_permutation).view(b, m, k)
        right.permute(right_permutation).view(b, k, n)
    except RuntimeError:
        requires_materialization = True
    else:
        requires_materialization = False
    _LAYOUT_MATERIALIZATION_CACHE[cache_key] = requires_materialization
    return requires_materialization


def _canonical_layout_pair(
    left: torch.Tensor, right: torch.Tensor, layout: _CanonicalBMMLayout
) -> torch.Tensor:
    """Contract a pair through its grouped axes, at any rank.

    ``torch.einsum`` refuses an operand with more than twenty-five dimensions,
    and a wide tensor network reaches that rank long before its final
    contraction: an unsliced twenty-four-qubit grid contracts a twenty-nine
    dimensional tensor against a thirty dimensional one. The canonical layout
    already separates the batch, free and contracted axes, so the same
    arithmetic is available as a batched matmul on rank-three operands without
    ever writing an equation over the network's full rank.

    Grouping is a view when an operand is already in the canonical order and a
    transposed copy otherwise; ``_group_axes`` reaches past the copy's own rank
    bound, so both operands are grouped at any rank.
    """

    (
        left_permutation,
        right_permutation,
        (b, m, n),
        output_shape,
        output_permutation,
        _,
    ) = layout
    k = left.numel() // (b * m)
    left_matrix = _group_axes(left, left_permutation, (b, m, k))
    right_matrix = _group_axes(right, right_permutation, (b, k, n))
    left_parts = torch.view_as_real(left_matrix.resolve_conj().resolve_neg())
    right_parts = torch.view_as_real(right_matrix.resolve_conj().resolve_neg())
    pair = _bmm_real_imag_eager(
        left_parts[..., 0],
        left_parts[..., 1],
        right_parts[..., 0],
        right_parts[..., 1],
    )
    result = torch.view_as_complex(pair.contiguous()).reshape(output_shape)
    if output_permutation != tuple(range(len(output_permutation))):
        result = result.permute(output_permutation)
    return result


def _pair_contraction(
    equation: str, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    """Contract complex operands, falling back to the canonical layout.

    Native einsum is the cheapest route whenever it can express the contraction,
    so it stays first and every measured fast path is unchanged. Native einsum
    refuses an operand above twenty-five dimensions, which a wide sliced network
    reaches on its interior tensors; only that failure is re-expressed as grouped
    axes. Any other failure, or a failure the canonical layout cannot describe,
    is re-raised rather than retried.
    """

    try:
        return torch.einsum(equation, left, right)
    except RuntimeError:
        if max(left.ndim, right.ndim) <= _NATIVE_EINSUM_RANK_CEILING:
            raise
        layout = _canonical_bmm_layout(equation, left, right)
        if layout is None:
            raise
        return _canonical_layout_pair(left, right, layout)


def _layout_bmm_signature_supported(
    equation: str,
    left: torch.Tensor,
    right: torch.Tensor,
) -> bool:
    supported_shapes = _FUSED_LAYOUT_BMM_SHAPES_BY_EQUATION.get(equation)
    return bool(
        supported_shapes is not None
        and not (left.requires_grad or right.requires_grad)
        and left.shape == supported_shapes[0]
        and right.shape == supported_shapes[1]
    )


def _layout_bmm_dispatch_supported(
    equation: str,
    left: torch.Tensor,
    right: torch.Tensor,
    layout: _CanonicalBMMLayout,
) -> bool:
    """Return whether NUM-002 evidence supports the cataloged runtime route."""

    if not _layout_bmm_signature_supported(equation, left, right):
        return False
    _, _, (batch, rows, columns), _, _, _ = layout
    reduction = left.numel() // (batch * rows)
    return (
        batch,
        rows,
        reduction,
        columns,
    ) in _FUSED_LAYOUT_BMM_SHAPES and _canonical_layout_requires_materialization(
        left, right, layout
    )


def _real_imag_eager(
    equation: str,
    left_real: torch.Tensor,
    left_imag: torch.Tensor,
    right_real: torch.Tensor,
    right_imag: torch.Tensor,
) -> torch.Tensor:
    real = torch.einsum(equation, left_real, right_real) - torch.einsum(
        equation, left_imag, right_imag
    )
    imag = torch.einsum(equation, left_real, right_imag) + torch.einsum(
        equation, left_imag, right_real
    )
    return torch.stack((real, imag), dim=-1)


def _fused_layout_bmm(
    left: torch.Tensor,
    right: torch.Tensor,
    layout: _CanonicalBMMLayout,
    implementation: KernelImplementation,
) -> torch.Tensor:
    from flagquantum.simulation.kernels.complex_bmm import (
        _apply_cataloged_layout_complex_bmm,
    )

    (
        left_permutation,
        right_permutation,
        _,
        output_shape,
        output_permutation,
        shapes,
    ) = layout
    try:
        result = _apply_cataloged_layout_complex_bmm(
            left,
            right,
            left_permutation,
            right_permutation,
            shapes,
            implementation=implementation,
        )
    except LayoutBMMRankError:
        return _canonical_layout_pair(left, right, layout)
    result = result.reshape(output_shape)
    if output_permutation != tuple(range(len(output_permutation))):
        result = result.permute(output_permutation)
    return result


def _compiled_real_imag_einsum(
    equation: str, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    left_parts = torch.view_as_real(left.resolve_conj().resolve_neg())
    right_parts = torch.view_as_real(right.resolve_conj().resolve_neg())
    args = (
        left_parts[..., 0],
        left_parts[..., 1],
        right_parts[..., 0],
        right_parts[..., 1],
    )
    key = (
        equation,
        tuple(left.shape),
        tuple(right.shape),
        left.dtype,
        str(left.device),
    )
    kernel = _COMPILED_PAIR_CACHE.get(key)
    if kernel is None and hasattr(torch, "compile") and key not in _COMPILE_FAILURES:

        def eager(
            left_real: torch.Tensor,
            left_imag: torch.Tensor,
            right_real: torch.Tensor,
            right_imag: torch.Tensor,
        ) -> torch.Tensor:
            return _real_imag_eager(
                equation, left_real, left_imag, right_real, right_imag
            )

        kernel = torch.compile(
            eager,
            fullgraph=True,
            dynamic=False,
            mode="max-autotune-no-cudagraphs",
        )
        _COMPILED_PAIR_CACHE[key] = kernel
    if kernel is None:
        pair = _real_imag_eager(equation, *args)
    else:
        try:
            from torch._dynamo import config

            limit = max(int(config.recompile_limit), 4 * len(_COMPILED_PAIR_CACHE), 64)
            with config.patch(
                recompile_limit=limit,
                accumulated_recompile_limit=max(
                    int(config.accumulated_recompile_limit), limit
                ),
            ):
                pair = kernel(*args)
        except Exception:
            _COMPILED_PAIR_CACHE.pop(key, None)
            _COMPILE_FAILURES.add(key)
            pair = _real_imag_eager(equation, *args)
    return torch.view_as_complex(pair.contiguous())


def complex_einsum_pair(
    equation: str,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    compile_cuda: bool = True,
) -> torch.Tensor:
    """Contract two tensors without placing complex operators in the compiled graph.

    The fused layout BMM runs only for the exact shapes its build declares, on a
    CUDA device, at ``complex64``, and without a gradient requirement. Everywhere
    else this returns the explicit `_pair_contraction`, which is native
    ``torch.einsum`` with a canonical-layout fallback for the ranks einsum
    refuses; native einsum is the Simulation-owned semantic authority and test
    oracle rather than a cataloged kernel, so it must stay installable and
    runnable without Triton, FlagTree, Torch-FL, or a native extension.
    """

    supported_shapes = _FUSED_LAYOUT_BMM_SHAPES_BY_EQUATION.get(equation)
    if supported_shapes is not None and (
        left.requires_grad
        or right.requires_grad
        or left.shape != supported_shapes[0]
        or right.shape != supported_shapes[1]
    ):
        return _pair_contraction(equation, left, right)
    if not (left.is_complex() and right.is_complex()):
        return torch.einsum(equation, left, right)
    if not left.is_cuda:
        # The fused layout rollout was measured on CUDA.
        return _pair_contraction(equation, left, right)
    if left.is_conj() or right.is_conj():
        # Preserve lazy conjugation for reverse-mode capacity: resolving a
        # multi-GiB operand would create a full-size temporary before the
        # contraction output is allocated.
        return _pair_contraction(equation, left, right)
    if left.dtype != torch.complex64 or right.dtype != torch.complex64:
        # The high-precision eager path avoids full-size layout copies.
        return _pair_contraction(equation, left, right)
    if not _layout_bmm_signature_supported(equation, left, right):
        return _pair_contraction(equation, left, right)
    layout = _canonical_bmm_layout(equation, left, right)
    if layout is not None:
        if _layout_bmm_dispatch_supported(equation, left, right, layout):
            from .complex_bmm import _layout_complex_bmm_implementation

            implementation = _layout_complex_bmm_implementation(left, right)
            if implementation is not None:
                return _fused_layout_bmm(left, right, layout, implementation)
        return _pair_contraction(equation, left, right)
    if not compile_cuda:
        # Callers can suppress shape-specialized torch.compile kernels without
        # disabling the bounded-specialization fused canonical BMM path above.
        return _pair_contraction(equation, left, right)
    return _compiled_real_imag_einsum(equation, left, right)


def kernel_cache_summary() -> dict[str, int]:
    return {
        "compiled_pair_kernels": len(_COMPILED_PAIR_CACHE),
        "canonical_bmm_kernels": sum(
            int(key[0] == "canonical_bmm") for key in _COMPILED_PAIR_CACHE
        ),
        "equation_kernels": sum(
            int(key[0] != "canonical_bmm") for key in _COMPILED_PAIR_CACHE
        ),
        "compile_failures": len(_COMPILE_FAILURES),
        "canonical_layouts": sum(
            layout is not None for layout in _CANONICAL_LAYOUT_CACHE.values()
        ),
        "noncanonical_layouts": sum(
            layout is None for layout in _CANONICAL_LAYOUT_CACHE.values()
        ),
        "materialization_decisions": len(_LAYOUT_MATERIALIZATION_CACHE),
    }


def clear_kernel_caches() -> None:
    """Clear the specialized kernel and canonical-layout caches."""

    _COMPILED_PAIR_CACHE.clear()
    _COMPILE_FAILURES.clear()
    _CANONICAL_LAYOUT_CACHE.clear()
    _LAYOUT_MATERIALIZATION_CACHE.clear()


__all__ = ["clear_kernel_caches", "complex_einsum_pair", "kernel_cache_summary"]
