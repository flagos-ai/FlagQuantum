"""Lower regular training pairs to batched matrix products."""

from contextvars import ContextVar
from functools import lru_cache
from math import prod
from typing import NamedTuple

import torch

from flagquantum.compute.local.pytorch import cuda_device_capability
from flagquantum.simulation.kernels.real_imag import (
    _canonical_bmm_layout_by_labels,
    complex_einsum_pair,
)
from flagquantum.simulation.tensor_network.stages import _split_k_pullback


class _Layout(NamedTuple):
    left: tuple[int, ...] | None
    right: tuple[int, ...] | None
    lhs: tuple[int, int, int]
    rhs: tuple[int, int, int]
    output: tuple[int, ...]
    order: tuple[int, ...] | None


def _permutation(axes: tuple[int, ...]) -> tuple[int, ...] | None:
    return None if axes == tuple(range(len(axes))) else axes


@lru_cache(maxsize=2048)
def _layout(equation: str, left: torch.Size, right: torch.Size) -> _Layout | None:
    inputs, output = equation.split("->")
    a, b = inputs.split(",")
    rank = max(len(a), len(b), len(output))
    if (
        0 in left
        or 0 in right
        or rank > 26
        or (
            rank == 26
            and not all(d == 2 for d in (*left, *right))
            and not (a[:1] == b[:1] == output[:1] and left[0] == right[0] == 2)
        )
        or len(set(output)) != len(output)
        or not set(output).issubset(a + b)
    ):
        return None
    layout = _canonical_bmm_layout_by_labels(a, b, output, left, right)
    if layout is None:
        return None
    x, y, (batch, m, n), shape, axes, groups = layout
    k = prod(groups[2])
    return _Layout(
        _permutation(x),
        _permutation(y),
        (batch, m, k),
        (batch, k, n),
        shape,
        _permutation(axes),
    )


def cpu_pair(
    equation: str,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    compile_cuda: bool = False,
) -> torch.Tensor:
    """Use the same logical layout for contiguous, expanded and conjugate views."""
    layout = _layout(equation, left.shape, right.shape)
    if layout is None:
        return complex_einsum_pair(equation, left, right, compile_cuda=compile_cuda)
    if layout.left is not None:
        left = left.permute(layout.left)
    if layout.right is not None:
        right = right.permute(layout.right)
    result = torch.bmm(left.reshape(layout.lhs), right.reshape(layout.rhs)).view(
        layout.output
    )
    return result.permute(layout.order) if layout.order is not None else result


def _inverse(axes: tuple[int, ...] | None) -> tuple[int, ...] | None:
    return None if axes is None else tuple(axes.index(i) for i in range(len(axes)))


# Only enabled while recording normalized grid training contractions.
_grid_three_m: ContextVar[bool] = ContextVar("grid_three_m", default=False)


def _three_m_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Gauss complex multiplication using three real GEMMs during replay."""
    # Form the sum product first so neither temporary sum overlaps x and y.
    z = torch.bmm(a.real + a.imag, b.real + b.imag)
    x = torch.bmm(a.real.contiguous(), b.real.contiguous())
    y = torch.bmm(a.imag.contiguous(), b.imag.contiguous())
    z.sub_(x).sub_(y)
    return torch.complex(x.sub_(y), z)


def _wide_row_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Specialize large replay products on measured GPU layouts."""
    if (
        _grid_three_m.get()
        and a.dtype == torch.complex128
        and not torch.is_grad_enabled()
    ):
        batch, m, k = a.shape
        n = b.shape[2]
        # Bound temporary storage and amortize real/imaginary packing.
        if (
            min(m, k, n) >= 64
            and batch * m * k * n >= 2**26
            and batch * max(m * k, k * n, m * n) <= 2**24
        ):
            return _three_m_product(a, b)
    if (
        a.is_cuda
        and a.dtype == torch.complex128
        and a.shape == (2, 256, 256)
        and b.shape == (2, 256, 131072)
        and b.is_contiguous()
        and not b.is_conj()
        and (a.mT.is_contiguous() if a.is_conj() else a.is_contiguous())
        and not torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and cuda_device_capability(a.device) == (8, 0)
    ):
        # Each mm writes into its own final slot. Stacking the two results
        # would allocate and copy another GiB during graph capture.
        out = torch.empty_like(b)
        for i in range(2):
            torch.mm(a[i], b[i], out=out[i])
        return out
    return torch.bmm(a, b)


def _tape_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Avoid the slow SM80 FP64 GEMM selection for wide, shallow products.

    Batching four disjoint row blocks shares B via a zero stride. Neither
    the reduction dimension nor the matrix layouts saved for backward change.
    Restrict this to the measured contiguous power-of-two layouts.
    """
    if (
        a.is_cuda
        and a.dtype == torch.float64
        and a.shape[0] == 1
        and b.shape[2] == 8192
        and a.shape[1:] in ((2048, 256), (2048, 512), (4096, 256))
        and a.is_contiguous()
        and b.is_contiguous()
        and not torch.are_deterministic_algorithms_enabled()
        and cuda_device_capability(a.device) == (8, 0)
    ):
        return _row_batched_product(a, b)
    return _wide_row_product(a, b)


def _row_batched_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    _, rows, inner = a.shape
    left = a.view(4, rows // 4, inner)
    return torch.bmm(left, b.expand(4, -1, -1)).view(1, rows, b.shape[2])


def matrix_pair_with_tape(
    equation: str, left: torch.Tensor, right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Retain the matrix layouts needed by both adjoint products.

    Restore logical axes as views of the actual bmm operands. Replacing the
    tape entries releases the original storage when a reshape made a copy.
    """
    layout = _layout(equation, left.shape, right.shape)
    if layout is None or layout.lhs[2] == 1:
        return (
            complex_einsum_pair(equation, left, right, compile_cuda=False),
            left,
            right,
        )

    def operand(
        tensor: torch.Tensor,
        axes: tuple[int, ...] | None,
        shape: tuple[int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ordered = tensor if axes is None else tensor.permute(axes)
        matrix = ordered.reshape(shape)
        saved = matrix.view(ordered.shape)
        undo = _inverse(axes)
        return matrix, saved if undo is None else saved.permute(undo)

    a, saved_left = operand(left, layout.left, layout.lhs)
    b, saved_right = operand(right, layout.right, layout.rhs)
    result = _tape_product(a, b).view(layout.output)
    if layout.order is not None:
        result = result.permute(layout.order)
    return result, saved_left, saved_right


class _Pullback(NamedTuple):
    forward: _Layout
    seed: tuple[int, ...] | None
    shape: tuple[int, int, int]
    left: tuple[int, ...]
    right: tuple[int, ...]
    undo_left: tuple[int, ...] | None
    undo_right: tuple[int, ...] | None


@lru_cache(maxsize=2048)
def _pullback_layout(
    equation: str, other: str, seed: torch.Size, left: torch.Size, right: torch.Size
) -> _Pullback | None:
    inputs, a = equation.split("->")
    out, b = inputs.split(",")
    # Each equation can use its own alphabet. Check that the second
    # describes the other derivative of the same forward contraction.
    other_inputs, right_labels = other.split("->")
    left_labels, seed_labels = other_inputs.split(",")
    if (len(a), len(out), len(b)) != (
        len(left_labels),
        len(seed_labels),
        len(right_labels),
    ):
        return None
    source = a + out + b
    target = left_labels + seed_labels + right_labels
    pairs = set(zip(source, target, strict=True))
    if not len(set(source)) == len(pairs) == len(set(target)):
        return None
    layout = _layout(f"{a},{b}->{out}", left, right)
    if layout is None:
        return None
    order = layout.order
    if seed != (
        layout.output if order is None else tuple(layout.output[i] for i in order)
    ):
        return None
    return _Pullback(
        layout,
        _inverse(order),
        (layout.lhs[0], layout.lhs[1], layout.rhs[2]),
        left if layout.left is None else tuple(left[i] for i in layout.left),
        right if layout.right is None else tuple(right[i] for i in layout.right),
        _inverse(layout.left),
        _inverse(layout.right),
    )


# Measured right-adjoint shapes (M, K, N). Use the same 16 MiB partial
# buffer as the square case, reducing the number of splits as M*N grows.
_RIGHT_SPLITS = {
    (1024, 4096, 64): 16,
    (1024, 4096, 128): 8,
    (1024, 8192, 128): 8,
    (1024, 65536, 128): 8,
    (512, 32768, 128): 16,
    (256, 16384, 1024): 4,
}


# Two local rows leave few output tiles in these long reductions. The
# value is the number of K partitions per row, capped at 16 MiB of partials.
_PAIRED_LEFT_SPLITS = {
    (8, 131072, 8): 256,
    (32, 65536, 64): 128,
    (128, 262144, 64): 128,
    (256, 131072, 256): 16,
    (512, 65536, 64): 32,
}
_PAIRED_RIGHT_SPLITS = {
    (64, 32768, 128): 64,
    (256, 131072, 128): 32,
    (256, 131072, 256): 16,
}


def _paired_splits(a: torch.Tensor, b: torch.Tensor) -> int | None:
    _, m, k = a.shape
    shape = (m, k, b.shape[2])
    if a.is_conj() and not b.is_conj() and a.mT.is_contiguous():
        # After a stage reduction the same seed may feed both rows.
        if b.is_contiguous() or (b.stride(0) == 0 and b[0].is_contiguous()):
            return _PAIRED_LEFT_SPLITS.get(shape)
    elif not a.is_conj() and b.is_conj() and a.is_contiguous() and b.mT.is_contiguous():
        return _PAIRED_RIGHT_SPLITS.get(shape)
    return None


def _adjoint_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Use split K only for measured SM80 complex128 adjoint layouts."""
    if (
        a.is_cuda
        and a.dtype == torch.complex128
        and a.shape[0] == 2
        and (splits := _paired_splits(a, b)) is not None
        and not torch.are_deterministic_algorithms_enabled()
        and cuda_device_capability(a.device) == (8, 0)
    ):
        # Keep split-K views strided within one row at a time. Flattening
        # rows and tiles together would copy the entire operand.
        return torch.cat(
            [_split_k_pullback(a[i : i + 1], b[i : i + 1], splits) for i in range(2)]
        )
    if a.is_cuda and a.dtype == torch.complex128 and a.shape[0] == 1:
        _, m, k = a.shape
        n = b.shape[2]
        square = m == n == 256 and k in (
            2048,
            4096,
            8192,
            16384,
            32768,
            65536,
            131072,
            262144,
        )
        parts = (8 if k == 2048 else 16) if square else _RIGHT_SPLITS.get((m, k, n))
        if (
            parts is not None
            and (
                (
                    a.is_contiguous()
                    and not a.is_conj()
                    and b.is_conj()
                    and b.mT.is_contiguous()
                )
                or (
                    square
                    and a.is_conj()
                    and a.mT.is_contiguous()
                    and not b.is_conj()
                    and b.is_contiguous()
                )
            )
            and not torch.are_deterministic_algorithms_enabled()
            and cuda_device_capability(a.device) == (8, 0)
        ):
            return _split_k_pullback(a, b, parts)
    return _wide_row_product(a, b)


def cpu_pullback(
    left_equation: str,
    right_equation: str,
    seed: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    compile_cuda: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Share the output seed layout for dA = G Bᴴ and dB = Aᴴ G."""
    spec = _pullback_layout(
        left_equation, right_equation, seed.shape, left.shape, right.shape
    )
    if spec is not None:
        layout = spec.forward
        if layout.left is not None:
            left = left.permute(layout.left)
        if layout.right is not None:
            right = right.permute(layout.right)
        if spec.seed is not None:
            seed = seed.permute(spec.seed)
        grad = seed.reshape(spec.shape)
        lhs, rhs = left.reshape(layout.lhs).mH, right.reshape(layout.rhs).mH
        # A unit contraction dimension is an outer product, with no sum.
        # Avoid initializing GEMM for these common scalar and vector seeds.
        left_grad = (
            grad * rhs if grad.shape[2] == 1 else _adjoint_product(grad, rhs)
        ).view(spec.left)
        right_grad = (
            lhs * grad if grad.shape[1] == 1 else _adjoint_product(lhs, grad)
        ).view(spec.right)
        return (
            left_grad if spec.undo_left is None else left_grad.permute(spec.undo_left),
            (
                right_grad
                if spec.undo_right is None
                else right_grad.permute(spec.undo_right)
            ),
        )
    return (
        cpu_pair(left_equation, seed, right.conj(), compile_cuda=compile_cuda),
        cpu_pair(right_equation, left.conj(), seed, compile_cuda=compile_cuda),
    )
