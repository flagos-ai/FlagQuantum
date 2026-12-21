"""Batched projection through a fixed complex left singular basis."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


class _Context(Protocol):
    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...
    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


@jit
def _pullback(
    basis: tl.tensor,
    grad: tl.tensor,
    output: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    rank: tl.constexpr,
    block: tl.constexpr,
) -> None:
    # Each program writes a tile of U_r @ grad without forming a conjugate.
    sample = tl.program_id(1)
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < rows * cols
    row = i // cols
    col = i % cols
    re = tl.full((block,), 0.0, tl.float32)
    im = tl.full((block,), 0.0, tl.float32)
    for k in tl.static_range(rank):
        a = 2 * ((sample * rows + row) * rank + k)
        b = 2 * ((sample * rank + k) * cols + col)
        ar = tl.load(basis + a, valid, 0.0)
        ai = tl.load(basis + a + 1, valid, 0.0)
        br = tl.load(grad + b, valid, 0.0)
        bi = tl.load(grad + b + 1, valid, 0.0)
        re += ar * br - ai * bi
        im += ar * bi + ai * br
    j = 2 * (sample * rows * cols + i)
    tl.store(output + j, re, valid)
    tl.store(output + j + 1, im, valid)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _Context, basis: torch.Tensor, matrix: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(basis)
        return basis.mH @ matrix

    @staticmethod
    def backward(ctx: _Context, grad: torch.Tensor) -> tuple[None, torch.Tensor]:
        (basis,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            return None, basis @ grad
        rows, rank = basis.shape[-2:]
        cols = grad.shape[-1]
        result = grad.new_empty((*grad.shape[:-2], rows, cols))
        with torch.accelerator.device_index(grad.device.index):
            _pullback[(triton.cdiv(rows * cols, 128), grad.shape[0] * grad.shape[1])](
                torch.view_as_real(basis.resolve_conj().resolve_neg().contiguous()),
                torch.view_as_real(grad.resolve_conj().resolve_neg().contiguous()),
                torch.view_as_real(result),
                rows,
                cols,
                rank,
                128,
            )
        return None, result


def frozen_projection(basis: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Project [bond, batch, rows, cols] with an explicitly frozen basis."""
    if (
        basis.requires_grad
        or not matrix.is_cuda
        or basis.device != matrix.device
        or basis.dtype != torch.complex64
        or matrix.dtype != basis.dtype
        or basis.ndim != 4
        or matrix.ndim != 4
        or basis.shape[:-1] != matrix.shape[:-1]
        or not matrix.numel()
        or matrix.shape[0] * matrix.shape[1] > 65535
        or max(matrix.shape[-2:]) > 32
        or not 0 < basis.shape[-1] <= 16
    ):
        raise ValueError("Expected small CUDA complex64 matrices and fixed bases")
    apply: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = _Projection.apply
    return apply(basis, matrix)


__all__ = ["frozen_projection"]
