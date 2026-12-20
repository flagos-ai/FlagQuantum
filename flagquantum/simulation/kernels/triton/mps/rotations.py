"""Batched trainable RZ @ RY matrices and their real-angle pullback."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


class _RotationContext(Protocol):
    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...
    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


@jit
def _rotation_forward(
    angles: tl.tensor, matrices: tl.tensor, count: tl.tensor, block: tl.constexpr
) -> None:
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    y = tl.load(angles + 2 * i, valid, 0.0) * 0.5
    z = tl.load(angles + 2 * i + 1, valid, 0.0) * 0.5
    cy = tl.cos(y)
    sy = tl.sin(y)
    cz = tl.cos(z)
    sz = tl.sin(z)
    # Row-major real and imaginary parts of the two phase-weighted rows.
    tl.store(matrices + 8 * i, cy * cz, valid)
    tl.store(matrices + 8 * i + 1, -cy * sz, valid)
    tl.store(matrices + 8 * i + 2, -sy * cz, valid)
    tl.store(matrices + 8 * i + 3, sy * sz, valid)
    tl.store(matrices + 8 * i + 4, sy * cz, valid)
    tl.store(matrices + 8 * i + 5, sy * sz, valid)
    tl.store(matrices + 8 * i + 6, cy * cz, valid)
    tl.store(matrices + 8 * i + 7, cy * sz, valid)


@jit
def _rotation_backward(
    matrices: tl.tensor,
    grad: tl.tensor,
    output: tl.tensor,
    count: tl.tensor,
    block: tl.constexpr,
) -> None:
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    dy = tl.full((block,), 0.0, tl.float32)
    dz = tl.full((block,), 0.0, tl.float32)
    for k in tl.static_range(4):
        offset = 8 * i + 2 * k
        # d/dy swaps columns with opposite signs. d/dz multiplies the
        # upper and lower rows by -i/2 and i/2, respectively.
        adjacent = 8 * i + 2 * (k ^ 1)
        gr = tl.load(grad + offset, valid, 0.0)
        gi = tl.load(grad + offset + 1, valid, 0.0)
        yr = tl.load(matrices + adjacent, valid, 0.0)
        yi = tl.load(matrices + adjacent + 1, valid, 0.0)
        mr = tl.load(matrices + offset, valid, 0.0)
        mi = tl.load(matrices + offset + 1, valid, 0.0)
        dy += (1 - 2 * (k % 2)) * (gr * yr + gi * yi)
        dz += (1 - 2 * (k // 2)) * (gr * mi - gi * mr)
    tl.store(output + 2 * i, dy * 0.5, valid)
    tl.store(output + 2 * i + 1, dz * 0.5, valid)


class _Rotations(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _RotationContext, angles: torch.Tensor) -> torch.Tensor:
        count = angles.numel() // 2
        result = angles.new_empty((*angles.shape[:-1], 2, 2), dtype=torch.complex64)
        with torch.cuda.device(angles.device):
            _rotation_forward[(triton.cdiv(count, 128),)](
                angles.resolve_neg().contiguous(),
                torch.view_as_real(result),
                count,
                128,
            )
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx: _RotationContext, grad: torch.Tensor) -> torch.Tensor:
        (matrix,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Keep higher-order derivatives connected to the saved output.
            dy = torch.stack((matrix[..., 1], -matrix[..., 0]), dim=-1)
            dz = torch.stack((-1j * matrix[..., 0, :], 1j * matrix[..., 1, :]), dim=-2)
            return (
                torch.stack(
                    [(grad.conj() * d).real.sum((-2, -1)) for d in (dy, dz)], -1
                )
                * 0.5
            )
        count = matrix.numel() // 4
        result = matrix.new_empty((*matrix.shape[:-2], 2), dtype=torch.float32)
        with torch.cuda.device(matrix.device):
            _rotation_backward[(triton.cdiv(count, 128),)](
                torch.view_as_real(matrix),
                torch.view_as_real(grad.resolve_conj().resolve_neg().contiguous()),
                result,
                count,
                128,
            )
        return result


def trainable_rotations(angles: torch.Tensor) -> torch.Tensor:
    """Map [pairs,batch,2] real angles to differentiable complex gate matrices."""
    if (
        not angles.is_cuda
        or angles.dtype != torch.float32
        or angles.ndim != 3
        or angles.shape[-1] != 2
        or not 0 < angles.numel() < 2**29
    ):
        raise ValueError("Expected CUDA float32 angles of shape [pairs,batch,2]")
    return cast(torch.Tensor, _Rotations.apply(angles))


__all__ = ["trainable_rotations"]
