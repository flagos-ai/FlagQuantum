"""Batched trainable RZ @ RY matrices and their real-angle pullback."""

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
    angles: tl.tensor,
    ry_grad: tl.tensor,
    rz_grad: tl.tensor,
    output: tl.tensor,
    count: tl.tensor,
    block: tl.constexpr,
) -> None:
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    # Follow the primitive VJP order. Combining the two phase rows before
    # differentiating can turn cancellation error into a large Adam update.
    y = tl.load(angles + 2 * i, valid, 0.0) * 0.5
    z = tl.load(angles + 2 * i + 1, valid, 0.0) * 0.5
    offset = 8 * i
    dc = tl.load(ry_grad + offset, valid, 0.0) + tl.load(
        ry_grad + offset + 6, valid, 0.0
    )
    ds = tl.load(ry_grad + offset + 4, valid, 0.0) - tl.load(
        ry_grad + offset + 2, valid, 0.0
    )
    dy = ds * tl.cos(y) - dc * tl.sin(y)
    neg = tl.load(rz_grad + offset + 1, valid, 0.0) * tl.cos(-z)
    neg -= tl.load(rz_grad + offset, valid, 0.0) * tl.sin(-z)
    pos = tl.load(rz_grad + offset + 7, valid, 0.0) * tl.cos(z)
    pos -= tl.load(rz_grad + offset + 6, valid, 0.0) * tl.sin(z)
    dz = pos - neg
    tl.store(output + 2 * i, dy * 0.5, valid)
    tl.store(output + 2 * i + 1, dz * 0.5, valid)


class _Rotations(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _RotationContext, angles: torch.Tensor) -> torch.Tensor:
        count = angles.numel() // 2
        result = angles.new_empty((*angles.shape[:-1], 2, 2), dtype=torch.complex64)
        with torch.accelerator.device_index(angles.device.index):
            _rotation_forward[(triton.cdiv(count, 128),)](
                angles.resolve_neg().contiguous(),
                torch.view_as_real(result),
                count,
                128,
            )
        ctx.save_for_backward(angles)
        return result

    @staticmethod
    def backward(ctx: _RotationContext, grad: torch.Tensor) -> torch.Tensor:
        (angles,) = ctx.saved_tensors
        rows = angles.reshape(-1, 2)
        # Reconstruct the real-angle factors in the forward gate order.
        y = rows[:, :1] / 2
        c, sine = torch.cos(y), torch.sin(y)
        ry = (
            torch.cat((c, -sine, sine, c), dim=-1).reshape(-1, 2, 2).to(torch.complex64)
        )
        z = rows[:, 1:] * 0.5
        neg = torch.complex(torch.cos(-z), torch.sin(-z))
        pos = torch.complex(torch.cos(z), torch.sin(z))
        zero = torch.zeros_like(neg)
        rz = torch.cat((neg, zero, zero, pos), dim=-1).reshape(-1, 2, 2)
        upstream = grad.reshape(-1, 2, 2)
        if torch.is_grad_enabled():
            return torch.autograd.grad(
                torch.bmm(rz, ry), angles, upstream, create_graph=True
            )[0]
        # Match the two complex matrix products used by bmm backward.
        ry_grad = torch.bmm(rz.mH, upstream)
        rz_grad = torch.bmm(upstream, ry.mH)
        count = rows.shape[0]
        result = torch.empty_like(angles, memory_format=torch.contiguous_format)
        with torch.accelerator.device_index(angles.device.index):
            _rotation_backward[(triton.cdiv(count, 128),)](
                angles.resolve_neg().contiguous(),
                torch.view_as_real(ry_grad),
                torch.view_as_real(rz_grad),
                result,
                count,
                128,
                enable_fp_fusion=False,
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
    apply: Callable[[torch.Tensor], torch.Tensor] = _Rotations.apply
    return apply(angles)


__all__ = ["trainable_rotations"]
