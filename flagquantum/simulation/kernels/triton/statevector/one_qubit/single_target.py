"""Matrix-free single-target gates. Controlled gates reuse the same formulas."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .._indexing import _insert_zero_bit
from .._validation import validate_angle_for_state, validate_inplace_state

if TYPE_CHECKING:
    from ..._jit import Kernel, jit
else:
    from triton import jit


@jit
def _h(ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor) -> tl.tuple:
    scale = 0.7071067811865476
    return (ar + br) * scale, (ai + bi) * scale, (ar - br) * scale, (ai - bi) * scale


def apply_h_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply H to a contiguous complex64 state, using LSB bit numbering."""
    return _apply_gate(state, (target_bit,), _h)


@jit
def _y(ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor) -> tl.tuple:
    return bi, -br, -ai, ar


def apply_y_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply Y = [[0, -i], [i, 0]], using LSB bit numbering."""
    return _apply_gate(state, (target_bit,), _y)


@jit
def _sqrt_x(
    ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor, sign: tl.constexpr
) -> tl.tuple:
    # SX = ((1+i) I + (1-i) X)/2. Its adjoint conjugates both coefficients.
    yr = ((ar + br) + sign * (bi - ai)) * 0.5
    yi = ((ai + bi) + sign * (ar - br)) * 0.5
    zr = ((ar + br) + sign * (ai - bi)) * 0.5
    zi = ((ai + bi) + sign * (br - ar)) * 0.5
    return yr, yi, zr, zi


@jit
def _sx(ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor) -> tl.tuple:
    return _sqrt_x(ar, ai, br, bi, 1.0)


def apply_sx_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply the principal square root of X, retaining its full phase."""
    return _apply_gate(state, (target_bit,), _sx)


@jit
def _sxdg(ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor) -> tl.tuple:
    return _sqrt_x(ar, ai, br, bi, -1.0)


def apply_sxdg_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply the adjoint of SX."""
    return _apply_gate(state, (target_bit,), _sxdg)


@jit
def _rx(
    ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor, theta: tl.tensor
) -> tl.tuple:
    c, s = libdevice.cos(theta * 0.5), libdevice.sin(theta * 0.5)
    return c * ar + s * bi, c * ai - s * br, c * br + s * ai, c * bi - s * ar


def apply_rx_inplace(
    state: torch.Tensor, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply exp(-i theta X/2); theta is a finite scalar or device FP32 tensor.

    Tensor angles have shape (), (1,), or (B,), for shared or per-sample angles.
    The state has shape (N,) or (B, N). Return the same tensor; no autograd.
    """
    return _apply_gate(state, (target_bit,), _rx, theta)


@jit
def _ry(
    ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor, theta: tl.tensor
) -> tl.tuple:
    c, s = libdevice.cos(theta * 0.5), libdevice.sin(theta * 0.5)
    return c * ar - s * br, c * ai - s * bi, s * ar + c * br, s * ai + c * bi


def apply_ry_inplace(
    state: torch.Tensor, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply exp(-i theta Y/2), with the same contract as apply_rx_inplace."""
    return _apply_gate(state, (target_bit,), _ry, theta)


@jit
def _u3(
    ar: tl.tensor,
    ai: tl.tensor,
    br: tl.tensor,
    bi: tl.tensor,
    theta: tl.tensor,
    phi: tl.tensor,
    lbd: tl.tensor,
) -> tl.tuple:
    c, s = libdevice.cos(theta * 0.5), libdevice.sin(theta * 0.5)
    cp, sp = libdevice.cos(phi), libdevice.sin(phi)
    cl, sl = libdevice.cos(lbd), libdevice.sin(lbd)
    # U3 = [[c, -exp(i*l)*s], [exp(i*p)*s, exp(i*(p+l))*c]].
    lr, li = cl * br - sl * bi, sl * br + cl * bi
    yr, yi = c * ar - s * lr, c * ai - s * li
    tr, ti = s * ar + c * lr, s * ai + c * li
    return yr, yi, cp * tr - sp * ti, sp * tr + cp * ti


def apply_u3_inplace(
    state: torch.Tensor,
    target_bit: int,
    theta: float | torch.Tensor,
    phi: float | torch.Tensor,
    lbd: float | torch.Tensor,
) -> torch.Tensor:
    """Apply U3(theta, phi, lambda), including the phase convention of its matrix.

    Each angle independently follows the scalar/(1,)/(B,) FP32 contract of RX.
    This also handles U3 instructions emitted by FlagQuantum's compiler.
    """
    return _apply_gate(state, (target_bit,), _u3, theta, phi, lbd)


def apply_u2_inplace(
    state: torch.Tensor,
    target_bit: int,
    phi: float | torch.Tensor,
    lbd: float | torch.Tensor,
) -> torch.Tensor:
    """Apply U2(phi, lambda) = U3(pi/2, phi, lambda)."""
    return _apply_gate(state, (target_bit,), _u3, math.pi / 2, phi, lbd)


@jit
def _load_angle(
    value: tl.tensor, batch: tl.tensor, is_tensor: tl.constexpr, batched: tl.constexpr
) -> tl.tensor:
    if is_tensor:
        angle = tl.load(value + (batch if batched else 0))
    else:
        angle = value.to(tl.float32)
    return angle


@jit
def _apply_gate_kernel(
    state: tl.tensor,
    angles: tl.tuple,
    tensor_angles: tl.constexpr,
    batched_angles: tl.constexpr,
    size: tl.constexpr,
    target: tl.constexpr,
    control: tl.constexpr,
    formula: tl.constexpr,
    block: tl.constexpr,
) -> None:
    pair = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = pair < size // 2
    i = _insert_zero_bit(pair, target) + batch * size
    j = i + (1 << target)
    ar = tl.load(state + 2 * i, valid, 0)
    ai = tl.load(state + 2 * i + 1, valid, 0)
    br = tl.load(state + 2 * j, valid, 0)
    bi = tl.load(state + 2 * j + 1, valid, 0)

    values: tl.tuple = ()
    for k in tl.static_range(len(angles)):
        values += (_load_angle(angles[k], batch, tensor_angles[k], batched_angles[k]),)
    yr, yi, zr, zi = formula(ar, ai, br, bi, *values)

    if control >= 0:
        # Preserve the original amplitudes wherever the control bit is zero.
        controlled = ((i >> control) & 1) != 0
        yr, yi = tl.where(controlled, yr, ar), tl.where(controlled, yi, ai)
        zr, zi = tl.where(controlled, zr, br), tl.where(controlled, zi, bi)
    tl.store(state + 2 * i, yr, valid)
    tl.store(state + 2 * i + 1, yi, valid)
    tl.store(state + 2 * j, zr, valid)
    tl.store(state + 2 * j + 1, zi, valid)


def _apply_gate(
    state: torch.Tensor,
    bits: tuple[int, ...],
    formula: Kernel,
    *angles: float | torch.Tensor,
) -> torch.Tensor:
    size, batch = validate_inplace_state(state, bits)
    values = tuple(validate_angle_for_state(angle, state) for angle in angles)
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        _apply_gate_kernel[(triton.cdiv(size // 2, 256), batch)](
            torch.view_as_real(state),
            values,
            tensor_angles=tuple(isinstance(v, torch.Tensor) for v in values),
            batched_angles=tuple(
                isinstance(v, torch.Tensor) and v.numel() > 1 for v in values
            ),
            size=size,
            target=bits[-1],
            control=bits[0] if len(bits) == 2 else -1,
            formula=formula,
            block=256,
            num_warps=4,
        )
    return state


__all__ = [
    "apply_h_inplace",
    "apply_y_inplace",
    "apply_sx_inplace",
    "apply_sxdg_inplace",
    "apply_rx_inplace",
    "apply_ry_inplace",
    "apply_u2_inplace",
    "apply_u3_inplace",
]
