"""Write both branches of a controlled MPS bond in a single launch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .._precision import require_complex_operands

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _expand(
    source: tl.tensor,
    phases: tl.tensor,
    output: tl.tensor,
    count: tl.constexpr,
    right: tl.constexpr,
    left_endpoint: tl.constexpr,
    mode: tl.constexpr,
    phase_stride: tl.constexpr,
    stride_l: tl.constexpr,
    stride_s: tl.constexpr,
    stride_r: tl.constexpr,
    block: tl.constexpr,
) -> None:
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    physical = (i // right) % 2
    # One-site contractions often leave the physical index outermost.
    # Read the actual strides directly, writing both branches contiguously.
    index = i.to(tl.int64)
    src = (
        (index // (2 * right)) * stride_l
        + ((index // right) % 2) * stride_s
        + (index % right) * stride_r
    )
    re = tl.load(source + src, mask=valid, other=0.0)
    im = tl.load(source + src + 1, mask=valid, other=0.0)
    if left_endpoint:
        first = i + (i // right) * right
        second = first + right
    else:
        first = i
        second = i + count
    if mode == 0:
        # Control projectors.
        a = tl.where(physical == 0, re, 0.0)
        b = tl.where(physical == 0, im, 0.0)
        c = tl.where(physical == 1, re, 0.0)
        d = tl.where(physical == 1, im, 0.0)
    elif mode == 1:
        # CX target. Change the destination instead of reloading the input.
        if left_endpoint:
            second += (1 - 2 * physical) * (2 * right)
        else:
            second += (1 - 2 * physical) * right
        a = re
        b = im
        c = re
        d = im
    elif mode == 2:
        a = re
        b = im
        c = tl.where(physical == 1, -re, re)
        d = tl.where(physical == 1, -im, im)
    else:
        # Matrix diagonal can be a strided view into the original 4x4 gate.
        p = 2 * physical.to(tl.int64) * phase_stride
        q = p + 4 * phase_stride
        x = tl.load(phases + p, mask=valid, other=0.0)
        y = tl.load(phases + p + 1, mask=valid, other=0.0)
        u = tl.load(phases + q, mask=valid, other=0.0)
        v = tl.load(phases + q + 1, mask=valid, other=0.0)
        a = re * x - im * y
        b = re * y + im * x
        c = re * u - im * v
        d = re * v + im * u
    tl.store(output + 2 * first, a, mask=valid)
    tl.store(output + 2 * first + 1, b, mask=valid)
    tl.store(output + 2 * second, c, mask=valid)
    tl.store(output + 2 * second + 1, d, mask=valid)


@jit
def _chain_interior(
    source: tl.tensor,
    phases: tl.tensor,
    output: tl.tensor,
    count: tl.constexpr,
    width_l: tl.constexpr,
    width_r: tl.constexpr,
    target_left: tl.constexpr,
    block: tl.constexpr,
) -> None:
    # Each input has two incoming target phases and one nonzero outgoing
    # projector. Write the two zero entries too, without clearing a buffer.
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    site = i // (2 * width_l * width_r)
    physical = (i // width_r) % 2
    row = i // (2 * width_r) + site * width_l
    base = (2 * row + physical) * (2 * width_r) + i % width_r
    re = tl.load(source + 2 * i, mask=valid, other=0.0)
    im = tl.load(source + 2 * i + 1, mask=valid, other=0.0)
    if target_left:
        incoming = width_r
        outgoing = 4 * width_l * width_r
    else:
        incoming = 4 * width_l * width_r
        outgoing = width_r
    for branch in tl.static_range(2):
        p = 2 * (4 * site + 2 * branch + physical)
        a = tl.load(phases + p, mask=valid, other=0.0)
        b = tl.load(phases + p + 1, mask=valid, other=0.0)
        pos = 2 * (base + branch * incoming + physical * outgoing)
        zero = 2 * (base + branch * incoming + (1 - physical) * outgoing)
        tl.store(output + pos, re * a - im * b, mask=valid)
        tl.store(output + pos + 1, re * b + im * a, mask=valid)
        tl.store(output + zero, 0.0, mask=valid)
        tl.store(output + zero + 1, 0.0, mask=valid)


def expand_site(
    site: torch.Tensor,
    *,
    control: bool,
    left: bool,
    gate: str,
    diagonal: torch.Tensor | None = None,
    project_opposite: bool = False,
) -> torch.Tensor:
    """Expand a strided site or a batch of directed diagonal interiors."""
    require_complex_operands(site, *(() if diagonal is None else (diagonal,)))
    if project_opposite:
        if (
            torch.is_grad_enabled()
            or not site.is_cuda
            or site.dtype != torch.complex64
            or site.ndim != 4
            or site.shape[2] != 2
            or not 0 < site.numel() < 2**28
            or control
            or diagonal is None
            or diagonal.shape != (site.shape[0], 4)
        ):
            raise ValueError(
                "Expected paired sites and four phases per diagonal target"
            )
        batch, width_l, _, width_r = site.shape
        result = site.new_empty((batch, 2 * width_l, 2, 2 * width_r))
        with torch.cuda.device(site.device):
            _chain_interior[(triton.cdiv(site.numel(), 256),)](
                torch.view_as_real(site.resolve_neg().resolve_conj().contiguous()),
                torch.view_as_real(diagonal.resolve_neg().resolve_conj().contiguous()),
                torch.view_as_real(result),
                site.numel(),
                width_l,
                width_r,
                left,
                256,
                num_warps=4,
            )
        return result
    if (
        torch.is_grad_enabled()
        or not site.is_cuda
        or site.dtype != torch.complex64
        or site.ndim != 4
        or site.shape[0] != 1
        or site.shape[2] != 2
        or not 0 < site.numel() < 2**29
    ):
        raise ValueError(
            "Expected a strided [1,L,2,R] CUDA complex64 site under no_grad"
        )
    if diagonal is not None and diagonal.numel() != 4:
        raise ValueError("Expected a four-element diagonal")
    if diagonal is None and gate not in ("cx", "cz"):
        raise ValueError("Expected CX, CZ or a diagonal")
    mode = 0 if control else 3 if diagonal is not None else 1 if gate == "cx" else 2
    parts = torch.view_as_real(site.resolve_neg().resolve_conj())
    phases = parts
    stride = 1
    if diagonal is not None and not control:
        flat = diagonal.reshape(4).resolve_neg().resolve_conj()
        phases = torch.view_as_real(flat)
        stride = flat.stride(0)
    shape = list(site.shape)
    shape[3 if left else 1] *= 2
    result = site.new_empty(shape)
    block = 256
    with torch.cuda.device(site.device):
        _expand[(triton.cdiv(site.numel(), block),)](
            parts,
            phases,
            torch.view_as_real(result),
            site.numel(),
            site.shape[3],
            left,
            mode,
            stride,
            parts.stride(1),
            parts.stride(2),
            parts.stride(3),
            block,
            num_warps=4,
        )
    return result


__all__ = ["expand_site"]
