"""Apply ordered reversible masks to independent sparse basis labels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _permute(
    labels: tl.tensor,
    masks: tl.tensor,
    output: tl.tensor,
    size: int,
    gates: int,
    block: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < size
    word = tl.load(labels + offsets, valid, 0)
    for i in range(gates):
        control = tl.load(masks + 2 * i)
        target = tl.load(masks + 2 * i + 1)
        word = tl.where((word & control) == control, word ^ target, word)
    tl.store(output + offsets, word, valid)


def apply_masks(labels: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Transform flat int64 labels by (control, target) rows in program order."""
    if (
        not labels.is_cuda
        or labels.device != masks.device
        or labels.dtype != torch.int64
        or masks.dtype != torch.int64
        or labels.ndim != 1
        or masks.ndim != 2
        or masks.size(1) != 2
        or not labels.is_contiguous()
        or not masks.is_contiguous()
        or labels.numel() > 65536
        or masks.size(0) > 100000
    ):
        raise ValueError("expected contiguous CUDA int64 labels and mask pairs")
    output = torch.empty_like(labels)
    if labels.numel():
        with torch.get_device_module(labels.device).device(labels.device):
            _permute[(triton.cdiv(labels.numel(), 64),)](
                labels,
                masks,
                output,
                labels.numel(),
                masks.size(0),
                block=64,
                num_warps=2,
            )
    return output


__all__ = ["apply_masks"]
