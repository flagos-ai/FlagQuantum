"""Operand and arithmetic requirements for standalone Triton entry points."""

from __future__ import annotations

import torch


def require_complex_operands(reference: torch.Tensor, *operands: torch.Tensor) -> None:
    """Require strided, same-device complex tensors without promotion."""
    if reference.dtype not in (torch.complex64, torch.complex128):
        raise ValueError("expected complex64 or complex128 operands")
    for operand in (reference, *operands):
        if operand.layout != torch.strided:
            raise ValueError("expected strided operands")
        if operand.device != reference.device or operand.dtype != reference.dtype:
            raise ValueError("operands must share one device and dtype")


def require_fp32_kernel(
    reference: torch.Tensor, *, compute_dtype: torch.dtype | None
) -> None:
    """Reject an explicit compute dtype when no certified launcher can use it."""
    if compute_dtype is not None and (
        compute_dtype != torch.float32
        or reference.dtype != torch.complex64
        or not reference.is_cuda
    ):
        raise ValueError(
            "explicit precision is limited to FP32 on CUDA complex64 operands"
        )
