"""Forward dense operators with one matrix for each state row."""

from __future__ import annotations

from typing import Literal

import torch

from . import _double, _double_single, _single

DoubleSingle = tuple[torch.Tensor, torch.Tensor]


def apply(
    state: torch.Tensor | DoubleSingle,
    matrix: torch.Tensor | DoubleSingle,
    *,
    bit_positions: tuple[int, ...],
    compute_dtype: torch.dtype | None = None,
    accumulation_dtype: torch.dtype | None = None,
    arithmetic: Literal["native", "double_single"] | None = None,
) -> torch.Tensor | DoubleSingle:
    """Apply one dense matrix per state row on one or two local bits.

    Bit zero is the least significant state-index bit. The tuple gives matrix
    basis order, most significant first. This operation allocates its result,
    uses the current CUDA stream, and supports contiguous inputs without
    gradient tracking. Native complex128 uses FP64 products and accumulation;
    native complex64 uses FP32 products and defaults to FP32 accumulation.

    A pair of complex64 tensors represents normalized Double-Single high and
    low words. Pair inputs return a pair. Explicit Double-Single arithmetic
    on ordinary complex64 inputs rounds the output to complex64. Both modes
    require finite inputs within the FP32 product and accumulation range.
    """
    if len(bit_positions) not in (1, 2):
        raise ValueError("expected one or two bit positions")
    two_bits = len(bit_positions) == 2
    if isinstance(state, tuple) and isinstance(matrix, tuple):
        if len(state) != 2 or len(matrix) != 2:
            raise ValueError("Double-Single operands require high and low words")
        if arithmetic not in (None, "double_single") or (
            compute_dtype not in (None, torch.float32)
            or accumulation_dtype not in (None, torch.float32)
        ):
            raise ValueError("Double-Single words require FP32 arithmetic")
        split_launcher = (
            _double_single.apply_double_single_split_2q
            if two_bits
            else _double_single.apply_double_single_split_1q
        )
        return split_launcher(state, matrix, *bit_positions)
    if not isinstance(state, torch.Tensor) or not isinstance(matrix, torch.Tensor):
        raise ValueError("state and matrix must use the same representation")

    if arithmetic == "double_single":
        if compute_dtype not in (None, torch.float32) or accumulation_dtype not in (
            None,
            torch.float32,
        ):
            raise ValueError("Double-Single requires FP32 arithmetic")
        launcher = (
            _double_single.apply_double_single_2q
            if two_bits
            else _double_single.apply_double_single_1q
        )
        return launcher(state, matrix, *bit_positions)
    if arithmetic not in (None, "native"):
        raise ValueError("unsupported batched matrix arithmetic")
    if state.dtype == torch.complex128:
        if compute_dtype not in (None, torch.float64) or accumulation_dtype not in (
            None,
            torch.float64,
        ):
            raise ValueError("complex128 requires FP64 products and accumulation")
        launcher = _double.apply_fp64_2q if two_bits else _double.apply_fp64_1q
        return launcher(state, matrix, *bit_positions)
    if compute_dtype not in (None, torch.float32):
        raise ValueError("complex64 products require FP32")
    if accumulation_dtype == torch.float64:
        launcher = (
            _double.apply_fp64_accum_2q if two_bits else _double.apply_fp64_accum_1q
        )
        return launcher(state, matrix, *bit_positions)
    if accumulation_dtype not in (None, torch.float32):
        raise ValueError("complex64 accumulation requires FP32 or FP64")
    single = _single.apply_2q if two_bits else _single.apply_1q
    return single(state, matrix, *bit_positions)


__all__ = ("apply",)
