"""Materialize two indexed amplitude tables directly into a CUDA statevector."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["low_bits"])
def _materialize_indexed_product(
    left, right, index_map, output, low_bits, block: tl.constexpr
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    half = 1 << low_bits
    low = tl.load(index_map + (index & (half - 1))).to(tl.uint32)
    high = tl.load(index_map + half + (index >> low_bits)).to(tl.uint32)
    packed = low | high
    a = 2 * (packed & 0xFFFF)
    b = 2 * (packed >> 16)
    ar = tl.load(left + a)
    ai = tl.load(left + a + 1)
    br = tl.load(right + b)
    bi = tl.load(right + b + 1)
    tl.store(output + 2 * index, ar * br - ai * bi)
    tl.store(output + 2 * index + 1, ar * bi + ai * br)


@triton.jit(do_not_specialize=["low_bits"])
def _expand_indexed_state(compact, index_map, output, low_bits, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    half = 1 << low_bits
    low = tl.load(index_map + (index & (half - 1)))
    high = tl.load(index_map + half + (index >> low_bits))
    amplitude = tl.load(compact + (low | high))
    tl.store(output + index, amplitude, cache_modifier=".cs")


@triton.jit(do_not_specialize=["low_bits"])
def _materialize_wide_indexed_product(
    left, right, index_map, output, low_bits, block: tl.constexpr
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    half = 1 << low_bits
    low = tl.load(index_map + (index & (half - 1))).to(tl.uint32)
    high = tl.load(index_map + half + (index >> low_bits)).to(tl.uint32)
    packed = low | high
    a = 2 * (packed & 0xFFFF)
    b = 2 * (packed >> 16)
    ar = tl.load(left + a)
    ai = tl.load(left + a + 1)
    br = tl.load(right + b)
    bi = tl.load(right + b + 1)
    output_index = 2 * index.to(tl.int64)
    tl.store(output + output_index, ar * br - ai * bi)
    tl.store(output + output_index + 1, ar * bi + ai * br)
