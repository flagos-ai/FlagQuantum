"""Fixed ABIs for sharded Triton forward passes. Gate parameters stay live."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from ..gate_jit import (
    _complex64_local_1q_kernel,
    _complex64_local_cx_kernel,
    _complex64_transpose_1q_kernel,
)
from ..tiles.inplace import _pack_complex, _unpack_complex
from .jit import _rotate

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["size", "bit"])
def _single(
    state: tl.tensor, matrix: tl.tensor, size: tl.tensor, bit: tl.tensor
) -> None:
    _complex64_local_1q_kernel(state, matrix, state, size // 2, 1, size, bit, 256)


@jit(do_not_specialize=["size", "bit", "value"])
def _transpose(
    state: tl.tensor,
    received: tl.tensor,
    matrix: tl.tensor,
    size: tl.tensor,
    bit: tl.tensor,
    value: tl.tensor,
) -> None:
    _complex64_transpose_1q_kernel(
        state, received, matrix, size // 2, 1, size, bit, value, 256
    )


@jit(do_not_specialize=["size", "control", "target"])
def _cx(
    state: tl.tensor, size: tl.tensor, control: tl.tensor, target: tl.tensor
) -> None:
    _complex64_local_cx_kernel(state, size // 2, 1, size, control, target, 256)


@jit(do_not_specialize=["length"])
def _network(
    state: tl.tensor,
    output: tl.tensor,
    controls: tl.tensor,
    targets: tl.tensor,
    length: tl.tensor,
) -> None:
    dst = tl.program_id(0) * 256 + tl.arange(0, 256)
    src = dst
    for i in range(length):
        c = tl.load(controls + length - 1 - i)
        t = tl.load(targets + length - 1 - i)
        src = src ^ (((src >> c) & 1) << t)
    tl.store(output + dst, tl.load(state + src))


@jit(do_not_specialize=["b0", "b1", "b2", "b3", "length", "x0", "x1", "x2", "x3"])
def _rotations(
    state: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    output: tl.tensor,
    controls: tl.tensor,
    targets: tl.tensor,
    b0: tl.tensor,
    b1: tl.tensor,
    b2: tl.tensor,
    b3: tl.tensor,
    length: tl.tensor,
    x0: tl.tensor,
    x1: tl.tensor,
    x2: tl.tensor,
    x3: tl.tensor,
    width: tl.constexpr,
    gather: tl.constexpr,
) -> None:
    _rotate(
        state,
        m0,
        m1,
        m2,
        m3,
        b0,
        b1,
        b2,
        b3,
        width,
        128,
        output,
        controls,
        targets,
        length,
        x0,
        x1,
        x2,
        x3,
        gather,
    )


@jit(do_not_specialize=["bits", "ordered"])
def _dense_word(
    state: tl.tensor, matrix: tl.tensor, bits: tl.tensor, ordered: tl.tensor
) -> None:
    # The host supplies one exact 16 by 16 product, regardless of gate order.
    group = tl.program_id(0) * 64 + tl.arange(0, 64)
    lanes = tl.arange(0, 16)
    offsets = tl.full((16,), 0, tl.int32)
    for j in tl.static_range(4):
        bit = (bits >> (5 * j)) & 31
        mask = (1 << ((ordered >> (5 * j)) & 31)) - 1
        group = (group & mask) | ((group & ~mask) << 1)
        offsets |= ((lanes >> (3 - j)) & 1) << bit
    address = offsets[:, None] | group[None, :]
    re, im = _unpack_complex(tl.load(state + address))
    mr, mi = _unpack_complex(tl.load(matrix + lanes[:, None] * 16 + lanes[None, :]))
    r = tl.dot(mr, re, input_precision="ieee") - tl.dot(mi, im, input_precision="ieee")
    t = tl.dot(mr, im, input_precision="ieee") + tl.dot(mi, re, input_precision="ieee")
    tl.debug_barrier()
    tl.store(state + address, _pack_complex(r, t))
