"""Fixed ABIs for sharded Triton forward passes. Gate parameters stay live."""

import triton
import triton.language as tl

from .gate_jit import (
    _complex64_local_1q_kernel,
    _complex64_local_cx_kernel,
    _complex64_transpose_1q_kernel,
)
from .inplace_matrix import _pack_complex, _unpack_complex
from .shard_jit import _rotate


@triton.jit(do_not_specialize=["size", "bit"])
def _single(state, matrix, size, bit):
    _complex64_local_1q_kernel(state, matrix, state, size // 2, 1, size, bit, 256)


@triton.jit(do_not_specialize=["size", "bit", "value"])
def _transpose(state, received, matrix, size, bit, value):
    _complex64_transpose_1q_kernel(
        state, received, matrix, size // 2, 1, size, bit, value, 256
    )


@triton.jit(do_not_specialize=["size", "control", "target"])
def _cx(state, size, control, target):
    _complex64_local_cx_kernel(state, size // 2, 1, size, control, target, 256)


@triton.jit(do_not_specialize=["length"])
def _network(state, output, controls, targets, length):
    dst = tl.program_id(0) * 256 + tl.arange(0, 256)
    src = dst
    for i in range(length):
        c = tl.load(controls + length - 1 - i)
        t = tl.load(targets + length - 1 - i)
        src = src ^ (((src >> c) & 1) << t)
    tl.store(output + dst, tl.load(state + src))


@triton.jit(
    do_not_specialize=["b0", "b1", "b2", "b3", "length", "x0", "x1", "x2", "x3"]
)
def _rotations(
    state,
    m0,
    m1,
    m2,
    m3,
    output,
    controls,
    targets,
    b0,
    b1,
    b2,
    b3,
    length,
    x0,
    x1,
    x2,
    x3,
    width: tl.constexpr,
    gather: tl.constexpr,
):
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


@triton.jit(do_not_specialize=["bits", "ordered"])
def _dense_word(state, matrix, bits, ordered):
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
