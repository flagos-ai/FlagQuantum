"""JIT implementations for shard tiles and rotations."""

from __future__ import annotations

import triton
import triton.language as tl

from ..factors.quad import _mix_quad_row
from ..program import _mix_pair
from ..tiles.inplace import _pack_complex, _unpack_complex


@triton.jit
def _columns(x, rows: tl.constexpr, block: tl.constexpr):
    x = x.reshape((rows, 4, block)).permute((0, 2, 1)).reshape((rows, block, 2, 2))
    even, odd = tl.split(x)
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _cycle(a, b, c, d, rows: tl.constexpr, block: tl.constexpr):
    x = tl.join(tl.join(a, c), tl.join(b, d))
    return x.reshape((rows, block, 4)).permute((2, 0, 1)).reshape((rows * 4, block))


@triton.jit(do_not_specialize=["lo", "hi", "slo", "shi"])
def _tile(state, matrices, lo, hi, slo, shi, width: tl.constexpr, block: tl.constexpr):
    base = tl.program_id(0) * block + tl.arange(0, block)
    lanes = tl.arange(0, 1 << width)
    offsets = tl.full((1 << width,), 0, tl.int32)
    for i in tl.static_range(width):
        if i < 4:
            pos = (slo >> (5 * i)) & 31
            bit = (lo >> (5 * i)) & 31
        else:
            pos = (shi >> (5 * (i - 4))) & 31
            bit = (hi >> (5 * (i - 4))) & 31
        mask = (1 << pos) - 1
        base = (base & mask) | ((base & ~mask) << 1)
        offsets |= ((lanes >> (width - 1 - i)) & 1) << bit
    address = offsets[:, None] | base[None, :]
    real, imag = _unpack_complex(tl.load(state + address))
    # Rotate the processed axes to the front after each butterfly. All
    # factors are disjoint, so traversing them in reverse restores lane order.
    if width % 2:
        a, b = tl.split(real.reshape((1 << (width - 1), 2, block)).permute((0, 2, 1)))
        c, d = tl.split(imag.reshape((1 << (width - 1), 2, block)).permute((0, 2, 1)))
        ar, ai, br, bi = _mix_pair(a, c, b, d, matrices[width // 2])
        real = tl.join(ar, br).permute((2, 0, 1)).reshape((1 << width, block))
        imag = tl.join(ai, bi).permute((2, 0, 1)).reshape((1 << width, block))
    for j in tl.static_range(width // 2):
        rs = _columns(real, 1 << (width - 2), block)
        ims = _columns(imag, 1 << (width - 2), block)
        m = matrices[width // 2 - 1 - j]
        r0, i0 = _mix_quad_row(m, 0, rs, ims, True)
        r1, i1 = _mix_quad_row(m, 1, rs, ims, True)
        r2, i2 = _mix_quad_row(m, 2, rs, ims, True)
        r3, i3 = _mix_quad_row(m, 3, rs, ims, True)
        real = _cycle(r0, r1, r2, r3, 1 << (width - 2), block)
        imag = _cycle(i0, i1, i2, i3, 1 << (width - 2), block)
    tl.debug_barrier()
    tl.store(state + address, _pack_complex(real, imag))


@triton.jit(
    do_not_specialize=["b0", "b1", "b2", "b3", "length", "x0", "x1", "x2", "x3"]
)
def _rotate(
    state,
    m0,
    m1,
    m2,
    m3,
    b0,
    b1,
    b2,
    b3,
    width: tl.constexpr,
    block: tl.constexpr,
    destination,
    controls,
    targets,
    length,
    x0,
    x1,
    x2,
    x3,
    gather: tl.constexpr,
):
    state = state.to(tl.pointer_type(tl.uint64))
    bits = (b0, b1, b2, b3)
    matrices = (m0, m1, m2, m3)
    base = tl.program_id(0) * block + tl.arange(0, block)
    # Insert the selected bits in ascending order. Each thread owns one
    # disjoint group of amplitudes and loads the whole group before writing.
    for j in tl.static_range(width):
        mask = (1 << bits[j]) - 1
        base = (base & mask) | ((base & ~mask) << 1)
    # The inverse of a CX circuit is linear over GF(2). Map one base
    # per tile and XOR in the selected columns instead of replaying the
    # whole network independently for all sixteen amplitudes.
    source_base = base
    if gather:
        for k in range(length):
            control = tl.load(controls + length - 1 - k)
            target = tl.load(targets + length - 1 - k)
            source_base = source_base ^ (((source_base >> control) & 1) << target)
    columns = (x0, x1, x2, x3)
    real = ()
    imag = ()
    addresses = ()
    for i in tl.static_range(1 << width):
        offset = base
        for j in tl.static_range(width):
            offset = offset | (((i >> j) & 1) << bits[j])
        source = offset
        if gather:
            source = source_base
            for j in tl.static_range(width):
                if (i >> j) & 1:
                    source = source ^ columns[j]
        r, t = _unpack_complex(tl.load(state + source))
        real += (r,)
        imag += (t,)
        addresses += (offset,)
    # Move the processed low bit to the high position after each butterfly.
    # After width rotations the register order again matches addresses.
    for j in tl.static_range(width):
        lr = ()
        li = ()
        hr = ()
        hi = ()
        for i in tl.static_range(1 << (width - 1)):
            ar, ai, br, bi = _mix_pair(
                real[2 * i], imag[2 * i], real[2 * i + 1], imag[2 * i + 1], matrices[j]
            )
            lr += (ar,)
            li += (ai,)
            hr += (br,)
            hi += (bi,)
        real = lr + hr
        imag = li + hi
    out = destination.to(tl.pointer_type(tl.uint64))
    for i in tl.static_range(1 << width):
        tl.store(out + addresses[i], _pack_complex(real[i], imag[i]))


@triton.jit(do_not_specialize=["b0", "b1", "b2", "b3", "s0", "s1", "s2", "s3"])
def _layer_word(
    state,
    matrices,
    b0,
    b1,
    b2,
    b3,
    s0,
    s1,
    s2,
    s3,
    width: tl.constexpr,
    ops: tl.constexpr,
    block: tl.constexpr,
):
    state = state.to(tl.pointer_type(tl.uint64))
    bits = (b0, b1, b2, b3)
    ascending = (s0, s1, s2, s3)
    base = tl.program_id(0) * block + tl.arange(0, block)
    for j in tl.static_range(width):
        mask = (1 << ascending[j]) - 1
        base = (base & mask) | ((base & ~mask) << 1)
    real = ()
    imag = ()
    addresses = ()
    for lane in tl.static_range(1 << width):
        address = base
        for j in tl.static_range(width):
            address = address | (((lane >> j) & 1) << bits[j])
        r, i = _unpack_complex(tl.load(state + address))
        real += (r,)
        imag += (i,)
        addresses += (address,)
    # CX permutations are already folded into each butterfly's inputs.
    for step in tl.static_range(len(ops) - 1):
        nr = ()
        ni = ()
        for k in tl.static_range(0, 1 << width, 2):
            ar, ai, br, bi = _mix_pair(
                real[ops[step][k]],
                imag[ops[step][k]],
                real[ops[step][k + 1]],
                imag[ops[step][k + 1]],
                matrices[step],
            )
            nr += (ar, br)
            ni += (ai, bi)
        real = nr
        imag = ni
    for lane in tl.static_range(1 << width):
        tl.store(
            state + addresses[lane],
            _pack_complex(real[ops[-1][lane]], imag[ops[-1][lane]]),
        )
