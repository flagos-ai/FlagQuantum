"""Apply an 8-by-8 matrix to an exclusively owned CUDA statevector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _unpack_complex(packed: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    return (
        packed.to(tl.uint32).to(tl.float32, bitcast=True),
        (packed >> 32).to(tl.uint32).to(tl.float32, bitcast=True),
    )


@jit
def _pack_complex(real: tl.tensor, imag: tl.tensor) -> tl.tensor:
    lo = real.to(tl.uint32, bitcast=True).to(tl.uint64)
    hi = imag.to(tl.uint32, bitcast=True).to(tl.uint64)
    return lo | (hi << 32)


@jit(do_not_specialize=["bit0", "bit1", "bit2"])
def _apply_inplace_matrix3(
    state: tl.tensor,
    matrix: tl.tensor,
    bit0: tl.tensor,
    bit1: tl.tensor,
    bit2: tl.tensor,
    block: tl.constexpr,
    strided: tl.constexpr,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    group = tl.program_id(0) * block + tl.arange(0, block)
    bits = (bit0, bit1, bit2)
    base = group
    for local_bit in tl.static_range(3):
        bit = bits[local_bit]
        mask = (1 << bit) - 1
        base = (base & mask) | ((base & ~mask) << 1)

    # Inserting the three bits maps each group to a disjoint set of addresses.
    if strided:
        real = ()  # type: tuple[tl.tensor, ...]
        imag = ()  # type: tuple[tl.tensor, ...]
        for lane in tl.static_range(8):
            index = base
            for bit in tl.static_range(3):
                index |= ((lane >> bit) & 1) << bits[bit]
            ar, ai = _unpack_complex(tl.load(state + index))
            real += (ar,)
            imag += (ai,)
        # Each thread owns its eight amplitudes and snapshots them before writing.
        for row in tl.static_range(8):
            out_real = tl.full((block,), 0.0, tl.float32)
            out_imag = tl.full((block,), 0.0, tl.float32)
            for column in tl.static_range(8):
                offset = 2 * (row * 8 + column)
                mr = tl.load(matrix + offset)
                mi = tl.load(matrix + offset + 1)
                out_real += mr * real[column] - mi * imag[column]
                out_imag += mr * imag[column] + mi * real[column]
            index = base
            for bit in tl.static_range(3):
                index |= ((row >> bit) & 1) << bits[bit]
            tl.store(state + index, _pack_complex(out_real, out_imag))
    else:
        lane = tl.arange(0, 8)
        offsets = tl.full((8,), 0, tl.int32)
        for bit in tl.static_range(3):
            offsets |= ((lane >> bit) & 1) << bits[bit]
        index = base[:, None] | offsets[None, :]
        lanes_real, lanes_imag = _unpack_complex(tl.load(state + index))
        out_real = tl.full(lanes_real.shape, 0.0, tl.float32)
        out_imag = tl.full(lanes_imag.shape, 0.0, tl.float32)
        for column in tl.static_range(8):
            indices = tl.full(lanes_real.shape, column, tl.int32)
            ar = tl.gather(lanes_real, indices, 1)
            ai = tl.gather(lanes_imag, indices, 1)
            offset = 2 * (lane * 8 + column)
            mr = tl.load(matrix + offset)[None, :]
            mi = tl.load(matrix + offset + 1)[None, :]
            out_real += mr * ar - mi * ai
            out_imag += mr * ai + mi * ar
        # Lanes may be assigned to different threads, so finish the tile's
        # reads before any thread can overwrite its input.
        tl.debug_barrier()
        tl.store(state + index, _pack_complex(out_real, out_imag))
