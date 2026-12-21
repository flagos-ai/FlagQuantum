"""Triton codecs for hierarchical shard transport."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from ..tiles.inplace import _pack_complex, _unpack_complex

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


# Source extraction and non-CUDA backends can load the portable codecs.
try:
    from triton.language.extra.cuda import libdevice
except ModuleNotFoundError as exc:
    if exc.name not in {
        "triton.language.extra",
        "triton.language.extra.cuda",
        "triton.language.extra.cuda.libdevice",
    }:
        raise


@jit
def _codec_state_index(
    half_index: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> tl.tensor:
    index = cross_value << cross_flat_bit
    words = (m0, m1, m2, m3, m4)
    for word_index in tl.static_range(5):
        word = words[word_index]
        for slot_in_word in tl.static_range(6):
            slot = word_index * 6 + slot_in_word
            active = slot < half_bits
            payload_shift = tl.maximum(half_bits - 1 - slot, 0)
            label = (word >> (5 * slot_in_word)) & 31
            state_bit = local_bits - 1 - label
            bit = (half_index >> payload_shift) & 1
            index = index | tl.where(active, bit << state_bit, 0)
    return index


@jit
def _codec_state_index_24_23(
    half_index: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> tl.tensor:
    index = cross_value << cross_flat_bit
    for word_index in tl.static_range(3):
        word = (m0, m1, m2)[word_index]
        for slot_in_word in tl.static_range(6):
            slot = word_index * 6 + slot_in_word
            label = (word >> (5 * slot_in_word)) & 31
            state_bit = 23 - label
            bit = (half_index >> (22 - slot)) & 1
            index = index | (bit << state_bit)
    for slot_in_word in tl.static_range(5):
        slot = 18 + slot_in_word
        label = (m3 >> (5 * slot_in_word)) & 31
        state_bit = 23 - label
        bit = (half_index >> (22 - slot)) & 1
        index = index | (bit << state_bit)
    return index


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_int8_encode(
    state: tl.tensor,
    q: tl.tensor,
    scales: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    program = tl.program_id(0)
    element = program * 256 + tl.arange(0, 256)
    index = _codec_state_index(
        element,
        m0,
        m1,
        m2,
        m3,
        m4,
        half_bits,
        local_bits,
        cross_flat_bit,
        cross_value,
    )
    real, imag = _unpack_complex(tl.load(state + index))
    magnitude = tl.maximum(tl.abs(real), tl.abs(imag))
    scale = tl.maximum(libdevice.div_rn(tl.max(magnitude, axis=0), 127.0), 1.0e-30)
    real_q = tl.minimum(
        tl.maximum(libdevice.rint(libdevice.div_rn(real, scale)), -127.0),
        127.0,
    )
    imag_q = tl.minimum(
        tl.maximum(libdevice.rint(libdevice.div_rn(imag, scale)), -127.0),
        127.0,
    )
    tl.store(scales + program, scale)
    tl.store(q + 2 * element, real_q.to(tl.int8))
    tl.store(q + 2 * element + 1, imag_q.to(tl.int8))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_int8_encode_24_23(
    state: tl.tensor,
    q: tl.tensor,
    scales: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    program = tl.program_id(0)
    element = program * 256 + tl.arange(0, 256)
    index = _codec_state_index_24_23(
        element,
        m0,
        m1,
        m2,
        m3,
        cross_flat_bit,
        cross_value,
    )
    real, imag = _unpack_complex(tl.load(state + index))
    magnitude = tl.maximum(tl.abs(real), tl.abs(imag))
    scale = tl.maximum(libdevice.div_rn(tl.max(magnitude, axis=0), 127.0), 1.0e-30)
    real_q = tl.minimum(
        tl.maximum(libdevice.rint(libdevice.div_rn(real, scale)), -127.0),
        127.0,
    )
    imag_q = tl.minimum(
        tl.maximum(libdevice.rint(libdevice.div_rn(imag, scale)), -127.0),
        127.0,
    )
    tl.store(scales + program, scale)
    tl.store(q + 2 * element, real_q.to(tl.int8))
    tl.store(q + 2 * element + 1, imag_q.to(tl.int8))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_fused_encode(
    state: tl.tensor,
    q: tl.tensor,
    scales: tl.tensor,
    fp16: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    program = tl.program_id(0)
    element = program * 256 + tl.arange(0, 256)
    index = _codec_state_index(
        element,
        m0,
        m1,
        m2,
        m3,
        m4,
        half_bits,
        local_bits,
        cross_flat_bit,
        cross_value,
    )
    real, imag = _unpack_complex(tl.load(state + index))
    magnitude = tl.maximum(tl.abs(real), tl.abs(imag))
    scale = tl.maximum(libdevice.div_rn(tl.max(magnitude, axis=0), 127.0), 1.0e-30)
    real_q = tl.minimum(
        tl.maximum(libdevice.rint(libdevice.div_rn(real, scale)), -127.0),
        127.0,
    )
    imag_q = tl.minimum(
        tl.maximum(libdevice.rint(libdevice.div_rn(imag, scale)), -127.0),
        127.0,
    )
    tl.store(scales + program, scale)
    tl.store(q + 2 * element, real_q.to(tl.int8))
    tl.store(q + 2 * element + 1, imag_q.to(tl.int8))
    own_index = index ^ (1 << cross_flat_bit)
    real_own, imag_own = _unpack_complex(tl.load(state + own_index))
    tl.store(fp16 + 2 * element, (real_own * 1024.0).to(tl.float16))
    tl.store(fp16 + 2 * element + 1, (imag_own * 1024.0).to(tl.float16))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_fused_encode_24_23(
    state: tl.tensor,
    q: tl.tensor,
    scales: tl.tensor,
    fp16: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    program = tl.program_id(0)
    element = program * 256 + tl.arange(0, 256)
    index = _codec_state_index_24_23(
        element,
        m0,
        m1,
        m2,
        m3,
        cross_flat_bit,
        cross_value,
    )
    real, imag = _unpack_complex(tl.load(state + index))
    magnitude = tl.maximum(tl.abs(real), tl.abs(imag))
    scale = tl.maximum(libdevice.div_rn(tl.max(magnitude, axis=0), 127.0), 1.0e-30)
    real_q = tl.minimum(
        tl.maximum(libdevice.rint(libdevice.div_rn(real, scale)), -127.0),
        127.0,
    )
    imag_q = tl.minimum(
        tl.maximum(libdevice.rint(libdevice.div_rn(imag, scale)), -127.0),
        127.0,
    )
    tl.store(scales + program, scale)
    tl.store(q + 2 * element, real_q.to(tl.int8))
    tl.store(q + 2 * element + 1, imag_q.to(tl.int8))
    own_index = index ^ (1 << cross_flat_bit)
    real_own, imag_own = _unpack_complex(tl.load(state + own_index))
    tl.store(fp16 + 2 * element, (real_own * 1024.0).to(tl.float16))
    tl.store(fp16 + 2 * element + 1, (imag_own * 1024.0).to(tl.float16))


@jit
def _shard_codec_int8_to_fp16(
    q: tl.tensor,
    scales: tl.tensor,
    fp16: tl.tensor,
) -> None:
    program = tl.program_id(0)
    element = program * 256 + tl.arange(0, 256)
    scale = tl.load(scales + program)
    real = tl.load(q + 2 * element).to(tl.float32) * scale
    imag = tl.load(q + 2 * element + 1).to(tl.float32) * scale
    tl.store(fp16 + 2 * element, (real * 1024.0).to(tl.float16))
    tl.store(fp16 + 2 * element + 1, (imag * 1024.0).to(tl.float16))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_int8_decode(
    q: tl.tensor,
    scales: tl.tensor,
    state: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    program = tl.program_id(0)
    element = program * 256 + tl.arange(0, 256)
    index = _codec_state_index(
        element,
        m0,
        m1,
        m2,
        m3,
        m4,
        half_bits,
        local_bits,
        cross_flat_bit,
        cross_value,
    )
    scale = tl.load(scales + program)
    real = tl.load(q + 2 * element).to(tl.float32) * scale
    imag = tl.load(q + 2 * element + 1).to(tl.float32) * scale
    tl.store(state + index, _pack_complex(real, imag))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_int8_decode_24_23(
    q: tl.tensor,
    scales: tl.tensor,
    state: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    program = tl.program_id(0)
    element = program * 256 + tl.arange(0, 256)
    index = _codec_state_index_24_23(
        element,
        m0,
        m1,
        m2,
        m3,
        cross_flat_bit,
        cross_value,
    )
    scale = tl.load(scales + program)
    real = tl.load(q + 2 * element).to(tl.float32) * scale
    imag = tl.load(q + 2 * element + 1).to(tl.float32) * scale
    tl.store(state + index, _pack_complex(real, imag))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_fp16_encode_24_23(
    state: tl.tensor,
    fp16: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    element = tl.program_id(0) * 256 + tl.arange(0, 256)
    index = _codec_state_index_24_23(
        element,
        m0,
        m1,
        m2,
        m3,
        cross_flat_bit,
        cross_value,
    )
    real, imag = _unpack_complex(tl.load(state + index))
    tl.store(fp16 + 2 * element, (real * 1024.0).to(tl.float16))
    tl.store(fp16 + 2 * element + 1, (imag * 1024.0).to(tl.float16))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_fp16_encode(
    state: tl.tensor,
    fp16: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    element = tl.program_id(0) * 256 + tl.arange(0, 256)
    index = _codec_state_index(
        element,
        m0,
        m1,
        m2,
        m3,
        m4,
        half_bits,
        local_bits,
        cross_flat_bit,
        cross_value,
    )
    real, imag = _unpack_complex(tl.load(state + index))
    tl.store(fp16 + 2 * element, (real * 1024.0).to(tl.float16))
    tl.store(fp16 + 2 * element + 1, (imag * 1024.0).to(tl.float16))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_fp16_decode(
    fp16: tl.tensor,
    state: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    element = tl.program_id(0) * 256 + tl.arange(0, 256)
    index = _codec_state_index(
        element,
        m0,
        m1,
        m2,
        m3,
        m4,
        half_bits,
        local_bits,
        cross_flat_bit,
        cross_value,
    )
    real = tl.load(fp16 + 2 * element).to(tl.float32) * 0.0009765625
    imag = tl.load(fp16 + 2 * element + 1).to(tl.float32) * 0.0009765625
    tl.store(state + index, _pack_complex(real, imag))


@jit(
    do_not_specialize=[
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "half_bits",
        "local_bits",
        "cross_flat_bit",
        "cross_value",
    ]
)
def _shard_codec_fp16_decode_24_23(
    fp16: tl.tensor,
    state: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    half_bits: tl.tensor,
    local_bits: tl.tensor,
    cross_flat_bit: tl.tensor,
    cross_value: tl.tensor,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    element = tl.program_id(0) * 256 + tl.arange(0, 256)
    index = _codec_state_index_24_23(
        element,
        m0,
        m1,
        m2,
        m3,
        cross_flat_bit,
        cross_value,
    )
    real = tl.load(fp16 + 2 * element).to(tl.float32) * 0.0009765625
    imag = tl.load(fp16 + 2 * element + 1).to(tl.float32) * 0.0009765625
    tl.store(state + index, _pack_complex(real, imag))
