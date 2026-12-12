# SPDX-License-Identifier: Apache-2.0
# Adapted from locked Kickmix's vertical ChaCha8 and standard mt19937_64.
# https://github.com/quantumlib/Qualtran/blob/9a0c11a4ee7697c082fbf8f2e1e8bf4a71fcb453/kickmix/src/kickmix/util/chacha.h

"""Deterministic word streams for the physical spin benchmark."""

from collections.abc import Iterator

from flagquantum.simulation._bit_packing import pack_lanes
from flagquantum.simulation._rng import _mt19937_64
from flagquantum.simulation.basis._packed_chacha import PackedChaCha


def packed_words(width: int) -> Iterator[int]:
    """Pack consecutive 64-bit draws in source lane order."""
    rng = _mt19937_64(0)
    while True:
        yield pack_lanes((next(rng) for _ in range(0, width, 64)), 64)


def packed_chacha8(width: int, words: Iterator[int]) -> Iterator[int]:
    """Seed now and return packed draws from one ChaCha8 stream per 32-bit lane."""
    packed_width = ((width + 31) // 32) * 32
    mask = (1 << packed_width) - 1
    return PackedChaCha(packed_width).randomize(word & mask for word in words).draws()
