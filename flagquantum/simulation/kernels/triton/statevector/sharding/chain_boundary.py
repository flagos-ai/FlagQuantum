"""Factor three consecutive CX chains by summing over their boundary bits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from .layer_pair import _rotate_pairs, _seed

if TYPE_CHECKING:
    from ..._jit import jit
    from .layer_pair import Stages
else:
    from triton import jit


def eligible(stages: Stages, paths: int, m: int, n: int, world: int) -> bool:
    """Require a full chain on each side after the initial split.

    Each stage contributes one bit linking the low eight qubits to the
    remaining qubits. The two cross-cut gates must double the live paths
    at stages zero and two. The scratch tile needs 128 * 256 floats.
    """
    if not (
        paths == 4
        and world in (8, 16)
        and len(stages) == 4
        and 2048 <= m <= 65536
        and 8192 <= n <= 65536
        and m & (m - 1) == 0
        and n & (n - 1) == 0
    ):
        return False
    masks = (m // 2 - 1, n // 2 - 1)
    if (
        stages[0][:3] != (2, 0, 0)
        or stages[1] != (2, *masks, 0, 0)
        or stages[2][:3] != (4, *masks)
        or stages[3] != (4, *masks, 0, 0)
    ):
        return False
    for stage in (stages[0], stages[2]):
        a, b = stage[3:]
        if (a > 0) == (b > 0):
            return False
        for op, size in ((a, m), (b, n)):
            if not (-size < op < 0 or (0 < op < size and op & (op - 1) == 0)):
                return False
    return True


@jit
def _chain_field(
    mat_ptr: tl.tensor,
    previous: tl.tensor,
    mask: tl.tensor,
    lane: tl.tensor,
    path: tl.tensor,
    label: tl.tensor,
    stage: tl.constexpr,
    op: tl.constexpr,
    high: tl.constexpr,
    width: tl.constexpr,
    start: tl.constexpr,
    total: tl.constexpr,
) -> tl.tensor:
    """Advance one side of a chain cut between bits 7 and 8."""
    boundary = (label >> stage) & 1
    child = (path & (1 << (stage // 2))) != 0
    flip: tl.constexpr = -op if op < 0 else 0
    if high:
        source = lane ^ tl.where(child, flip >> 8, 0)
    else:
        source = (lane ^ tl.where(child, flip & 255, 0)) | (boundary << 8)
    if stage == 0:
        value = _seed(mat_ptr + 4 * start, source, mask >> (8 * high), width)
    else:
        index = (source ^ (source >> 1)) & ((1 << width) - 1)
        value = tl.gather(previous, index, axis=0)
    if high:
        # The preceding X may flip the boundary bit. Match the value
        # supplied to the low field after undoing that X.
        value = tl.where((source & 1) == boundary, value, 0.0)
    if op > 0 and ((op >= 256) == (high == 1)):
        value = tl.where(((lane & (op >> (8 * high))) != 0) == child, value, 0.0)
    for i in tl.static_range(width):
        q = mat_ptr + 4 * ((stage + 1) * total + start + width - 1 - i)
        value = _rotate_pairs(value, tl.load(q), tl.load(q + 2), i)
    return value


@jit
def _compact_chain(
    mat_ptr: tl.tensor,
    tmp_ptr: tl.tensor,
    init0: tl.tensor,
    init1: tl.tensor,
    left: tl.constexpr,
    right: tl.constexpr,
    a0: tl.constexpr,
    b0: tl.constexpr,
    a2: tl.constexpr,
    b2: tl.constexpr,
) -> None:
    # Four original paths times eight assignments of the three boundary
    # bits. Each assignment has two fields per side, padded to 256 floats.
    pid = tl.program_id(0)
    lane = tl.arange(0, 256)
    path = (pid >> 4) & 3
    label = (pid >> 1) & 7
    for side in tl.static_range(2):
        if pid >> 6 == side:
            bits: tl.constexpr = left if side == 0 else right
            mask = init0 if side == 0 else init1
            for upper in tl.static_range(2):
                if (pid & 1) == upper:
                    width: tl.constexpr = bits - 8 if upper else 8
                    start: tl.constexpr = left * side + (0 if upper else bits - 8)
                    v = _chain_field(
                        mat_ptr,
                        lane,
                        mask,
                        lane,
                        path,
                        label,
                        0,
                        a0 if side == 0 else b0,
                        upper,
                        width,
                        start,
                        left + right,
                    )
                    v = _chain_field(
                        mat_ptr,
                        v,
                        mask,
                        lane,
                        path,
                        label,
                        1,
                        0,
                        upper,
                        width,
                        start,
                        left + right,
                    )
                    v = _chain_field(
                        mat_ptr,
                        v,
                        mask,
                        lane,
                        path,
                        label,
                        2,
                        a2 if side == 0 else b2,
                        upper,
                        width,
                        start,
                        left + right,
                    )
                    tl.store(tmp_ptr + pid * 256 + lane, v, mask=lane < (1 << width))


@jit
def _compact_expand(
    tmp_ptr: tl.tensor,
    out_ptr: tl.tensor,
    rank: tl.tensor,
    m: tl.constexpr,
    n: tl.constexpr,
    world: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    for side in tl.static_range(2):
        if (pid < (4 * m // 256)) == (side == 0):
            length: tl.constexpr = m if side == 0 else n // world
            row = (pid - side * 4 * m // 256) // (length // 256)
            col = (pid % (length // 256)) * 256 + tl.arange(0, 256)
            dest = col if side == 0 else col * world + rank
            j = dest ^ (dest >> 1)
            base = tmp_ptr + (side * 64 + row * 16) * 256
            acc = tl.full((256,), 0.0, tl.float32)
            for tag in tl.static_range(8):
                lo = tl.load(base + tag * 512 + (j & 255))
                hi = tl.load(base + tag * 512 + 256 + (j >> 8))
                acc = tl.fma(lo, hi, acc)
            tl.store(out_ptr + pid * 256 + tl.arange(0, 256), acc)
