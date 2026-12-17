"""Copy one wave of disjoint joint-exchange sectors in a single launch."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["log_size", "patterns", "high", "middle", "low"])
def _move_sectors(
    state,
    staging,
    log_size,
    patterns,
    high,
    middle,
    low,
    width: tl.constexpr,
    pack: tl.constexpr,
):
    # One CTA stays inside a single power-of-two sector. Insert the
    # selected bits from least to most significant to keep free bits ordered.
    offset = tl.program_id(0) * 256 + tl.arange(0, 256)
    slot = (tl.program_id(0) * 256) >> log_size
    pattern = patterns >> (3 * slot)
    index = offset & ((1 << log_size) - 1)
    for i in tl.static_range(width):
        bit = (high, middle, low)[width - 1 - i]
        mask = (1 << bit) - 1
        index = (
            (index & mask)
            | ((index & ~mask) << 1)
            | (((pattern >> (width - 1 - i)) & 1) << bit)
        )
    if pack:
        tl.store(staging + offset, tl.load(state + index))
    else:
        tl.store(state + index, tl.load(staging + offset))
