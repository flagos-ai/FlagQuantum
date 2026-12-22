"""Two GPU passes per full real rotation layer, across both factors."""
import torch
import triton
import triton.language as tl


def _chain_run(runs, i):
    """Read an adjacent CX chain. A negative mask shifts toward higher bits."""
    (side, bit, control, _, _), count = runs[i]
    if control == 2 * bit:
        return i + 1, 2 * bit - (bit >> (count - 1))
    if count != 1 or bit != 2 * control:
        return i, 0
    mask = bit
    i += 1
    while i < len(runs):
        (s, target, c, mode, _), count = runs[i]
        if (s, target, c, mode, count) != (side, 2 * bit, bit, "cx", 1):
            break
        bit = target
        mask |= bit
        i += 1
    return i, -mask


def _propagate(flip, mask):
    """Move an X through a subsequent CX chain using binary linearity."""
    controls = abs(mask)
    shift = 1
    while controls:
        flip ^= ((flip >> shift) if mask > 0 else (flip << shift)) & controls
        controls &= (controls >> shift) if mask > 0 else (controls << shift)
        shift *= 2
    return flip


def schedule(runs, m, n, paths, bidirectional=False):
    """Recognize complete rotation layers with optional local chains and a CX."""
    if len(runs) < 4 or paths > 16:
        return None
    widths = (m.bit_length() - 1, n.bit_length() - 1)
    if not all(10 <= w <= 16 for w in widths):
        return None
    for side, size in enumerate(widths):
        (s, bits, _, mode, ordinal), count = runs[side]
        if (s, bits, mode, ordinal, count) != (side, size, "init", side * widths[0], 1):
            return None
    i = 2
    live = 1
    stages = []
    while True:
        masks = [0, 0]
        for side in (0, 1):
            if i < len(runs):
                (s, bit, control, mode, _), count = runs[i]
                if s == side and mode == "cx" and (bidirectional or control == 2 * bit):
                    i, masks[side] = _chain_run(runs, i)
                    if not masks[side]:
                        return None
        cross = [0, 0]  # positive mask projects, negative mask flips
        if i < len(runs) and runs[i][0][3] == "project":
            if i+1 >= len(runs):
                return None
            (s, bit, _, _, _), a = runs[i]
            (t, target, _, kind, _), b = runs[i+1]
            if s == t or kind != "branch" or a != 1 or b != 1:
                return None
            cross[s], cross[t] = bit, -target
            live *= 2
            i += 2
            if bidirectional and i < len(runs) and runs[i][0][3] == "cx":
                # Only the target side may have a post-cross chain. Moving
                # the projection through a control-side chain is not valid.
                if runs[i][0][0] != t or masks[t]:
                    return None
                i, masks[t] = _chain_run(runs, i)
                if not masks[t]:
                    return None
                cross[t] = -_propagate(target, masks[t])
        stages.append((live, *masks, *cross))
        if i == len(runs):
            return tuple(stages) if live == paths and len(stages) > 1 else None
        ordinal = len(stages) * sum(widths)
        for side, size in enumerate(widths):
            left = size
            while left:
                if i == len(runs):
                    return None
                (s, bit, _, mode, idx), count = runs[i]
                if ((s, bit, mode, idx) != (side, 1 << (left-1), "ry", ordinal)
                        or not 1 <= count <= left):
                    return None
                i += 1
                ordinal += count
                left -= count


@triton.jit
def _rotate_pairs(value, c, s, BIT: tl.constexpr, TILE: tl.constexpr = 256):
    # Put the partner bit last, rotate both lanes, then restore lane order.
    # The tile may have no outer or inner partner bits.
    pair = tl.permute(tl.reshape(value, (TILE >> (BIT + 1), 2, 1 << BIT)), (0, 2, 1))
    low, high = tl.split(pair)
    rotated = tl.join(low * c - high * s, high * c + low * s)
    return tl.reshape(tl.permute(rotated, (0, 2, 1)), (TILE,))


@triton.jit
def _seed(Mat, idx, mask, WIDTH: tl.constexpr):
    source = idx ^ ((idx >> 1) & mask)
    x = tl.full((256,), 1., tl.float32)
    for w in tl.static_range(WIDTH):
        c = tl.load(Mat + 4 * w)
        s = tl.load(Mat + 4 * w + 2)
        x *= tl.where((source & (1 << (WIDTH - w - 1))) != 0, s, c)
    return x


@triton.jit
def _stage(X, Y, Mat, mask0: tl.constexpr, mask1: tl.constexpr,
           cross0: tl.constexpr, cross1: tl.constexpr, live: tl.constexpr,
           LEFT: tl.constexpr, RIGHT: tl.constexpr, PATHS: tl.constexpr,
           PASS: tl.constexpr, REVERSE: tl.constexpr,
           SEED: tl.constexpr = False, initial0=0, initial1=0,
           FINAL_WORLD: tl.constexpr = 0, rank=0, KEEP_STRIDE: tl.constexpr = 1,
           LOG: tl.constexpr = 8):
    TILE: tl.constexpr = 1 << LOG
    lane = tl.arange(0, TILE)
    pid = tl.program_id(0)
    for side in tl.static_range(2):
        if (pid < live * (1 << (LEFT-LOG))) == (side == 0):
            bits: tl.constexpr = LEFT if side == 0 else RIGHT
            base: tl.constexpr = side * PATHS * (1 << LEFT)
            block = pid - side * live * (1 << (LEFT-LOG))
            stride: tl.constexpr = KEEP_STRIDE if side == 1 else 1
            groups: tl.constexpr = (1 << (bits - LOG)) // stride
            row = block // groups
            group = block % groups
            if PASS == 1:
                # High rotation partners share a CTA, grouped by low bits.
                idx = ((lane >> (LOG+8-bits)) << 8) | ((group << (LOG+8-bits)) | (lane & ((1 << (LOG+8-bits))-1)))
                if stride > 1:
                    # For dest = rank (mod world), the lowest log2(world)-1
                    # source bits of dest ^ (dest >> 1) are already known.
                    # High rotations never mix different low-byte groups.
                    low = (rank ^ (rank >> 1)) & (stride - 1)
                    idx = (idx & -256) | ((idx & 255) * stride) | low
                value = tl.load(X + base + (row << bits) + idx)
            else:
                idx = group * 256 + lane
                cx = mask0 if side == 0 else mask1
                op = cross0 if side == 0 else cross1
                child = (op != 0) & (row >= live // 2)
                parent = tl.where(child, row - live // 2, row)
                j = idx ^ tl.where(child & (op < 0), -op, 0)
                if REVERSE:
                    j = j ^ tl.where(cx < 0, (j << 1) & (-cx), (j >> 1) & cx)
                else:
                    j = j ^ ((j >> 1) & cx)
                if SEED:
                    # First stage has just one parent. Build its requested
                    # entries in registers after undoing this stage's CXs.
                    init = initial0 if side == 0 else initial1
                    v = _seed(X + 4 * side * LEFT, j, init, bits)
                else:
                    v = tl.load(X + base + (parent << bits) + j)
                value = tl.where((op > 0) & (((idx & op) != 0) != child), 0., v)
            if PASS != 2:
                for i in tl.static_range(8 if PASS == 0 else bits - 8):
                    mat = Mat + 4 * (side * LEFT + bits - 1 - i - PASS * 8)
                    c = tl.load(mat)
                    s = tl.load(mat+2)
                    value = _rotate_pairs(value, c, s, i if PASS == 0 else LOG+8-bits+i, TILE)
            if FINAL_WORLD:
                # Forward image of a full descending CX chain. Prefix XOR
                # inverts the last gather j = idx ^ (idx >> 1).
                dest = idx
                for step in tl.static_range(4):
                    dest = dest ^ (dest >> (1 << step))
                if side == 0:
                    tl.store(Y + (row << bits) + dest, value)
                else:
                    column = dest // FINAL_WORLD
                    offset = base + row * ((1 << bits) // FINAL_WORLD) + column
                    tl.store(Y + offset, value, mask=(dest % FINAL_WORLD) == rank)
            else:
                tl.store(Y + base + (row << bits) + idx, value)


@triton.jit
def _begin(X, Mat, mask0, mask1, LEFT: tl.constexpr, RIGHT: tl.constexpr,
           PATHS: tl.constexpr):
    # Put both disjoint products on one grid. Only path zero is live.
    pid = tl.program_id(0)
    for side in tl.static_range(2):
        if (pid < (1 << (LEFT - 8))) == (side == 0):
            width: tl.constexpr = LEFT if side == 0 else RIGHT
            base: tl.constexpr = side * PATHS * (1 << LEFT)
            i = (pid - side * (1 << (LEFT - 8))) * 256 + tl.arange(0, 256)
            mask = mask0 if side == 0 else mask1
            x = _seed(Mat + 4 * side * LEFT, i, mask, width)
            tl.store(X + base + i, x)


@triton.jit
def _local_end(X, Y, mask0, mask1, cross0, cross1, rank,
               M: tl.constexpr, N: tl.constexpr, PATHS: tl.constexpr,
               WORLD: tl.constexpr, BLOCK: tl.constexpr):
    # Final layer has no more rotations. Directly evaluate only the right
    # columns that the rank consumes. All gates use uncompressed indices.
    pid = tl.program_id(0)
    for side in tl.static_range(2):
        if (pid < PATHS * M // BLOCK) == (side == 0):
            size: tl.constexpr = M if side == 0 else N
            width: tl.constexpr = M if side == 0 else N // WORLD
            base: tl.constexpr = side * PATHS * M
            offset = pid * BLOCK - base
            row = offset // width
            col = offset % width + tl.arange(0, BLOCK)
            idx = col if side == 0 else col * WORLD + rank
            cx = mask0 if side == 0 else mask1
            op = cross0 if side == 0 else cross1
            child = (op != 0) & (row >= PATHS // 2)
            parent = tl.where(child, row - PATHS // 2, row)
            j = idx ^ tl.where(child & (op < 0), -op, 0)
            j = j ^ tl.where(cx < 0, (j << 1) & (-cx), (j >> 1) & cx)
            v = tl.load(X + base + parent * size + j)
            value = tl.where((op > 0) & (((idx & op) != 0) != child), 0., v)
            tl.store(Y + base + row * width + col, value)


def factors(runs, stages, matrices, paths, m, n, *, shard=None, scratch=None, wide=False):
    from .chain_cut import _initial_product

    if scratch is None:
        x = matrices.new_empty(paths * (m+n))
        tmp = torch.empty_like(x)
    else:
        x, tmp = scratch
    left, right = m.bit_length()-1, n.bit_length()-1
    # Keep low rotations and their order intact. A larger high pass groups
    # adjacent columns of long rows into the same memory transactions.
    high_log = 10 if wide and shard is not None and left >= 10 and right >= 15 else 8
    block_high = 1 << high_log
    if shard is None:
        for side, size in enumerate((m, n)):
            (_, bits, mask, _, ordinal), _ = runs[side]
            _initial_product[(size // 256,)](x[side*paths*m:], matrices[ordinal:], mask, bits)
    elif len(stages) == 1:
        _begin[((m+n)//256,)](x, matrices, runs[0][0][2], runs[1][0][2], left, right, paths)
    for i, (live, a, b, c, d) in enumerate(stages):
        grid = (live * (m+n) // 256,)
        if i == len(stages)-1:
            if shard is not None:
                rank, world = shard
                block = min(256, n // world)
                size = paths * (m + n // world)
                _local_end[(size // block,)](
                    x, tmp, a, b, c, d, rank, m, n, paths, world, block
                )
                return tmp[:size]
            _stage[grid](x, tmp, matrices, a, b, c, d, live, left, right, paths, 2, a < 0 or b < 0)
            return tmp
        mat = matrices[(i+1)*(left+right):]
        if i == 0 and shard is not None:
            _stage[grid](
                matrices, tmp, mat, a, b, c, d, live, left, right, paths,
                0, a < 0 or b < 0, True, runs[0][0][2], runs[1][0][2],
            )
        else:
            _stage[grid](x, tmp, mat, a, b, c, d, live, left, right, paths, 0, a < 0 or b < 0)
        if (shard is not None and i == len(stages) - 2
                and stages[-1] == (paths, m // 2 - 1, n // 2 - 1, 0, 0)
                and live == paths and shard[1] in (8, 16)):
            rank, world = shard
            # Keep a whole number of blocks per row after rank pruning.
            stride = min(world // 2, n // block_high)
            grid = (paths * (m + n // stride) // block_high,)
            _stage[grid](
                tmp, x, mat, 0, 0, 0, 0, live, left, right, paths, 1, False,
                FINAL_WORLD=world, rank=rank, KEEP_STRIDE=stride, LOG=high_log,
            )
            return x[:paths * (m + n // world)]
        high_grid = (live * (m+n) // block_high,)
        _stage[high_grid](tmp, x, mat, 0, 0, 0, 0, live, left, right, paths, 1, False,
                          LOG=high_log)
