"""Complex64 branch factors for rotations and parity-controlled X gates."""
import torch
import triton
import triton.language as tl


@triton.jit
def _odd(i, controls):
    x = i & controls
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    return ((x ^ (x >> 1)) & 1) != 0


@triton.jit(do_not_specialize=["bit", "control", "ordinal"])
def _complex_step(X, Mat, bit, control, ordinal, span, MODE: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    if MODE == "split":
        odd = _odd(i, control)
        for j in tl.static_range(2):
            v = tl.load(X + i * 2 + j)
            tl.store(X + (span + i) * 2 + j, tl.where(odd, v, 0.))
            tl.store(X + i * 2 + j, tl.where(odd, 0., v))
    elif MODE == "flip":
        for j in tl.static_range(2):
            v = tl.load(X + (i ^ bit) * 2 + j)
            tl.store(X + (span + i) * 2 + j, v)
    else:
        lo = i + (i & -bit)
        hi = lo | bit
        a = tl.load(X + 2 * lo)
        b = tl.load(X + 2 * lo + 1)
        c = tl.load(X + 2 * hi)
        d = tl.load(X + 2 * hi + 1)
        if MODE == "parity":
            odd = _odd(lo, control)
            tl.store(X + 2 * lo, tl.where(odd, c, a))
            tl.store(X + 2 * lo + 1, tl.where(odd, d, b))
            tl.store(X + 2 * hi, tl.where(odd, a, c))
            tl.store(X + 2 * hi + 1, tl.where(odd, b, d))
        else:
            for j in tl.static_range(2):
                row = Mat + ordinal * 8 + j * 4
                p = tl.load(row)
                q = tl.load(row + 1)
                r = tl.load(row + 2)
                s = tl.load(row + 3)
                off = 2 * (lo + j * bit)
                tl.store(X + off, p * a - q * b + r * c - s * d)
                tl.store(X + off + 1, p * b + q * a + r * d + s * c)


@triton.jit
def _rotation_run(X, Mat, START: tl.constexpr, WIDTH: tl.constexpr):
    # A block owns all rotation partners. For high target bits, map
    # contiguous low-bit groups to each value of the rotation subspace.
    lane = tl.arange(0, 256)
    pid = tl.program_id(0)
    if START + WIDTH <= 8:
        idx = pid * 256 + lane
        shift: tl.constexpr = START
    else:
        kept = pid * (256 >> WIDTH) + (lane & ((256 >> WIDTH) - 1))
        idx = ((kept & ((1 << START) - 1)) |
               ((kept >> START) << (START + WIDTH)) |
               ((lane >> (8 - WIDTH)) << START))
        shift: tl.constexpr = 8 - WIDTH
    real = tl.load(X + idx * 2)
    imag = tl.load(X + idx * 2 + 1)
    for step in tl.static_range(WIDTH):
        mask = 1 << (shift + WIDTH - 1 - step)
        mate = lane ^ mask
        upper = (lane & mask) != 0
        other_r = tl.gather(real, mate, axis=0)
        other_i = tl.gather(imag, mate, axis=0)
        a = tl.where(upper, other_r, real)
        b = tl.where(upper, other_i, imag)
        c = tl.where(upper, real, other_r)
        d = tl.where(upper, imag, other_i)
        row = Mat + 8 * step + tl.where(upper, 4, 0)
        p = tl.load(row)
        q = tl.load(row + 1)
        r = tl.load(row + 2)
        s = tl.load(row + 3)
        real = p * a - q * b + r * c - s * d
        imag = p * b + q * a + r * d + s * c
    tl.store(X + idx * 2, real)
    tl.store(X + idx * 2 + 1, imag)


def factors(runs, matrices, paths, m, n):
    storage = matrices.new_zeros((paths * (m + n), 2))
    parts = (storage[:paths*m], storage[paths*m:])
    for x in parts:
        x[:1, 0].fill_(1.)
    live = 1
    for (side, bit, control, mode, ordinal), width in runs:
        span = live * (n if side else m)
        if width > 1:
            assert mode == "rotation" and width <= 5
            _rotation_run[(span // 256,)](
                parts[side], matrices[ordinal:], bit.bit_length() - width, width
            )
            continue
        block = 256 if mode in ("split", "flip") else 512
        _complex_step[(span // block,)](parts[side], matrices, bit, control,
                                       ordinal, span, mode)
        if mode == "flip":
            live *= 2
    assert paths == live
    return storage


@triton.jit
def _outer(X, Y, Out, rank, M: tl.constexpr, N: tl.constexpr, WORLD: tl.constexpr,
           PATHS: tl.constexpr, INDIRECT: tl.constexpr, PACKED: tl.constexpr):
    if INDIRECT:
        if PACKED:
            Out = tl.load(Out).to(tl.pointer_type(tl.int64))
        else:
            Out = tl.load(Out).to(tl.pointer_type(tl.float32))
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.program_id(1) * 64 + tl.arange(0, 64)
    real = tl.full((16, 64), 0., tl.float32)
    imag = tl.full((16, 64), 0., tl.float32)
    for k in tl.static_range(PATHS):
        u = 2 * (k * M + i)
        v = 2 * (k * N + j * WORLD + rank)
        a = tl.load(X + u)[:, None]
        b = tl.load(X + u + 1)[:, None]
        c = tl.load(Y + v)[None, :]
        d = tl.load(Y + v + 1)[None, :]
        real += a * c - b * d
        imag += a * d + b * c
    out = i[:, None] * (N // WORLD) + j[None, :]
    if PACKED:
        # CUDA complex64 stores real first, in the low word. Preserve both
        # IEEE bit patterns including sign bits without numerical conversion.
        lo = real.to(tl.uint32, bitcast=True).to(tl.uint64)
        hi = imag.to(tl.uint32, bitcast=True).to(tl.uint64)
        tl.store(Out + out, (lo | (hi << 32)).to(tl.int64, bitcast=True))
    else:
        tl.store(Out + out * 2, real)
        tl.store(Out + out * 2 + 1, imag)


def write(storage, state, rank, m, n, world, paths, slot, packed=False, compact=False):
    out = slot
    if slot is None:
        out = state.view(torch.int64) if packed else torch.view_as_real(state)
    y = storage[m*paths:]
    if compact:
        y = y.view(paths, n, 2)[:, rank::world, :].contiguous()
        n, world, rank = n // world, 1, 0
    _outer[(m // 16, n // (64 * world))](
        storage, y, out, rank, m, n, world, paths, slot is not None, packed
    )
