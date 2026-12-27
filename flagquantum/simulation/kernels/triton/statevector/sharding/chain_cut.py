"""Compute real branch factors, then write only the canonical rank shard."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import triton.language as tl

if TYPE_CHECKING:

    from ..._jit import jit

    Runs = tuple[tuple[tuple[int, int, int, str, int], int], ...]
    Stages = tuple[tuple[int, int, int, int, int], ...]
else:
    from triton import jit


@jit
def _rotate(
    x_ptr: tl.tensor,
    mat_ptr: tl.tensor,
    m: tl.constexpr,
    h: tl.constexpr,
    start: tl.constexpr,
    width: tl.constexpr,
) -> None:
    # One block owns all partners along width independent rotation axes.
    lane = tl.arange(0, 256)
    pid = tl.program_id(0)
    if start + width <= 8:
        idx = pid * 256 + lane
    else:
        kept = pid * (256 >> width) + (lane & ((256 >> width) - 1))
        idx = (
            (kept & ((1 << start) - 1))
            | ((kept >> start) << (start + width))
            | ((lane >> (8 - width)) << start)
        )
    shift: tl.constexpr = start if start + width <= 8 else 8 - width
    side = tl.program_id(1)
    offset = side * 16 * m + idx
    x = tl.load(x_ptr + offset)
    for i in tl.static_range(width):
        other = tl.gather(x, lane ^ (1 << (shift + i)), axis=0)
        mat = mat_ptr + (side * h + h - 1 - start - i) * 4
        c = tl.load(mat)
        s = tl.load(mat + 2)
        x = x * c + tl.where((lane & (1 << (shift + i))) == 0, -s, s) * other
    tl.store(x_ptr + offset, x)


@jit
def _chain(
    x_ptr: tl.tensor, y_ptr: tl.tensor, m: tl.constexpr, forward: tl.constexpr
) -> None:
    # a cross-cut cx is p0 x i + p1 x x_ptr (reverse the factors for a reverse chain).
    # Each child appends its projector bit to the parent history.
    out = tl.program_id(0) * 256 + tl.arange(0, 256)
    side = tl.program_id(1)
    choice = (out // m) & 1
    j = out % m
    if forward:
        inv = j ^ (j >> 1)
        source = inv ^ tl.where(side == 1, choice * (m // 2), 0)
        keep = (side == 1) | ((j & 1) == choice)
    else:
        inv = j ^ ((j << 1) & (m - 1))
        source = inv ^ tl.where(side == 0, choice, 0)
        keep = (side == 0) | ((j // (m // 2)) == choice)
    x = tl.load(x_ptr + side * 16 * m + (out // (2 * m)) * m + source)
    tl.store(y_ptr + side * 16 * m + out, tl.where(keep, x, 0.0))


@jit
def _write(
    x_ptr: tl.tensor,
    y_ptr: tl.tensor,
    out_ptr: tl.tensor,
    rank: tl.tensor,
    m: tl.constexpr,
    n: tl.constexpr,
    world: tl.constexpr,
    paths: tl.constexpr,
    indirect: tl.constexpr = False,
    packed: tl.constexpr = False,
    fp64: tl.constexpr = False,
    row_major: tl.constexpr = False,
    streaming: tl.constexpr = False,
) -> None:
    if indirect:
        if packed:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.int64))
        elif fp64:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.float64))
        else:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.float32))
    rows: tl.constexpr = 32
    if row_major:
        # Keep adjacent output tiles on neighboring rows so the full graph
        # writes each rank-local shard in address order.
        pid = tl.program_id(0)
        col_tiles: tl.constexpr = n // (64 * world)
        row = pid // col_tiles * rows + tl.arange(0, rows)
        col = pid % col_tiles * 64 + tl.arange(0, 64)
    else:
        row = tl.program_id(0) * rows + tl.arange(0, rows)
        col = tl.program_id(1) * 64 + tl.arange(0, 64)
    if fp64:
        value = tl.zeros((32, 64), tl.float64)
        for k in tl.static_range(paths):
            a = tl.load(x_ptr + row + k * m)
            b = tl.load(y_ptr + k * n + col * world + rank)
            value = tl.fma(a[:, None], b[None, :], value)
    else:
        k = tl.arange(0, 16)
        if paths == 16:
            a = tl.load(x_ptr + row[:, None] + k[None, :] * m)
            b = tl.load(y_ptr + k[:, None] * n + col[None, :] * world + rank)
        else:
            a = tl.load(
                x_ptr + row[:, None] + k[None, :] * m,
                mask=k[None, :] < paths,
                other=0.0,
            )
            b = tl.load(
                y_ptr + k[:, None] * n + col[None, :] * world + rank,
                mask=k[:, None] < paths,
                other=0.0,
            )
        value = tl.dot(a, b, input_precision="ieee")
    offset = row[:, None] * (n // world) + col[None, :]
    if packed:
        bits = value.to(tl.uint32, bitcast=True).to(tl.uint64)
        if streaming:
            tl.store(
                out_ptr + offset,
                bits.to(tl.int64, bitcast=True),
                cache_modifier=".cs",
            )
        else:
            tl.store(out_ptr + offset, bits.to(tl.int64, bitcast=True))
    elif fp64:
        tl.store(out_ptr + offset * 2, value)
        tl.store(out_ptr + offset * 2 + 1, 0.0)
    else:
        tl.store(out_ptr + offset * 2, value)
        tl.store(out_ptr + offset * 2 + 1, 0.0)


def execute(sweep: Any) -> tuple[int, int]:
    h = sweep.ir.n_wires // 2
    m = 1 << h
    state = sweep.shard_state.amplitudes
    assert state.shape == (1, m * m // sweep.world_size) and state.is_contiguous()
    # Pack literal gate matrices only. Rebuild every amplitude on every call.
    stride = 4 * h - 1
    matrices = sweep.layers.chain_coefficients
    if matrices is None:
        matrices = torch.stack(
            [
                sweep.matrices[layer * stride + w].real.reshape(4)
                for layer in range(len(sweep.chain_directions))
                for w in range(2 * h)
            ]
        ).view(-1, 2 * h, 4)
        sweep.layers.chain_coefficients = matrices
    x = torch.zeros((2, 16, m), device=state.device, dtype=matrices.dtype)
    y = torch.empty_like(x)
    x[:, 0, 0] = 1.0
    paths = 1
    launches = 0
    for layer, forward in enumerate(sweep.chain_directions):
        for start in range(0, h, 4):
            _rotate[(paths * m // 256, 2)](
                x, matrices[layer], m, h, start, min(4, h - start)
            )
            launches += 1
        paths *= 2
        _chain[(paths * m // 256, 2)](x, y, m, forward)
        launches += 1
        x, y = y, x
    _write[(m // 32, m // (64 * sweep.world_size))](
        x[0],
        x[1],
        torch.view_as_real(state),
        sweep.rank,
        m,
        m,
        sweep.world_size,
        paths,
        fp64=matrices.dtype == torch.float64,
    )
    return launches + 1, (2 * x.numel() + matrices.numel()) * matrices.element_size()


@jit(do_not_specialize=["bit", "control", "ordinal"])
def _pair(
    x_ptr: tl.tensor,
    mat_ptr: tl.tensor,
    bit: tl.tensor,
    control: tl.tensor,
    ordinal: tl.tensor,
    span: tl.tensor,
    mode: tl.constexpr,
) -> None:
    # Each lane owns an entire pair. Child rows start after all live rows.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    lo = i + (i & -bit)
    hi = lo | bit
    a = tl.load(x_ptr + lo)
    b = tl.load(x_ptr + hi)
    if mode == "ry":
        c = tl.load(mat_ptr + ordinal * 4)
        s = tl.load(mat_ptr + ordinal * 4 + 2)
        tl.store(x_ptr + lo, c * a - s * b)
        tl.store(x_ptr + hi, s * a + c * b)
    elif mode == "cx":
        flip = (lo & control) != 0
        tl.store(x_ptr + lo, tl.where(flip, b, a))
        tl.store(x_ptr + hi, tl.where(flip, a, b))
    elif mode == "project":
        tl.store(x_ptr + hi, 0.0)
        tl.store(x_ptr + span + lo, 0.0)
        tl.store(x_ptr + span + hi, b)
    else:
        tl.store(x_ptr + span + lo, b)
        tl.store(x_ptr + span + hi, a)


@jit
def _cx_run(x_ptr: tl.tensor, y_ptr: tl.tensor, mask: tl.tensor) -> None:
    # Invert an adjacent descending chain in one gather.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(y_ptr + i, tl.load(x_ptr + (i ^ ((i >> 1) & mask))))


@jit
def _initial_product(
    x_ptr: tl.tensor,
    mat_ptr: tl.tensor,
    mask: tl.tensor,
    width: tl.constexpr,
    fp64: tl.constexpr = False,
) -> None:
    # Evaluate amplitudes of independent rotations on |0>, with the inverse
    # of the first adjacent cx run folded into the computational basis index.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    source = i ^ ((i >> 1) & mask)
    if fp64:
        x = tl.full((256,), 1.0, tl.float64)
    else:
        x = tl.full((256,), 1.0, tl.float32)
    for w in tl.static_range(width):
        c = tl.load(mat_ptr + 4 * w)
        s = tl.load(mat_ptr + 4 * w + 2)
        x *= tl.where((source & (1 << (width - w - 1))) != 0, s, c)
    tl.store(x_ptr + i, x)


def _factors(
    runs: Runs,
    matrices: torch.Tensor,
    paths: int,
    m: int,
    n: int,
    stages: Stages | None = None,
) -> torch.Tensor:
    if stages is not None:
        from .layer_pair import factors as paired_factors

        return paired_factors(runs, stages, matrices, paths, m, n)
    if matrices.ndim == 3:
        from .complex_cut import factors as complex_factors

        return complex_factors(runs, matrices, paths, m, n)
    direct = runs[0][0][3] == "init"
    # Each branch writes every new row before it becomes live.
    storage = (matrices.new_empty if direct else matrices.new_zeros)(paths * (m + n))
    factors = [storage[: paths * m], storage[paths * m :]]
    if not direct:
        for x in factors:
            x[:1].fill_(1.0)
    live = 1
    for (side, bit, control, mode, ordinal), width in runs:
        x = factors[side]
        size = (m, n)[side]
        span = live * size
        if mode == "init":
            _initial_product[(size // 256,)](
                x,
                matrices[ordinal:],
                control,
                bit,
                fp64=matrices.dtype == torch.float64,
            )
        elif width > 1 and mode == "ry":
            start = bit.bit_length() - width
            # The single-side grid has side index zero. Point Mat at the
            # first rotation so the lowest bit consumes the last matrix.
            _rotate[(span // 256, 1)](
                x, matrices[ordinal:], size, start + width, start, width
            )
        elif width > 1 and mode == "cx":
            tmp = torch.empty_like(x[:span])
            mask = 2 * bit - (bit >> (width - 1))
            _cx_run[(span // 256,)](x, tmp, mask)
            x[:span].copy_(tmp)
        else:
            _pair[(span // 512,)](x, matrices, bit, control, ordinal, span, mode)
            if mode == "branch":
                live *= 2
    assert live == paths
    return storage


@jit
def _write_short(
    x_ptr: tl.tensor,
    y_ptr: tl.tensor,
    out_ptr: tl.tensor,
    rank: tl.tensor,
    m: tl.constexpr,
    n: tl.constexpr,
    world: tl.constexpr,
    paths: tl.constexpr,
    indirect: tl.constexpr = False,
    row_major: tl.constexpr = False,
    streaming: tl.constexpr = False,
    fp64: tl.constexpr = False,
) -> None:
    if indirect:
        if fp64:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.float64))
        else:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.int64))
    # Avoid a padded 16-wide contraction for short expansions. Each lane
    # writes a complete real factor element with a zero imaginary component.
    rows: tl.constexpr = 8 if row_major else 32
    if row_major:
        # Walk contiguous columns before moving to the next row tile.
        pid = tl.program_id(0)
        row = pid // (n // 64) * rows + tl.arange(0, rows)
        col = pid % (n // 64) * 64 + tl.arange(0, 64)
    else:
        row = tl.program_id(0) * rows + tl.arange(0, rows)
        col = tl.program_id(1) * 64 + tl.arange(0, 64)
    if fp64:
        value = tl.full((rows, 64), 0.0, tl.float64)
    else:
        value = tl.full((rows, 64), 0.0, tl.float32)
    for k in tl.static_range(paths):
        a = tl.load(x_ptr + k * m + row)
        b = tl.load(y_ptr + k * n + col * world + rank)
        value = tl.fma(a[:, None], b[None, :], value)
    offset = row[:, None] * (n // world) + col[None, :]
    if fp64:
        pair = tl.join(value, tl.zeros((rows, 64), tl.float64))
        pointers = out_ptr + offset[:, :, None] * 2 + tl.arange(0, 2)[None, None, :]
        if streaming:
            tl.store(pointers, pair, cache_modifier=".cs")
        else:
            tl.store(pointers, pair)
    else:
        bits = value.to(tl.uint32, bitcast=True).to(tl.uint64)
        if streaming:
            # Each address is written once. The much smaller factor rows are
            # read repeatedly while the output passes through the cache.
            tl.store(
                out_ptr + offset, bits.to(tl.int64, bitcast=True), cache_modifier=".cs"
            )
        else:
            tl.store(out_ptr + offset, bits.to(tl.int64, bitcast=True))


@jit
def _write_fp64_compact_short(
    x_ptr: tl.tensor,
    y_ptr: tl.tensor,
    out_ptr: tl.tensor,
    m: tl.constexpr,
    n: tl.constexpr,
    paths: tl.constexpr,
    streaming: tl.constexpr,
) -> None:
    # Keep the outer product in a flat 64x16 tile so the compiler reuses each
    # row and column factor. A separate contiguous address vector places the
    # interleaved pairs in the store layout with fewer shared-memory layout
    # conversions than interleaving the pointers.
    out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.float64))
    tile_rows: tl.constexpr = 64
    tile_cols: tl.constexpr = 16
    tile_size: tl.constexpr = tile_rows * tile_cols
    index = tl.arange(0, tile_size)
    row = tl.program_id(0) * tile_rows + index // tile_cols
    col = tl.program_id(1) * tile_cols + index % tile_cols
    value = tl.full((tile_size,), 0.0, tl.float64)
    for k in tl.static_range(paths):
        a = tl.load(x_ptr + k * m + row)
        b = tl.load(y_ptr + k * n + col)
        value = tl.fma(a, b, value)
    pair = tl.interleave(value, tl.zeros((tile_size,), tl.float64))
    j = tl.arange(0, tile_size * 2)
    row = tl.program_id(0) * tile_rows + j // (tile_cols * 2)
    col = tl.program_id(1) * tile_cols + (j // 2) % tile_cols
    parity = j & 1
    pointers = out_ptr + (row * n + col) * 2 + parity
    if streaming:
        tl.store(pointers, pair, cache_modifier=".cs")
    else:
        tl.store(pointers, pair)


@jit
def _sector_index(index: tl.tensor, sector: tl.tensor, mask: tl.constexpr) -> tl.tensor:
    # Insert one missing pivot bit so parity(index & mask) equals sector.
    pivot: tl.constexpr = mask & (-mask)
    base = index + (index & (-pivot))
    x = base & mask
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    parity = (x ^ (x >> 1)) & 1
    return base | ((parity ^ sector) * pivot)


@jit
def _window_sum(
    x_ptr: tl.tensor,
    y_ptr: tl.tensor,
    out_ptr: tl.tensor,
    m: tl.constexpr,
    n: tl.constexpr,
    tail: tl.constexpr,
    paths: tl.constexpr,
    indirect: tl.constexpr,
    row: tl.constexpr = 0,
    col: tl.constexpr = 0,
    fp64: tl.constexpr = False,
) -> None:
    if indirect:
        if fp64:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.float64))
        else:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.int64))
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    if row != 0:
        row_bit = rows // (m // 2)
        col_bit = cols // (n // 2)
        rows = _sector_index(rows % (m // 2), row_bit, row)
        cols = _sector_index(cols % (n // 2), col_bit, col)
        # a whole 64x64 tile shares the same two path bits.
        group = (tl.program_id(0) // (m // 128)) * 2 + tl.program_id(1) // (n // 128)
        first = group * (paths // 4)
    else:
        first = 0
    count: tl.constexpr = paths // 4 if row != 0 else paths
    if fp64:
        total = tl.zeros((64, 64), tl.float64)
        for block in range(tl.cdiv(count, 32)):
            base = first + block * 32
            for offset in tl.static_range(32):
                k = base + offset
                valid = k < first + count
                a = tl.load(x_ptr + k * m + rows, mask=valid, other=0.0)
                b = tl.load(y_ptr + k * n + cols, mask=valid, other=0.0)
                total = tl.fma(a[:, None], b[None, :], total)
    else:
        total = tl.full((64, 64), 0.0, tl.float32)
        for block in range(tl.cdiv(count, 32)):
            k = first + block * 32 + tl.arange(0, 32)
            a = tl.load(
                x_ptr + k[None, :] * m + rows[:, None],
                k[None, :] < first + count,
                other=0.0,
            )
            b = tl.load(
                y_ptr + k[:, None] * n + cols[None, :],
                k[:, None] < first + count,
                other=0.0,
            )
            total = tl.dot(a, b, total, input_precision="tf32x3")
    # Undo [middle, prefix, suffix] while omitting the low rank bits.
    base = (cols // tail) * (m * tail) + (cols % tail)
    index = rows[:, None] * tail + base[None, :]
    if fp64:
        tl.store(out_ptr + index * 2, total)
        tl.store(out_ptr + index * 2 + 1, 0.0)
    else:
        bits = total.to(tl.uint32, bitcast=True).to(tl.uint64)
        tl.store(out_ptr + index, bits.to(tl.int64, bitcast=True))


def write_product(
    storage: torch.Tensor,
    state: torch.Tensor | None,
    rank: int,
    m: int,
    n: int,
    world: int,
    paths: int,
    vector: bool,
    slot: torch.Tensor | None = None,
    tail: int = 0,
    packed: bool = False,
    compact: bool = False,
    sectors: tuple[int, int] | None = None,
    *,
    streaming: bool = False,
) -> None:
    fp64 = storage.dtype == torch.float64
    if storage.dtype not in (torch.float32, torch.float64):
        raise TypeError("product factors must use float32 or float64")
    if fp64 and packed:
        raise NotImplementedError("complex128 factors cannot use packed stores")
    if tail:
        if slot is None:
            assert state is not None
            out = torch.view_as_real(state) if fp64 else state.view(torch.int64)
        else:
            out = slot
        y = storage[m * paths :].view(paths, n)[:, rank::world].contiguous()
        _window_sum[(m // 64, n // (64 * world))](
            storage,
            y,
            out,
            m,
            n // world,
            (1 << tail) // world,
            paths,
            slot is not None,
            *(sectors or (0, 0)),
            fp64=fp64,
        )
        return
    if storage.ndim == 2:
        from .complex_cut import write

        return write(storage, state, rank, m, n, world, paths, slot, packed, compact)
    y = storage[m * paths :]
    if compact:
        # Reuse the same rank-local columns for every row tile.
        y = y.view(paths, n)[:, rank::world].contiguous()
        n, world, rank = n // world, 1, 0
    grid = (m // 32, n // (64 * world))
    if vector and paths <= 4:
        if slot is None:
            assert state is not None
            out = torch.view_as_real(state) if fp64 else state.view(torch.int64)
        else:
            out = slot
        if (
            compact
            and slot is not None
            and paths == 4
            and n >= 64
            and n % 64 == m % 8 == 0
        ):
            if fp64 and m % 64 == 0:
                _write_fp64_compact_short[(m // 64, n // 16)](
                    storage,
                    y,
                    out,
                    m,
                    n,
                    paths,
                    streaming,
                    num_warps=4,
                )
                return
            _write_short[(m * n // 512,)](
                storage,
                y,
                out,
                rank,
                m,
                n,
                world,
                paths,
                True,
                True,
                streaming,
                fp64=fp64,
                # complex128 stores twice as many bytes per output element as
                # complex64. A full CTA keeps the rank-local write saturated;
                # complex64 needs enough warps to cover the packed stores.
                num_warps=16 if fp64 else 4,
            )
            return
        _write_short[grid](
            storage,
            y,
            out,
            rank,
            m,
            n,
            world,
            paths,
            slot is not None,
            fp64=fp64,
        )
    else:
        if slot is not None:
            out = slot
        else:
            assert state is not None
            out = (
                torch.view_as_real(state)
                if fp64 or not compact
                else state.view(torch.int64)
            )
        if (
            vector
            and paths == 16
            and compact
            and not fp64
            and m % 32 == 0
            and n % 64 == 0
        ):
            _write[(m * n // (32 * 64),)](
                storage,
                y,
                out,
                rank,
                m,
                n,
                world,
                paths,
                slot is not None,
                True,
                row_major=True,
                streaming=streaming,
                num_warps=4,
            )
        else:
            _write[grid](
                storage,
                y,
                out,
                rank,
                m,
                n,
                world,
                paths,
                slot is not None,
                compact and not fp64,
                fp64=fp64,
            )


def _local_product(
    runs: Runs,
    stages: Stages | None,
    matrices: torch.Tensor,
    paths: int,
    m: int,
    n: int,
    rank: int,
    world: int,
    vector: bool,
    slot: torch.Tensor | None,
    *,
    scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    streaming: bool = False,
    wide: bool = False,
) -> torch.Tensor:
    from .layer_pair import factors

    assert stages is not None
    storage = factors(
        runs,
        stages,
        matrices,
        paths,
        m,
        n,
        shard=(rank, world),
        scratch=scratch,
        wide=wide,
    )
    # The output is already rank-local. Keep packed stores, but do not
    # gather columns again or apply a second stride to the right factor.
    write_product(
        storage,
        None,
        0,
        m,
        n // world,
        1,
        paths,
        vector,
        slot,
        compact=True,
        streaming=streaming,
    )
    return storage
