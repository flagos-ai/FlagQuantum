"""Compute real branch factors, then write only the canonical rank shard."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(X, Mat, M: tl.constexpr, H: tl.constexpr,
            START: tl.constexpr, WIDTH: tl.constexpr):
    # One block owns all partners along WIDTH independent rotation axes.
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
    side = tl.program_id(1)
    offset = side * 16 * M + idx
    x = tl.load(X + offset)
    for i in tl.static_range(WIDTH):
        other = tl.gather(x, lane ^ (1 << (shift + i)), axis=0)
        mat = Mat + (side * H + H - 1 - START - i) * 4
        c = tl.load(mat)
        s = tl.load(mat + 2)
        x = x * c + tl.where((lane & (1 << (shift + i))) == 0, -s, s) * other
    tl.store(X + offset, x)


@triton.jit
def _chain(X, Y, M: tl.constexpr, FORWARD: tl.constexpr):
    # A cross-cut CX is P0 x I + P1 x X (reverse the factors for a reverse chain).
    # Each child appends its projector bit to the parent history.
    out = tl.program_id(0) * 256 + tl.arange(0, 256)
    side = tl.program_id(1)
    choice = (out // M) & 1
    j = out % M
    if FORWARD:
        inv = j ^ (j >> 1)
        source = inv ^ tl.where(side == 1, choice * (M // 2), 0)
        keep = (side == 1) | ((j & 1) == choice)
    else:
        inv = j ^ ((j << 1) & (M - 1))
        source = inv ^ tl.where(side == 0, choice, 0)
        keep = (side == 0) | ((j // (M // 2)) == choice)
    x = tl.load(X + side * 16 * M + (out // (2 * M)) * M + source)
    tl.store(Y + side * 16 * M + out, tl.where(keep, x, 0.0))


@triton.jit
def _write(X, Y, Out, rank, M: tl.constexpr, N: tl.constexpr, WORLD: tl.constexpr,
           PATHS: tl.constexpr, INDIRECT: tl.constexpr = False,
           PACKED: tl.constexpr = False):
    if INDIRECT:
        if PACKED:
            Out = tl.load(Out).to(tl.pointer_type(tl.int64))
        else:
            Out = tl.load(Out).to(tl.pointer_type(tl.float32))
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 16)
    a = tl.load(X + row[:, None] + k[None, :] * M, mask=k[None, :] < PATHS, other=0.)
    b = tl.load(Y + k[:, None] * N + col[None, :] * WORLD + rank,
                mask=k[:, None] < PATHS, other=0.)
    value = tl.dot(a, b, input_precision="ieee")
    offset = row[:, None] * (N // WORLD) + col[None, :]
    if PACKED:
        bits = value.to(tl.uint32, bitcast=True).to(tl.uint64)
        tl.store(Out + offset, bits.to(tl.int64, bitcast=True))
    else:
        tl.store(Out + offset * 2, value)
        tl.store(Out + offset * 2 + 1, 0.0)


def execute(sweep):
    h = sweep.ir.n_wires // 2
    m = 1 << h
    state = sweep.shard_state.amplitudes
    assert state.shape == (1, m * m // sweep.world_size) and state.is_contiguous()
    # Pack literal gate matrices only. Rebuild every amplitude on every call.
    stride = 4 * h - 1
    matrices = sweep.layers.chain_coefficients
    if matrices is None:
        matrices = torch.stack([
            sweep.matrices[layer * stride + w].real.reshape(4)
            for layer in range(len(sweep.chain_directions)) for w in range(2 * h)
        ]).view(-1, 2 * h, 4)
        sweep.layers.chain_coefficients = matrices
    x = torch.zeros((2, 16, m), device=state.device, dtype=torch.float32)
    y = torch.empty_like(x)
    x[:, 0, 0] = 1.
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
        x[0], x[1], torch.view_as_real(state), sweep.rank, m, m, sweep.world_size, paths
    )
    return launches + 1, (2 * x.numel() + matrices.numel()) * 4


@triton.jit(do_not_specialize=["bit", "control", "ordinal"])
def _pair(X, Mat, bit, control, ordinal, span, MODE: tl.constexpr):
    # Each lane owns an entire pair. Child rows start after all live rows.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    lo = i + (i & -bit)
    hi = lo | bit
    a = tl.load(X + lo)
    b = tl.load(X + hi)
    if MODE == "ry":
        c = tl.load(Mat + ordinal * 4)
        s = tl.load(Mat + ordinal * 4 + 2)
        tl.store(X + lo, c * a - s * b)
        tl.store(X + hi, s * a + c * b)
    elif MODE == "cx":
        flip = (lo & control) != 0
        tl.store(X + lo, tl.where(flip, b, a))
        tl.store(X + hi, tl.where(flip, a, b))
    elif MODE == "project":
        tl.store(X + hi, 0.)
        tl.store(X + span + lo, 0.)
        tl.store(X + span + hi, b)
    else:
        tl.store(X + span + lo, b)
        tl.store(X + span + hi, a)


@triton.jit
def _cx_run(X, Y, mask):
    # Invert an adjacent descending chain in one gather.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(Y + i, tl.load(X + (i ^ ((i >> 1) & mask))))


@triton.jit
def _initial_product(X, Mat, mask, WIDTH: tl.constexpr):
    # Evaluate amplitudes of independent rotations on |0>, with the inverse
    # of the first adjacent CX run folded into the computational basis index.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    source = i ^ ((i >> 1) & mask)
    x = tl.full((256,), 1., tl.float32)
    for w in tl.static_range(WIDTH):
        c = tl.load(Mat + 4 * w)
        s = tl.load(Mat + 4 * w + 2)
        x *= tl.where((source & (1 << (WIDTH - w - 1))) != 0, s, c)
    tl.store(X + i, x)


def _factors(runs, matrices, paths, m, n, stages=None):
    if stages is not None:
        from .layer_pair import factors as paired_factors

        return paired_factors(runs, stages, matrices, paths, m, n)
    if matrices.ndim == 3:
        from .complex_cut import factors

        return factors(runs, matrices, paths, m, n)
    direct = runs[0][0][3] == "init"
    # Each branch writes every new row before it becomes live.
    storage = (matrices.new_empty if direct else matrices.new_zeros)(paths * (m + n))
    factors = [storage[:paths * m], storage[paths * m:]]
    if not direct:
        for x in factors:
            x[:1].fill_(1.)
    live = 1
    for (side, bit, control, mode, ordinal), width in runs:
        x = factors[side]
        size = (m, n)[side]
        span = live * size
        if mode == "init":
            _initial_product[(size // 256,)](x, matrices[ordinal:], control, bit)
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


@triton.jit
def _write_short(X, Y, Out, rank, M: tl.constexpr, N: tl.constexpr,
                 WORLD: tl.constexpr, PATHS: tl.constexpr, INDIRECT: tl.constexpr = False,
                 ROW_MAJOR: tl.constexpr = False, STREAMING: tl.constexpr = False):
    if INDIRECT:
        Out = tl.load(Out).to(tl.pointer_type(tl.int64))
    # Avoid a padded 16-wide contraction for short expansions. Each lane
    # writes a complete complex64 element with a zero imaginary component.
    rows: tl.constexpr = 8 if ROW_MAJOR else 32
    if ROW_MAJOR:
        # Walk contiguous columns before moving to the next row tile.
        pid = tl.program_id(0)
        row = pid // (N // 64) * rows + tl.arange(0, rows)
        col = pid % (N // 64) * 64 + tl.arange(0, 64)
    else:
        row = tl.program_id(0) * rows + tl.arange(0, rows)
        col = tl.program_id(1) * 64 + tl.arange(0, 64)
    value = tl.full((rows, 64), 0., tl.float32)
    for k in tl.static_range(PATHS):
        a = tl.load(X + k * M + row)
        b = tl.load(Y + k * N + col * WORLD + rank)
        value = tl.fma(a[:, None], b[None, :], value)
    offset = row[:, None] * (N // WORLD) + col[None, :]
    bits = value.to(tl.uint32, bitcast=True).to(tl.uint64)
    if STREAMING:
        # Each address is written once. The much smaller factor rows are
        # read repeatedly while the output passes through the cache.
        tl.store(Out + offset, bits.to(tl.int64, bitcast=True), cache_modifier=".cs")
    else:
        tl.store(Out + offset, bits.to(tl.int64, bitcast=True))


@triton.jit
def _sector_index(index, sector, MASK: tl.constexpr):
    # Insert one missing pivot bit so parity(index & MASK) equals sector.
    pivot: tl.constexpr = MASK & (-MASK)
    base = index + (index & (-pivot))
    x = base & MASK
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    parity = (x ^ (x >> 1)) & 1
    return base | ((parity ^ sector) * pivot)


@triton.jit
def _window_sum(X, Y, Out, M: tl.constexpr, N: tl.constexpr, TAIL: tl.constexpr,
                PATHS: tl.constexpr, INDIRECT: tl.constexpr,
                ROW: tl.constexpr = 0, COL: tl.constexpr = 0):
    if INDIRECT:
        Out = tl.load(Out).to(tl.pointer_type(tl.int64))
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    if ROW != 0:
        row_bit = rows // (M // 2)
        col_bit = cols // (N // 2)
        rows = _sector_index(rows % (M // 2), row_bit, ROW)
        cols = _sector_index(cols % (N // 2), col_bit, COL)
        # A whole 64x64 tile shares the same two path bits.
        group = (tl.program_id(0) // (M // 128)) * 2 + tl.program_id(1) // (N // 128)
        first = group * (PATHS // 4)
    else:
        first = 0
    count: tl.constexpr = PATHS // 4 if ROW != 0 else PATHS
    total = tl.full((64, 64), 0., tl.float32)
    for block in range(tl.cdiv(count, 32)):
        k = first + block * 32 + tl.arange(0, 32)
        a = tl.load(X + k[None, :] * M + rows[:, None], k[None, :] < PATHS, other=0.)
        b = tl.load(Y + k[:, None] * N + cols[None, :], k[:, None] < PATHS, other=0.)
        total = tl.dot(a, b, total, input_precision="ieee")
    # Undo [middle, prefix, suffix] while omitting the low rank bits.
    base = (cols // TAIL) * (M * TAIL) + (cols % TAIL)
    index = rows[:, None] * TAIL + base[None, :]
    bits = total.to(tl.uint32, bitcast=True).to(tl.uint64)
    tl.store(Out + index, bits.to(tl.int64, bitcast=True))


def write_product(storage, state, rank, m, n, world, paths, vector, slot=None, tail=0,
                  packed=False, compact=False, sectors=None, *, streaming=False):
    if tail:
        out = state.view(torch.int64) if slot is None else slot
        y = storage[m * paths:].view(paths, n)[:, rank::world].contiguous()
        _window_sum[(m // 64, n // (64 * world))](
            storage, y, out, m, n // world, (1 << tail) // world, paths, slot is not None,
            *(sectors or (0, 0)),
        )
        return
    if storage.ndim == 2:
        from .complex_cut import write

        return write(storage, state, rank, m, n, world, paths, slot, packed, compact)
    y = storage[m * paths:]
    if compact:
        # Reuse the same rank-local columns for every row tile.
        y = y.view(paths, n)[:, rank::world].contiguous()
        n, world, rank = n // world, 1, 0
    grid = (m // 32, n // (64 * world))
    if vector and paths <= 4:
        out = state.view(torch.int64) if slot is None else slot
        if compact and slot is not None and paths == 4 and n >= 64 and n % 64 == m % 8 == 0:
            _write_short[(m * n // 512,)](
                storage, y, out, rank, m, n, world, paths, True, True, streaming, num_warps=1
            )
            return
        _write_short[grid](storage, y, out, rank, m, n, world, paths,
                           slot is not None)
    else:
        out = slot
        if slot is None:
            out = state.view(torch.int64) if compact else torch.view_as_real(state)
        _write[grid](storage, y, out, rank, m, n, world, paths, slot is not None, compact)


def _local_product(runs, stages, matrices, paths, m, n, rank, world, vector, slot, *,
                   scratch=None, streaming=False, wide=False):
    from .layer_pair import factors

    storage = factors(runs, stages, matrices, paths, m, n, shard=(rank, world),
                      scratch=scratch, wide=wide)
    # The output is already rank-local. Keep packed stores, but do not
    # gather columns again or apply a second stride to the right factor.
    write_product(storage, None, 0, m, n // world, 1, paths, vector, slot, compact=True,
                  streaming=streaming)
    return storage


def _replay_to(runner, slot, state):
    # A thread-local, stream-keyed plan owns one slot and one private stream.
    # Bind the fresh shard there before launching the graph. Keep its allocation
    # live on that stream even when the caller immediately drops the result.
    caller = torch.cuda.current_stream(state.device)
    runner.stream.wait_stream(caller)
    state.record_stream(runner.stream)
    with torch.cuda.stream(runner.stream):
        slot.fill_(state.data_ptr())
        runner.graph.replay()
    caller.wait_stream(runner.stream)


def execute_product(sweep):
    plan = sweep.product_plan
    state = sweep.shard_state.amplitudes
    m = 1 << plan.split
    n = 1 << (sweep.ir.n_wires - plan.split)
    world = sweep.world_size
    assert state.shape == (1, m * n // world) and state.is_contiguous()
    matrices = sweep.layers.chain_coefficients
    if matrices is None and plan.complex_path:
        matrices = torch.view_as_real(torch.stack([
            mat.reshape(4) for mat, g in zip(sweep.matrices, sweep.ir.instructions)
            if g.name != "cx"
        ]))
        sweep.layers.chain_coefficients = matrices
    if matrices is None:
        matrices = torch.stack([
            mat.real.reshape(4) for mat, g in zip(sweep.matrices, sweep.ir.instructions)
            if g.name == "ry"
        ])
        sweep.layers.chain_coefficients = matrices
    runs = getattr(sweep, "cut_runs", None)
    if runs is None:
        runs = tuple((step, 1) for step in plan.steps)

    layers = sweep.layers
    full = getattr(sweep, "full_cut", False)
    vector = getattr(sweep, "cut_vector_write", True)
    compact = getattr(sweep, "compact_columns", False)
    packed = getattr(sweep, "packed_complex", False)
    slot = None
    if full:
        if layers.cut_destination is None:
            layers.cut_destination = torch.empty((), device=state.device, dtype=torch.int64)
        slot = layers.cut_destination

    stages = None
    if getattr(sweep, "pair_layers", False) and not plan.tail and not plan.complex_path:
        from .layer_pair import schedule

        stages = schedule(runs, m, n, plan.paths, getattr(sweep, "bidirectional", False))
    sectors = getattr(layers, "window_sectors", None)
    layers.paired_stages = stages
    local_end = (full and compact and stages is not None and world in (8, 16)
                 and getattr(sweep, "local_end", False))
    layers.local_end = local_end
    scratch = None

    def compute():
        if local_end:
            return _local_product(runs, stages, matrices, plan.paths, m, n,
                                  sweep.rank, world, vector, slot, scratch=scratch,
                                  streaming=getattr(sweep, "streaming_store", False),
                                  wide=getattr(sweep, "wide_rotations", False))
        factors = _factors(runs, matrices, plan.paths, m, n, stages)
        if full:
            write_product(factors, state, sweep.rank, m, n, world, plan.paths, vector, slot, plan.tail, packed, compact, sectors)
        return factors
    runner = None
    if getattr(sweep, "cut_graph", False):
        from flagquantum.compute.local.pytorch import capture_cuda_graph

        if not layers.factor_capture_attempted and getattr(layers, "factor_warmed", False):
            layers.factor_capture_attempted = True
            inputs = (matrices, slot) if full else (matrices,)
            if local_end and vector and plan.paths == 4 and getattr(sweep, "origin_workspace", False):
                # This path only forms views and launches Triton kernels. Both
                # factor arrays now share the allocation stream of the slot.
                size = plan.paths * (m + n)
                scratch = (matrices.new_empty(size), matrices.new_empty(size))
                inputs = (*inputs, *scratch)
            layers.factor_graph = capture_cuda_graph(state.device, inputs, compute, warmed=True)
            if layers.factor_graph is not None and scratch is not None:
                layers.origin_scratch = scratch
        runner = layers.factor_graph
        layers.factor_warmed = True
    if full:
        if runner is None:
            slot.fill_(state.data_ptr())
            compute()
        else:
            _replay_to(runner, slot, state)
            layers.cut_replays += 1
        scratch = (m + n) * plan.paths * (2 if plan.complex_path else 1) + matrices.numel() + 2
    else:
        storage = runner.replay() if runner is not None else compute()
        write_product(storage, state, sweep.rank, m, n, world, plan.paths, vector, tail=plan.tail, packed=packed, compact=compact)
        scratch = storage.numel() + matrices.numel()
    gather = int(compact and not plan.tail and world > 1 and not local_end)
    if plan.tail or gather:
        scratch += plan.paths * (n // world) * (2 if plan.complex_path else 1)
    if stages is not None:
        scratch += (m + n) * plan.paths
        initial = 1 if local_end else 2
        return initial + 2 * (len(stages)-1) + 1 + 1 + gather, scratch * 4
    if any(width > 1 and step[3] == "cx" for step, width in runs):
        scratch += max(m, n) * plan.paths
    if runner is not None and not full:
        scratch += storage.numel()
    return len(runs) + 1 + gather, scratch * 4
