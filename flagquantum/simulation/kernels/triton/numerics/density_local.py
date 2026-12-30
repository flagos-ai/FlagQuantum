"""Single-pass complex density updates on disjoint local matrix blocks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _insert_zero(index: tl.tensor, bit: tl.tensor) -> tl.tensor:
    low = index & (bit - 1)
    return (index - low) * 2 + low


@jit
def _sandwich(
    real: tl.tensor,
    imag: tl.tensor,
    matrix: tl.tensor,
    batch_offset: tl.tensor,
    width: tl.constexpr,
) -> tuple[tuple[tl.tensor, ...], tuple[tl.tensor, ...]]:
    # The local operator is common to every lane in the program.
    ar = ()  # type: tuple[tl.tensor, ...]
    ai = ()  # type: tuple[tl.tensor, ...]
    for t in tl.static_range(width * width):
        ar += (tl.load(matrix + batch_offset + 2 * t),)
        ai += (tl.load(matrix + batch_offset + 2 * t + 1),)
    lr = ()  # type: tuple[tl.tensor, ...]
    li = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(width):
        for j in tl.static_range(width):
            x = 0.0
            y = 0.0
            for k in tl.static_range(width):
                a = ar[i * width + k]
                b = ai[i * width + k]
                u = real[k * width + j]
                v = imag[k * width + j]
                x += a * u - b * v
                y += a * v + b * u
            lr += (x,)
            li += (y,)
    rr = ()  # type: tuple[tl.tensor, ...]
    ri = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(width):
        for j in tl.static_range(width):
            x = 0.0
            y = 0.0
            for k in tl.static_range(width):
                a = ar[j * width + k]
                b = ai[j * width + k]
                u = lr[i * width + k]
                v = li[i * width + k]
                x += a * u + b * v
                y += a * v - b * u
            rr += (x,)
            ri += (y,)
    return rr, ri


@jit
def _block_addresses(
    first: tl.tensor,
    second: tl.tensor,
    spectator_bits: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
) -> tuple[tl.tensor, ...]:
    batch = tl.program_id(1)
    lane = tl.program_id(0) * block + tl.arange(0, block)
    # A single compiled variant covers different register sizes and qubit positions.
    dimension = width << spectator_bits
    row = lane >> spectator_bits
    col = lane & ((1 << spectator_bits) - 1)
    if width == 2:
        row = _insert_zero(row, first)
        col = _insert_zero(col, first)
        offsets = (0, first)  # type: tuple[tl.tensor, ...]
    else:
        lo = tl.minimum(first, second)
        hi = tl.maximum(first, second)
        row = _insert_zero(_insert_zero(row, lo), hi)
        col = _insert_zero(_insert_zero(col, lo), hi)
        offsets = (0, second, first, first + second)
    # At 16 qubits, the last interleaved complex component has index 2**33-1.
    base = (batch.to(tl.int64) * dimension + row) * dimension + col
    addresses = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(width):
        for j in tl.static_range(width):
            index = base + offsets[i] * dimension.to(tl.int64) + offsets[j]
            addresses += (index * 2,)
    return addresses


@jit(do_not_specialize=["first", "second", "spectator_bits"])
def _density_blocks(
    rho: tl.tensor,
    out: tl.tensor,
    op: tl.tensor,
    other: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    stride: tl.tensor,
    other_stride: tl.tensor,
    spectator_bits: tl.tensor,
    width: tl.constexpr,
    terms: tl.constexpr,
    block: tl.constexpr,
) -> None:
    batch = tl.program_id(1)
    addresses = _block_addresses(first, second, spectator_bits, width, block)
    real = ()  # type: tuple[tl.tensor, ...]
    imag = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(width):
        for j in tl.static_range(width):
            idx = addresses[i * width + j]
            real += (tl.load(rho + idx),)
            imag += (tl.load(rho + idx + 1),)
    rr, ri = _sandwich(real, imag, op, batch * stride, width)
    if terms >= 2:
        sr, si = _sandwich(real, imag, other, batch * other_stride, width)
    if terms >= 3:
        tr, ti = _sandwich(real, imag, other, batch * other_stride + 8, width)
    if terms == 4:
        ur, ui = _sandwich(real, imag, other, batch * other_stride + 16, width)
    for i in tl.static_range(width):
        for j in tl.static_range(width):
            idx = addresses[i * width + j]
            x = rr[i * width + j]
            y = ri[i * width + j]
            if terms >= 2:
                x += sr[i * width + j]
                y += si[i * width + j]
            if terms >= 3:
                x += tr[i * width + j]
                y += ti[i * width + j]
            if terms == 4:
                x += ur[i * width + j]
                y += ui[i * width + j]
            tl.store(out + idx, x)
            tl.store(out + idx + 1, y)


@jit(do_not_specialize=["first", "second", "bits"])
def _cx_update(
    data: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    bits: tl.tensor,
    block: tl.constexpr,
) -> None:
    # Three nontrivial (row control, column control) sectors. In each
    # sector the selected target bit is zero on exactly one end of a swap.
    sector = tl.program_id(2) + 1
    lane = tl.program_id(0) * block + tl.arange(0, block)
    row_active = sector >= 2
    col_active = (sector & 1) != 0
    col_bits = bits - 2 + row_active.to(tl.int32)
    row = lane >> col_bits
    col = lane & ((1 << col_bits) - 1)
    lo = tl.minimum(first, second)
    hi = tl.maximum(first, second)
    if row_active:
        row = _insert_zero(_insert_zero(row, lo), hi) + first
        col = _insert_zero(col, first)
    else:
        row = _insert_zero(row, first)
        col = _insert_zero(_insert_zero(col, lo), hi)
    col += tl.where(col_active, first, 0)
    base = (tl.program_id(1).to(tl.int64) << bits) + row
    left = (base << bits) + col
    right = ((base ^ tl.where(row_active, second, 0)) << bits) + (
        col ^ tl.where(col_active, second, 0)
    )
    x = tl.load(data + left)
    y = tl.load(data + right)
    tl.store(data + left, y)
    tl.store(data + right, x)


@jit(do_not_specialize=["first", "second", "bits"])
def _cz_update(
    data: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    bits: tl.tensor,
    block: tl.constexpr,
) -> None:
    lane = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    index = lane >> 1
    row = index >> bits
    col = index & ((1 << bits) - 1)
    base = tl.program_id(1).to(tl.int64) << (2 * bits + 1)
    both = first | second
    active = ((row & both) == both) != ((col & both) == both)
    value = tl.load(data + base + lane, active, 0.0)
    tl.store(data + base + lane, -value, active)


@jit(do_not_specialize=["first", "bits"])
def _phase_update(
    data: tl.tensor,
    diag: tl.tensor,
    first: tl.tensor,
    bits: tl.tensor,
    block: tl.constexpr,
) -> None:
    # Only opposite row and column target bits need a phase correction.
    lane = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    col = lane & ((1 << bits) - 1)
    row = _insert_zero(lane >> bits, first) + (first ^ (col & first))
    base = (tl.program_id(1).to(tl.int64) << bits) + row
    offset = 2 * ((base << bits) + col)
    ar = tl.load(diag)
    ai = tl.load(diag + 1)
    br = tl.load(diag + 2)
    bi = tl.load(diag + 3)
    real = ar * br + ai * bi
    imag = tl.where((col & first) != 0, ai * br - ar * bi, ar * bi - ai * br)
    x = tl.load(data + offset)
    y = tl.load(data + offset + 1)
    tl.store(data + offset, real * x - imag * y)
    tl.store(data + offset + 1, imag * x + real * y)


@jit(do_not_specialize=["first", "second", "bits"])
def _diagonal_update(
    data: tl.tensor,
    diag: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    bits: tl.tensor,
    pair: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row = index >> bits
    r = ((row & first) != 0).to(tl.int32)
    c = ((index & first) != 0).to(tl.int32)
    if pair:
        r = 2 * r + ((row & second) != 0).to(tl.int32)
        c = 2 * c + ((index & second) != 0).to(tl.int32)
    offset = 2 * (index + (tl.program_id(1).to(tl.int64) << (2 * bits)))
    ar = tl.load(diag + 2 * r)
    ai = tl.load(diag + 2 * r + 1)
    br = tl.load(diag + 2 * c)
    bi = tl.load(diag + 2 * c + 1)
    real = ar * br + ai * bi
    imag = ai * br - ar * bi
    u = tl.load(data + offset)
    v = tl.load(data + offset + 1)
    tl.store(data + offset, u * real - v * imag)
    tl.store(data + offset + 1, u * imag + v * real)


@jit(do_not_specialize=["first", "bits"])
def _noise_update(
    data: tl.tensor,
    coeff: tl.tensor,
    first: tl.tensor,
    bits: tl.tensor,
    block: tl.constexpr,
) -> None:
    # A real, parity-preserving superoperator mixes populations with each
    # other and coherences with each other. No Hermiticity assumption.
    lane = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    col = lane & ((2 << bits) - 1)
    row = _insert_zero(lane >> (bits + 1), first)
    a = ((tl.program_id(1).to(tl.int64) << bits) + row) << (bits + 1)
    left = a + col
    right = (a + (first.to(tl.int64) << (bits + 1))) + (col ^ (2 * first))
    off = tl.where((col & (2 * first)) != 0, 4, 0)
    x = tl.load(data + left)
    y = tl.load(data + right)
    u = tl.load(coeff + off) * x + tl.load(coeff + off + 1) * y
    v = tl.load(coeff + off + 2) * x + tl.load(coeff + off + 3) * y
    tl.store(data + left, u)
    tl.store(data + right, v)


@jit(do_not_specialize=["bits"])
def _monomial_update(
    data: tl.tensor,
    out: tl.tensor,
    table: tl.tensor,
    bits: tl.tensor,
    diagonal: tl.constexpr,
    swap: tl.constexpr,
    phase: tl.constexpr,
    block: tl.constexpr,
) -> None:
    # The table lists the source basis index and weight for each output row.
    # An in-place permutation is split into involutions, each owned by the
    # lower of the two addresses. No symmetry of the density is required.
    lane = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    dim = 1 << bits
    row = lane >> bits
    col = lane & (dim - 1)
    base = tl.program_id(1).to(tl.int64) << (bits * 2)
    if diagonal:
        partner = lane
    else:
        r = tl.load(table + row).to(tl.int64)
        c = tl.load(table + col).to(tl.int64)
        partner = (r << bits) + c
    if swap:
        active = lane <= partner
    else:
        active = lane >= 0
    src = 2 * (base + partner)
    dst = 2 * (base + lane)
    u = tl.load(data + src, active, 0.0)
    v = tl.load(data + src + 1, active, 0.0)
    if swap:
        x = tl.load(data + dst, active, 0.0)
        y = tl.load(data + dst + 1, active, 0.0)
    if phase:
        ar = tl.load(table + dim + row)
        ai = tl.load(table + 2 * dim + row)
        br = tl.load(table + dim + col)
        bi = tl.load(table + 2 * dim + col)
        real = ar * br + ai * bi
        imag = ai * br - ar * bi
        u, v = u * real - v * imag, u * imag + v * real
        if swap:
            cr = tl.load(table + dim + r)
            ci = tl.load(table + 2 * dim + r)
            dr = tl.load(table + dim + c)
            di = tl.load(table + 2 * dim + c)
            re = cr * dr + ci * di
            im = ci * dr - cr * di
            x, y = x * re - y * im, x * im + y * re
    tl.store(out + dst, u, active)
    tl.store(out + dst + 1, v, active)
    if swap:
        tl.store(out + src, x, lane < partner)
        tl.store(out + src + 1, y, lane < partner)


def _monomial_launch(rho: torch.Tensor, table: torch.Tensor, kind: str) -> torch.Tensor:
    batch, dim, _ = rho.shape
    if (
        table.device != rho.device
        or table.dtype != rho.real.dtype
        or not table.is_contiguous()
        or table.shape != (3, dim)
        or dim > 65536
        or batch > 65535
    ):
        raise ValueError("invalid frozen monomial table")
    swap = kind in ("swap", "weighted_swap")
    diagonal = kind == "diagonal"
    out = rho if swap or diagonal else torch.empty_like(rho)
    block = min(dim * dim, 256)
    _monomial_update[(dim * dim // block, batch)](
        torch.view_as_real(rho),
        torch.view_as_real(out),
        table,
        dim.bit_length() - 1,
        diagonal,
        swap,
        kind != "swap",
        block,
    )
    if out is rho:
        torch.autograd.graph.increment_version(rho)
    return out


@jit(do_not_specialize=["first", "bits"])
def _real_map_update(
    data: tl.tensor,
    coeff: tl.tensor,
    first: tl.tensor,
    bits: tl.tensor,
    block: tl.constexpr,
) -> None:
    # Real superoperators act independently on real and imaginary lanes.
    lane = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    col = _insert_zero(lane & ((1 << bits) - 1), 2 * first)
    row = _insert_zero(lane >> bits, first)
    base = (((tl.program_id(1).to(tl.int64) << bits) + row) << (bits + 1)) + col
    down = first.to(tl.int64) << (bits + 1)
    offsets = (base, base + 2 * first, base + down, base + down + 2 * first)
    values = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(4):
        values += (tl.load(data + offsets[i]),)
    for i in tl.static_range(4):
        acc = tl.load(coeff + 4 * i) * values[0]
        for j in tl.static_range(1, 4):
            acc += tl.load(coeff + 4 * i + j) * values[j]
        tl.store(data + offsets[i], acc)


def _prepared_update(
    rho: torch.Tensor, targets: tuple[int, ...], kind: str, coeff: torch.Tensor
) -> torch.Tensor:
    """Apply a prevalidated map to private CUDA graph storage."""
    batch, dim, _ = rho.shape
    bits = dim.bit_length() - 1
    first = dim >> (targets[0] + 1)
    second = dim >> (targets[-1] + 1)
    data = torch.view_as_real(rho)
    block = min(512, dim * dim)
    groups = dim * dim // block
    if kind == "cx":
        pairs = dim * dim // 8
        block = min(pairs, 256)
        _cx_update[(pairs // block, batch, 3)](
            rho.view(torch.int64), first, second, bits, block
        )
    elif kind == "cz":
        _cz_update[(2 * groups, batch)](data, first, second, bits, block)
    elif kind == "phase":
        pairs = dim * dim // 2
        block = min(pairs, 256)
        _phase_update[(pairs // block, batch)](
            data, torch.view_as_real(coeff), first, bits, block
        )
    elif kind == "diag":
        _diagonal_update[(groups, batch)](
            data,
            torch.view_as_real(coeff),
            first,
            second,
            bits,
            len(targets) == 2,
            block,
        )
    elif kind == "real_map":
        block = min(256, dim * dim // 2)
        _real_map_update[(dim * dim // (2 * block), batch)](
            data, coeff, first, bits, block
        )
    elif kind == "noise":
        _noise_update[(groups, batch)](data, coeff, first, bits, block)
    else:
        raise ValueError("unsupported prepared density map")
    torch.autograd.graph.increment_version(rho)
    return rho


# Cache only launchers, never input tensors or streams. The pointer alignment
# class and both batch strides are part of the Triton specialization.
_RUNNERS: dict[tuple[object, ...], Any] = {}


def fused_density_local_fp64(
    rho: torch.Tensor,
    ops: tuple[torch.Tensor, ...],
    targets: tuple[int, ...],
    *,
    reuse: bool = False,
    prepared: str | None = None,
) -> torch.Tensor | None:
    """Dispatch double-precision local maps and private prepared plans."""
    if rho.dtype != torch.complex128:
        return None
    return _fused_density_local(rho, ops, targets, reuse=reuse, prepared=prepared)


def fused_density_local(
    rho: torch.Tensor,
    ops: tuple[torch.Tensor, ...],
    targets: tuple[int, ...],
    *,
    reuse: bool = False,
    prepared: str | None = None,
) -> torch.Tensor | None:
    """Dispatch single-precision local maps and prepared plans."""
    if rho.dtype != torch.complex64:
        return None
    return _fused_density_local(rho, ops, targets, reuse=reuse, prepared=prepared)


def _fused_density_local(
    rho: torch.Tensor,
    ops: tuple[torch.Tensor, ...],
    targets: tuple[int, ...],
    *,
    reuse: bool = False,
    prepared: str | None = None,
) -> torch.Tensor | None:
    """Launch one thread per spectator pair, declining unsupported operands."""
    if (
        type(rho) is not torch.Tensor
        or not rho.is_cuda
        or not rho.is_contiguous()
        or rho.is_conj()
        or rho.is_neg()
    ):
        return None
    batch, rows, dimension = rho.shape
    wide = prepared in ("gather", "swap", "weighted_swap", "diagonal")
    if (
        rows != dimension
        or dimension < 2
        or dimension & (dimension - 1)
        or (not wide and len(targets) not in (1, 2))
        or not targets
        or len(set(targets)) != len(targets)
        or min(targets) < 0
        or max(targets) >= dimension.bit_length() - 1
    ):
        raise ValueError("unsupported local density dimensions or target indices")
    if prepared is not None:
        if not reuse or rho.requires_grad or len(ops) != 1 or ops[0].requires_grad:
            raise ValueError("prepared density maps require private inference storage")
        coeff = ops[0]
        if rho.dtype == torch.complex128 and prepared == "cx":
            raise ValueError("this prepared map requires complex64 storage")
        if wide:
            with torch.get_device_module(rho.device).device(rho.device):
                return _monomial_launch(rho, coeff, prepared)
        expected = {
            "real_map": (rho.real.dtype, 16),
            "noise": (rho.real.dtype, 8),
            "phase": (rho.dtype, 2),
            "diag": (rho.dtype, 1 << len(targets)),
            "cx": (rho.dtype, 16),
            "cz": (rho.dtype, 16),
        }
        if (
            prepared not in expected
            or expected[prepared] != (coeff.dtype, coeff.numel())
            or coeff.device != rho.device
            or not coeff.is_contiguous()
            or (prepared in ("noise", "phase", "real_map") and len(targets) != 1)
            or (prepared in ("cx", "cz") and len(targets) != 2)
        ):
            raise ValueError("invalid prepared density coefficients")
        with torch.get_device_module(rho.device).device(rho.device):
            return _prepared_update(rho, targets, prepared, coeff)
    width = 1 << len(targets)
    count = len(ops)
    if not 1 <= count <= (4 if width == 2 else 2):
        raise ValueError("unsupported number of local density operators")
    device = rho.device
    if not 1 <= batch <= 65535 or dimension > 1 << 16:
        return None
    valid_shapes = ((width, width), (1, width, width), (batch, width, width))

    for m in ops:
        if (
            type(m) is not torch.Tensor
            or m.device != device
            or m.dtype != rho.dtype
            or m.is_conj()
            or m.is_neg()
            or m.shape not in valid_shapes
            or not m.is_contiguous()
        ):
            return None
    if torch.is_grad_enabled() and (
        rho.requires_grad or any(m.requires_grad for m in ops)
    ):
        return cast(
            torch.Tensor,
            _DensityProduct.apply(targets, rho, *ops),  # type: ignore[no-untyped-call]
        )
    if torch.get_device_module(device).current_device() != device.index:
        with torch.get_device_module(device).device(device):
            return _launch(rho, ops, targets, dimension, width, batch, reuse=reuse)
    return _launch(rho, ops, targets, dimension, width, batch, reuse=reuse)


def _launch(
    rho: torch.Tensor,
    ops: tuple[torch.Tensor, ...],
    targets: tuple[int, ...],
    dimension: int,
    width: int,
    batch: int,
    *,
    reuse: bool = False,
) -> torch.Tensor:
    groups = (dimension // width) ** 2
    block = min(groups, 128)
    first = dimension >> (targets[0] + 1)
    second = dimension >> (targets[-1] + 1)
    count = len(ops)
    a = ops[0]
    b = ops[-1]
    if count > 2:
        # Only the one-qubit kernel accepts three or four Kraus terms.
        b = torch.stack([m.expand(batch, 2, 2) for m in ops[1:]], dim=1)
    # Each lane fetches the whole disjoint block before writing any component.
    # Only the simulator can opt in for a private, non-differentiated buffer.
    out = rho if reuse else torch.empty_like(rho)
    grid = (groups // block, batch, 1)
    stride = 0 if a.ndim == 2 or a.shape[0] == 1 else 2 * a.stride(0)
    other_stride = 0 if b.ndim == 2 or b.shape[0] == 1 else 2 * b.stride(0)
    source = rho.data_ptr()
    first_op = a.data_ptr()
    last_op = b.data_ptr() if count > 1 else first_op
    key = (
        rho.dtype,
        rho.device.index,
        grid,
        block,
        width,
        count,
        stride,
        other_stride,
        reuse,
        source % 16,
        first_op % 16,
        last_op % 16,
    )
    args = (
        first,
        second,
        stride,
        other_stride,
        dimension.bit_length() - width.bit_length(),
        width,
        count,
        block,
    )
    runner = _RUNNERS.get(key)
    if runner is None:
        compiled = _density_blocks[grid](
            torch.view_as_real(rho),
            torch.view_as_real(out),
            torch.view_as_real(a),
            torch.view_as_real(b),
            *args,
            num_warps=4,
        )
        if compiled is not None:
            if len(_RUNNERS) >= 256:
                _RUNNERS.clear()
            _RUNNERS[key] = compiled[grid]
    else:
        # The compiled ABI takes pointers. Complex storage and its real view
        # have identical addresses, including for nonzero storage offsets.
        runner(source, out.data_ptr(), first_op, last_op, *args)
    if reuse:
        torch.autograd.graph.increment_version(rho)
    return out


@jit(do_not_specialize=["first", "second", "spectator_bits"])
def _operator_partials(
    rho: tl.tensor,
    grad: tl.tensor,
    op: tl.tensor,
    partial: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    spectator_bits: tl.tensor,
    stride: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    # For each spectator block X with cotangent G, dA = G A X^H + G^H A X.
    batch = tl.program_id(1)
    addresses = _block_addresses(first, second, spectator_bits, width, block)
    xr = ()  # type: tuple[tl.tensor, ...]
    xi = ()  # type: tuple[tl.tensor, ...]
    gr = ()  # type: tuple[tl.tensor, ...]
    gi = ()  # type: tuple[tl.tensor, ...]
    ar = ()  # type: tuple[tl.tensor, ...]
    ai = ()  # type: tuple[tl.tensor, ...]
    for t in tl.static_range(width * width):
        xr += (tl.load(rho + addresses[t]),)
        xi += (tl.load(rho + addresses[t] + 1),)
        gr += (tl.load(grad + addresses[t]),)
        gi += (tl.load(grad + addresses[t] + 1),)
        ar += (tl.load(op + batch * stride + 2 * t),)
        ai += (tl.load(op + batch * stride + 2 * t + 1),)
    base = (
        (batch.to(tl.int64) * tl.num_programs(0) + tl.program_id(0)) * width * width * 2
    )
    for i in tl.static_range(width):
        left_r = ()  # type: tuple[tl.tensor, ...]
        left_i = ()  # type: tuple[tl.tensor, ...]
        right_r = ()  # type: tuple[tl.tensor, ...]
        right_i = ()  # type: tuple[tl.tensor, ...]
        for k in tl.static_range(width):
            a = 0.0
            b = 0.0
            c = 0.0
            d = 0.0
            for j in tl.static_range(width):
                u = ar[j * width + k]
                v = ai[j * width + k]
                a += gr[i * width + j] * u - gi[i * width + j] * v
                b += gr[i * width + j] * v + gi[i * width + j] * u
                c += gr[j * width + i] * u + gi[j * width + i] * v
                d += gr[j * width + i] * v - gi[j * width + i] * u
            left_r += (a,)
            left_i += (b,)
            right_r += (c,)
            right_i += (d,)
        for j in tl.static_range(width):
            x = 0.0
            y = 0.0
            for k in tl.static_range(width):
                x += left_r[k] * xr[j * width + k] + left_i[k] * xi[j * width + k]
                y += left_i[k] * xr[j * width + k] - left_r[k] * xi[j * width + k]
                x += right_r[k] * xr[k * width + j] - right_i[k] * xi[k * width + j]
                y += right_i[k] * xr[k * width + j] + right_r[k] * xi[k * width + j]
            target = base + 2 * (i * width + j)
            tl.store(partial + target, tl.sum(x, axis=0))
            tl.store(partial + target + 1, tl.sum(y, axis=0))


def _operator_vjp(
    rho: torch.Tensor, grad: torch.Tensor, op: torch.Tensor, targets: tuple[int, ...]
) -> torch.Tensor:
    batch, dimension, _ = rho.shape
    width = 1 << len(targets)
    groups = (dimension // width) ** 2
    block = min(groups, 128)
    partial = torch.empty(
        (batch, groups // block, width, width), device=rho.device, dtype=rho.dtype
    )
    stride = 0 if op.ndim == 2 or op.shape[0] == 1 else 2 * op.stride(0)
    _operator_partials[(groups // block, batch)](
        torch.view_as_real(rho),
        torch.view_as_real(grad),
        torch.view_as_real(op),
        torch.view_as_real(partial),
        dimension >> (targets[0] + 1),
        dimension >> (targets[-1] + 1),
        dimension.bit_length() - width.bit_length(),
        stride,
        width,
        block,
        num_warps=4,
    )
    return partial.sum(dim=1).sum_to_size(op.shape)


def _higher_order(
    rho: torch.Tensor | None,
    grad: torch.Tensor,
    ops: tuple[torch.Tensor, ...],
    targets: tuple[int, ...],
    needs: tuple[bool, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Build a differentiable VJP only when the caller requests a gradient graph."""
    n = grad.shape[-1].bit_length() - 1
    rest = tuple(i for i in range(n) if i not in targets)
    order = (0,) + tuple(
        start + i for group in (rest, targets) for start in (1, n + 1) for i in group
    )
    axes = (grad.shape[0],) + (2,) * (2 * n)
    width = 1 << len(targets)

    def pack(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(axes).permute(order).reshape(grad.shape[0], -1, width, width)

    g = pack(grad)
    x = pack(rho) if rho is not None else None
    state = None
    matrices: list[torch.Tensor | None] = []
    for needed, op in zip(needs[1:], ops, strict=True):
        a = op.reshape(-1, 1, width, width)
        if needs[0]:
            term = a.mH @ g @ a
            state = term if state is None else state + term
        if needed:
            assert x is not None
            da = (g @ a @ x.mH + g.mH @ a @ x).sum(1)
            matrices.append(da.sum_to_size(op.shape))
        else:
            matrices.append(None)
    if state is not None:
        inverse = tuple(order.index(i) for i in range(len(order)))
        state = state.reshape(axes).permute(inverse).reshape_as(grad)
    return (state, *matrices)


class _DensityProduct(torch.autograd.Function):
    """Save the density only when a local operator requires a gradient."""

    @staticmethod
    def forward(
        ctx: Any, targets: tuple[int, ...], rho: torch.Tensor, *ops: torch.Tensor
    ) -> torch.Tensor:
        ctx.targets = targets
        ctx.save_for_backward(rho if any(ctx.needs_input_grad[2:]) else None, *ops)
        with torch.get_device_module(rho.device).device(rho.device):
            return _launch(
                rho, ops, targets, rho.shape[-1], 1 << len(targets), rho.shape[0]
            )

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        rho, *stored = ctx.saved_tensors
        ops = tuple(stored)
        targets = ctx.targets
        needs = ctx.needs_input_grad[1:]
        if torch.is_grad_enabled():
            return (None, *_higher_order(rho, grad, ops, targets, needs))
        with torch.get_device_module(grad.device).device(grad.device):
            grad = grad.resolve_conj().resolve_neg().contiguous()
            state = None
            if needs[0]:
                adjoints = tuple(m.mH.resolve_conj().contiguous() for m in ops)
                state = _launch(
                    grad,
                    adjoints,
                    targets,
                    grad.shape[-1],
                    1 << len(targets),
                    grad.shape[0],
                )
            matrices = tuple(
                _operator_vjp(rho, grad, m, targets) if needed else None
                for needed, m in zip(needs[1:], ops, strict=True)
            )
        return (None, state, *matrices)


__all__ = ["fused_density_local", "fused_density_local_fp64"]
