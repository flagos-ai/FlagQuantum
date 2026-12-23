"""Lower validated literal rotation layers and reversible CX blocks."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import groupby
from typing import TYPE_CHECKING, cast

import torch

from .literal_jit import _pair_products, _perm, _products, _rot, _seed, _stripe

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR, Instruction
Block = tuple[int, int, int, torch.Tensor]
Layer = tuple[bool, list[Block] | list[torch.Tensor]]


def prepare_layers(ir: CircuitIR, dt: torch.dtype) -> Callable[[], torch.Tensor]:
    n = ir.n_wires
    assert 24 <= n <= 29
    # Keep pairs together across the product split. High padding is never
    # addressed by a physical basis index.
    half = 2 * ((n + 3) // 4)
    entries = 1 << half
    stripes = (n - 6 + 4) // 5
    cuts = [6 + ((n - 6) * i + stripes - 1) // stripes for i in range(stripes + 1)]
    widths = [(0, 6)] + [(a, b - a) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    layers: list[Layer] = []
    for cx, group in groupby(ir.instructions, lambda g: g.name == "cx"):
        gates = list(group)
        if cx:
            tables = []
            # Invert the linear CX block on two disjoint inputs.
            # XOR combines their mapped addresses at execution time.
            for shift, bits in ((half, n - half), (0, half)):
                a = torch.arange(1 << bits, device="cuda", dtype=torch.int32) << shift
                for g in reversed(gates):
                    c, t = g.wires
                    a ^= ((a >> (n - 1 - c)) & 1) << (n - 1 - t)
                tables.append(a)
            layers.append((True, tables))
        else:
            angles = {}
            for g in gates:
                bit = n - 1 - g.wires[0]
                assert g.name in ("rx", "ry") and bit not in angles
                angles[bit] = (g.name, g.params["theta"] / 2)
            if not layers:
                coeff: list[float] = []
                for bit in range(2 * half):
                    name, a = angles.get(bit, ("ry", 0.0))
                    coeff.extend(
                        (
                            math.cos(a),
                            math.sin(a) if name == "ry" else 0.0,
                            -math.sin(a) if name == "rx" else 0.0,
                        )
                    )
                seed = torch.tensor(
                    coeff,
                    device="cuda",
                    dtype=torch.float64 if dt == torch.complex128 else torch.float32,
                )
            blocks = []
            for start, k in widths:
                mask = 0
                cs = []
                for j in range(k):
                    name, a = angles.get(start + j, ("ry", 0.0))
                    mask |= int(name == "rx") << j
                    cs.extend([math.cos(a), math.sin(a)])
                if any(start + j in angles for j in range(k)):
                    blocks.append(
                        (
                            k,
                            mask,
                            1 << start,
                            torch.tensor(
                                cs,
                                device="cuda",
                                dtype=(
                                    torch.float64
                                    if dt == torch.complex128
                                    else torch.float32
                                ),
                            ),
                        )
                    )
            layers.append((False, blocks))
    prefix = paired_prefix(ir, dt, layers, half)
    size = 1 << n
    remaining = layers[4 if prefix else 2 :]
    # Materialize the permutation only when there is no low rotation to
    # consume it. A layer without low rotations starts with a smaller stripe.
    gather: dict[int, list[torch.Tensor]] = {}
    for pos, (cx, layer) in enumerate(remaining[:-1]):
        if cx:
            following = cast(list[Block], remaining[pos + 1][1])
            if following and following[0][0] == 6:
                gather[pos + 1] = cast(list[torch.Tensor], layer)

    # Only the first low tile can consume the product directly. If it is
    # absent, later stripes need the materialized, permuted input.
    first = (
        cast(list[Block], remaining[0][1]) if remaining and not remaining[0][0] else []
    )
    fuse_seed = bool(first and first[0][0] == 6)

    def run() -> torch.Tensor:
        assert not layers[0][0] and layers[1][0]
        x = torch.empty(size, device="cuda", dtype=dt)
        f = torch.empty(4 * entries, device="cuda", dtype=seed.dtype)
        if prefix:
            first, second, tables, zero = prefix
            vals = torch.bmm(second, torch.bmm(first, zero))
            _pair_products[(entries // 128, 2)](torch.view_as_real(vals), f, half)
        else:
            _products[(entries // 128, 2)](seed, f, half)
            tables = cast(list[torch.Tensor], layers[1][1])
        if not fuse_seed:
            _seed[(size // 256,)](f, torch.view_as_real(x), *tables, half)
        y = torch.empty_like(x)
        for pos, (cx, data) in enumerate(remaining):
            if cx:
                if pos + 1 in gather:
                    continue
                _perm[(size // 256,)](
                    x.view(torch.int64),
                    y.view(torch.int64),
                    *data,
                    dt == torch.complex128,
                    half,
                )
                x, y = y, x
            else:
                for k, mask, stride, a in cast(list[Block], data):
                    if k < 6:
                        _stripe[(size // (128 << k),)](
                            torch.view_as_real(x),
                            torch.view_as_real(y),
                            a,
                            mask,
                            stride,
                            k,
                            128,
                            num_warps=4,
                        )
                    else:
                        from_product = fuse_seed and pos == 0
                        inverse = tables if from_product else gather.get(pos)
                        _rot[(size // 2048,)](
                            f if from_product else torch.view_as_real(x),
                            torch.view_as_real(y),
                            a,
                            mask,
                            stride,
                            32,
                            inverse[0] if inverse else None,
                            inverse[1] if inverse else None,
                            half,
                            from_product,
                            num_warps=4,
                        )
                    x, y = y, x
        return x

    return run


def paired_prefix(
    ir: CircuitIR, dt: torch.dtype, layers: list[Layer], half: int
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor] | None:
    groups = [list(g) for _, g in groupby(ir.instructions, lambda g: g.name == "cx")]
    if len(groups) < 4:
        return None
    n = ir.n_wires
    pairs = [(g.wires[0], g.wires[1]) for g in groups[1]]
    used = {w for pair in pairs for w in pair}
    if len(pairs) != n // 2 or len(used) != 2 * len(pairs):
        return None
    # A missing partner is an identity qubit fixed at zero. Its CX has no
    # effect and the physical qubit occupies the low bit of that pair.
    if n % 2:
        pairs.append((n, (set(range(n)) - used).pop()))
    pairs.extend([(n, n)] * (half - len(pairs)))

    def matrix(g: Instruction | None) -> torch.Tensor:
        if g is None:
            return torch.eye(2, dtype=dt)
        a = g.params["theta"] / 2
        c, s = math.cos(a), math.sin(a)
        return torch.tensor(
            [[c, -s], [s, c]] if g.name == "ry" else [[c, -1j * s], [-1j * s, c]],
            dtype=dt,
        )

    def mats(block: list[Instruction]) -> torch.Tensor:
        by_wire = {g.wires[0]: g for g in block}
        return torch.stack(
            [
                torch.kron(matrix(by_wire.get(c)), matrix(by_wire.get(t)))
                for c, t in pairs
            ]
        )

    # In control-target order CX swaps the last two matrix rows.
    first = mats(groups[0])[:, [0, 1, 3, 2], :].contiguous().cuda()
    second = mats(groups[2]).cuda()
    tables = []
    for a in cast(list[torch.Tensor], layers[3][1]):
        z = torch.zeros_like(a)
        for j, (c, t) in enumerate(pairs):
            if c < n:
                z |= ((a >> (n - 1 - c)) & 1) << (2 * j + 1)
            if t < n:
                z |= ((a >> (n - 1 - t)) & 1) << (2 * j)
        tables.append(z)
    zero = torch.zeros((half, 4, 1), dtype=dt, device="cuda")
    zero[:, 0, 0] = 1.0
    return first, second, tables, zero


def real_outer(
    left: torch.Tensor, right: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Write a small real sum of products directly to complex storage."""
    from .literal_jit import _real_outer

    paths, rows = left.shape
    columns = right.shape[1]
    assert rows % 16 == 0 and columns % 128 == 0 and paths == right.shape[0]
    output = torch.empty(rows * columns, device=left.device, dtype=dtype)
    _real_outer[(rows // 16, columns // 128)](
        left, right, torch.view_as_real(output), rows, columns, paths
    )
    return output
