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
    assert ir.n_wires == 24
    layers: list[Layer] = []
    for cx, group in groupby(ir.instructions, lambda g: g.name == "cx"):
        gates = list(group)
        if cx:
            tables = []
            # Invert the linear CX block on two disjoint 12-bit inputs.
            # XOR combines their mapped addresses at execution time.
            for shift in (12, 0):
                a = torch.arange(4096, device="cuda", dtype=torch.int32) << shift
                for g in reversed(gates):
                    c, t = g.wires
                    a ^= ((a >> (23 - c)) & 1) << (23 - t)
                tables.append(a)
            layers.append((True, tables))
        else:
            angles = {}
            for g in gates:
                bit = 23 - g.wires[0]
                assert g.name in ("rx", "ry") and bit not in angles
                angles[bit] = (g.name, g.params["theta"] / 2)
            if not layers:
                coeff: list[float] = []
                for bit in range(24):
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
            for start, k in ((0, 6), (6, 5), (11, 5), (16, 4), (20, 4)):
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
    prefix = paired_prefix(ir, dt, layers)
    size = 1 << 24

    def run() -> torch.Tensor:
        assert not layers[0][0] and layers[1][0]
        x = torch.empty(size, device="cuda", dtype=dt)
        f = torch.empty(16384, device="cuda", dtype=seed.dtype)
        if prefix:
            first, second, tables, zero = prefix
            vals = torch.bmm(second, torch.bmm(first, zero))
            _pair_products[(32, 2)](torch.view_as_real(vals), f)
        else:
            _products[(32, 2)](seed, f)
            tables = cast(list[torch.Tensor], layers[1][1])
        _seed[(size // 256,)](f, torch.view_as_real(x), *tables)
        y = torch.empty_like(x)
        for cx, data in layers[4 if prefix else 2 :]:
            if cx:
                _perm[(size // 256,)](
                    x.view(torch.int64),
                    y.view(torch.int64),
                    *data,
                    dt == torch.complex128,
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
                        _rot[(size // 2048,)](
                            torch.view_as_real(x),
                            torch.view_as_real(y),
                            a,
                            mask,
                            stride,
                            32,
                            num_warps=4,
                        )
                    x, y = y, x
        return x

    return run


def paired_prefix(
    ir: CircuitIR, dt: torch.dtype, layers: list[Layer]
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor] | None:
    groups = [list(g) for _, g in groupby(ir.instructions, lambda g: g.name == "cx")]
    if len(groups) < 4:
        return None
    pairs = [g.wires for g in groups[1]]
    if len(pairs) != 12 or sorted(w for p in pairs for w in p) != list(range(24)):
        return None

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
            z |= ((a >> (23 - c)) & 1) << (2 * j + 1)
            z |= ((a >> (23 - t)) & 1) << (2 * j)
        tables.append(z)
    zero = torch.zeros((12, 4, 1), dtype=dt, device="cuda")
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
