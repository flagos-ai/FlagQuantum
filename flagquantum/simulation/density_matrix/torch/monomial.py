"""Compile fixed gates into small ordered blocks and shared basis lookups."""

from __future__ import annotations

import torch

_Gate = tuple[tuple[int, ...], torch.Tensor]
_Block = tuple[tuple[int, ...], torch.Tensor, torch.Tensor]


def _blocks(gates: list[_Gate]) -> list[_Block]:
    """Form three- or four-qubit blocks without changing operator order."""
    blocks: list[_Block] = []
    start = 0
    # One transfer per run for exact structural checks, outside graph capture.
    host = torch.stack([m.reshape(4, 4) for _, m in gates]).cpu()
    nz = host != 0
    if not (
        torch.all(nz.sum(1) == 1)
        and torch.all(nz.sum(2) == 1)
        and torch.isfinite(host).all()
    ):
        return []
    while start < len(gates):
        wires: tuple[int, ...] = ()
        end = start
        while end < len(gates):
            union = tuple(dict.fromkeys(wires + gates[end][0]))
            if len(union) > 4:
                break
            wires = union
            end += 1
        width = len(wires)
        index = torch.arange(1 << width, device="cpu")
        weight = torch.ones_like(index, dtype=torch.complex128)
        # A row of B @ A reads the source of B first, then the source of A.
        for pos in reversed(range(start, end)):
            a, b = (1 << (width - 1 - wires.index(q)) for q in gates[pos][0])
            row = 2 * ((index & a) != 0).long() + ((index & b) != 0).long()
            source = nz[pos].long().argmax(1)[row]
            weight *= host[pos, row, source]
            index = (index & ~(a | b)) + (source >> 1) * a + (source & 1) * b
        blocks.append((wires, index, weight))
        start = end
    return blocks


def _reflections(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Factor a permutation into two involutions for bounded-memory replay."""
    perm = source.tolist()
    first = [-1] * len(perm)
    second = [-1] * len(perm)
    for start in range(len(perm)):
        if first[start] >= 0:
            continue
        cycle = [start]
        while perm[cycle[-1]] != start:
            cycle.append(perm[cycle[-1]])
        for i, slot in enumerate(cycle):
            first[slot] = cycle[-i]
            second[slot] = cycle[-i - 1]
    return source.new_tensor(first), source.new_tensor(second)


def compile_tables(gates: list[_Gate], n: int) -> list[tuple[str, torch.Tensor]]:
    """Compose small blocks in O(2**n) storage, never building the global operator."""
    blocks = _blocks(gates)
    if not blocks:
        return []
    device = gates[0][1].device
    dtype = gates[0][1].dtype
    identity = torch.arange(1 << n, device=device)
    index = identity
    weight = torch.ones_like(index, dtype=dtype)
    for wires, source, scale in reversed(blocks):
        mask = 0
        row = torch.zeros_like(identity)
        offsets = torch.zeros_like(source)
        for j, wire in enumerate(wires):
            bit = 1 << (n - wire - 1)
            mask |= bit
            row = 2 * row + ((index & bit) != 0).long()
            offsets += ((source >> (len(wires) - 1 - j)) & 1) * bit
        index = (index & ~mask) + offsets.to(device)[row]
        weight *= scale.to(device=device, dtype=dtype)[row]

    def pack(source: torch.Tensor) -> torch.Tensor:
        # All basis indices through 16 qubits are exactly representable in FP32.
        return torch.stack((source.to(weight.real.dtype), weight.real, weight.imag))

    if torch.equal(identity, index):
        return [("diagonal", pack(index))]
    if n < 14:
        return [("gather", pack(index))]
    first, second = _reflections(index)
    return [("swap", pack(first)), ("weighted_swap", pack(second))]
