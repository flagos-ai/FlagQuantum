"""Prepare an initial product followed by local CX and RX gates in the X basis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import Instruction


@dataclass(frozen=True)
class XBasisProgram:
    """The inverse permutation rows and the signed half-angle terms."""

    rows: tuple[int, ...]
    terms: tuple[tuple[int, float], ...]


def x_basis_program(gates: tuple[Instruction, ...], width: int) -> XBasisProgram | None:
    """Walk backward from an output X-basis label to the initial product.

    In this basis CX flips its control conditioned on its target. Each row
    describes one input bit as a parity of output bits. RX contributes a
    phase of -theta/2 for even parity and +theta/2 for odd parity.
    """
    if not 3 <= width <= 30 or len(gates) <= width:
        return None
    if {g.wires for g in gates[:width]} != {(i,) for i in range(width)}:
        return None
    rows = [1 << i for i in range(width)]
    terms = []
    for i in reversed(range(len(gates))):
        gate = gates[i]
        if (
            gate.matrix is not None
            or gate.metadata
            or any(not 0 <= wire < width for wire in gate.wires)
        ):
            return None
        if (
            i >= width
            and gate.name == "cx"
            and len(gate.wires) == 2
            and not gate.params
        ):
            control, target = gate.wires
            if control == target:
                return None
            rows[width - 1 - control] ^= rows[width - 1 - target]
            continue
        if (
            gate.name != ("ry" if i < width else "rx")
            or len(gate.wires) != 1
            or set(gate.params) != {"theta"}
        ):
            return None
        theta = gate.params["theta"]
        if type(theta) not in (float, int) or not abs(theta) <= 8:
            return None
        if i >= width:
            terms.append((rows[width - 1 - gate.wires[0]], theta * 0.5))
    # Bound the accumulated FP32 phase and the work per amplitude.
    if not terms or len(terms) > 192 or sum(abs(t) for _, t in terms) > 128:
        return None
    return XBasisProgram(tuple(rows), tuple(terms))


def share_x_basis_phases(program: XBasisProgram, width: int) -> bool:
    """Require reuse in at least half of the padded eight-term groups."""
    if not 24 <= width <= 29 or len(program.terms) < 64:
        return False
    # The writer preserves the top bit and varies the next three.
    varied = 7 << (width - 4)
    groups = range(0, len(program.terms), 8)
    shared = sum(
        all(mask & varied == 0 for mask, _ in program.terms[start : start + 8])
        for start in groups
    )
    return 2 * shared >= len(groups)


def x_basis_factors(
    program: XBasisProgram,
    gates: tuple[Instruction, ...],
    matrices: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack three real product vectors, parity masks and padded half angles."""
    width = len(program.rows)
    device = matrices[0].device
    columns = list(matrices[:width])
    for i, gate in enumerate(gates[:width]):
        a, b = matrices[i].real.unbind()
        columns[gate.wires[0]] = torch.stack((a + b, a - b))

    # Three blocks keep each replay constant under 4096 elements even
    # for 29 local bits. The two least significant blocks have equal width.
    def product(start: int, stop: int) -> torch.Tensor:
        column = columns[start][:, 0]
        for i in range(start + 1, stop):
            column = torch.outer(column, columns[i][:, 0]).flatten()
        return column.contiguous()

    split = width // 3
    left = product(0, width - 2 * split)
    middle = product(width - 2 * split, width - split)
    right = product(width - split, width)
    left.mul_(2.0 ** (-width / 2))
    padding = (-len(program.terms)) % 8
    masks = [
        *program.rows,
        *([0] * (30 - width)),
        *(m for m, _ in program.terms),
        *([0] * padding),
    ]
    angles = [a for _, a in program.terms] + [0.0] * padding
    return (
        left,
        middle,
        right,
        torch.tensor(masks, dtype=torch.int32, device=device),
        torch.tensor(angles, dtype=torch.float32, device=device),
    )


def x_basis_tiles(width: int) -> tuple[tuple[int, ...], ...]:
    """Cover all axes once. Split a final nine into six and three."""
    groups = []
    start = 0
    while start < width:
        stop = start + 6 if width - start == 9 else min(width, start + 8)
        groups.append(tuple(range(start, stop)))
        start = stop
    return tuple(groups)


def hadamard_tiles(
    state: torch.Tensor, groups: tuple[tuple[int, ...], ...]
) -> tuple[tuple[tuple[int, ...], tuple[torch.Tensor, ...]], ...]:
    """Use exact half entries for each pair of normalized Hadamards."""
    h = state.new_tensor([[1, 1], [1, -1]])
    pair = torch.kron(h, h) * 0.5
    single = h * (2**-0.5)
    return tuple(
        (group, (pair,) * (len(group) // 2) + (single,) * (len(group) % 2))
        for group in groups
    )
