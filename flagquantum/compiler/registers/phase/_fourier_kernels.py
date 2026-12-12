"""Fourier transform instructions shared by Circuit algorithms and synthesis."""

import math
from collections.abc import Iterator

from flagquantum.compiler.construction.composition import inverted_instruction
from flagquantum.core.ir.circuit import Instruction


def qft_instructions(
    wires: tuple[int, ...], *, with_reverse: bool = True, adjoint: bool = False
) -> tuple[Instruction, ...]:
    """Build source-ordered QFT blocks on most-significant-first qubits.

    The source adjoint preserves its independent swap moment order. Circuit's
    generic adjoint instead reverses the complete flat instruction stream.
    """
    gates: list[Instruction] = []
    swaps = (
        [
            Instruction("swap", (wires[index], wires[-1 - index]))
            for index in range(len(wires) // 2)
        ]
        if with_reverse
        else []
    )
    if adjoint:
        gates.extend(swaps)
    indices = range(len(wires) - 1, -1, -1) if adjoint else range(len(wires))
    for index in indices:
        target = wires[index]
        if adjoint:
            gates.append(Instruction("h", (target,)))
        previous_indices = range(index) if adjoint else range(index - 1, -1, -1)
        for previous_index in previous_indices:
            gates.append(
                Instruction(
                    "cphase",
                    (target, wires[previous_index]),
                    {
                        "theta": math.ldexp(
                            -math.pi if adjoint else math.pi, previous_index - index
                        )
                    },
                )
            )
        if not adjoint:
            gates.append(Instruction("h", (target,)))
    if not adjoint:
        gates.extend(swaps)
    return tuple(gates)


def _fourier_add(
    source: tuple[int, ...], target: tuple[int, ...], *, subtract: bool = False
) -> Iterator[Instruction]:
    # Emit controlled phases after each Hadamard to retain the borrowed
    # adder's shallower dependency schedule. The controlled phases commute.
    transform: list[Instruction] = []
    for index, wire in enumerate(target):
        transform.append(Instruction("h", (wire,)))
        for distance, control in enumerate(target[index + 1 :], start=1):
            transform.append(
                Instruction(
                    "cphase", (control, wire), {"theta": math.ldexp(math.pi, -distance)}
                )
            )
    transform.extend(
        Instruction("swap", (target[index], target[-1 - index]))
        for index in range(len(target) // 2)
    )
    yield from transform
    for power, control in enumerate(reversed(source)):
        for position, wire in enumerate(target):
            if power <= position:
                angle = math.ldexp(math.pi, power - position)
                yield Instruction(
                    "cphase", (control, wire), {"theta": -angle if subtract else angle}
                )
    yield from (inverted_instruction(gate) for gate in reversed(transform))


def borrowed_sum_xor(
    source: tuple[int, ...],
    borrowed: tuple[int, ...],
    target: tuple[int, ...],
    *,
    shift: int = 0,
    signed: bool = False,
) -> Iterator[Instruction]:
    """XOR (source << shift) + borrowed, restoring both arbitrary operands.

    The target has one overflow bit above borrowed. Temporarily including that
    arbitrary target bit in a Fourier adder captures carry by XOR. Restoring
    borrowed modulo its own width leaves the carry in place. No clean work is
    required; the exact QFT is emitted without angle truncation.
    """
    wires = (*source, *borrowed, *target)
    if not source or not borrowed or len(target) != len(borrowed) + 1:
        raise ValueError("borrowed sum requires operands and one target overflow bit")
    if any(isinstance(wire, bool) or not isinstance(wire, int) for wire in wires):
        raise TypeError("borrowed sum wires must be Python integers")
    if min(wires) < 0 or len(set(wires)) != len(wires):
        raise ValueError("borrowed sum wires must be nonnegative and disjoint")
    if isinstance(shift, bool) or not isinstance(shift, int):
        raise TypeError("borrowed sum shift must be a Python integer")
    if not 0 <= shift < len(borrowed) or len(source) + shift > len(borrowed):
        raise ValueError("borrowed sum shifted source must fit the borrowed word")
    if not isinstance(signed, bool):
        raise TypeError("borrowed sum signed flag must be Boolean")
    high = borrowed[: len(borrowed) - shift]
    if signed:
        yield Instruction("cx", (borrowed[0], target[0]))
    yield from _fourier_add(source, (target[0], *high))
    for control, wire in zip(high, target[1 : len(high) + 1], strict=True):
        yield Instruction("cx", (control, wire))
    yield from _fourier_add(source, high, subtract=True)
    for control, wire in zip(
        borrowed[len(high) :], target[len(high) + 1 :], strict=True
    ):
        yield Instruction("cx", (control, wire))
