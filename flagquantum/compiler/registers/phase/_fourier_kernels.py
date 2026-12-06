"""Fourier transform instructions shared by Circuit algorithms and synthesis."""

import math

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
