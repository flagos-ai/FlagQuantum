"""Single-ancilla dilation of exp(z P) for a complex scalar and Pauli word."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction


@dataclass(frozen=True)
class ProjectedBlock:
    """The zero-to-zero block times exp(log_scale) is the requested operator."""

    circuit: CircuitIR
    log_scale: torch.Tensor


def pauli_exponential(word: str, z: torch.Tensor) -> ProjectedBlock:
    """Encode cosh(z) I + sinh(z) P with one select operation per active qubit.

    Balance the preparation weights using detached magnitudes. The final
    unitary carries all coefficient derivatives, including at a zero weight.
    Removing exp(abs(real(z))) first prevents overflow at large decay rates.
    """
    if not word or set(word) - set("IXYZ") or z.ndim or not z.is_complex():
        raise ValueError("expected a Pauli word and a complex scalar")
    offset = z.real.abs()
    positive, negative = (z - offset).exp(), (-z - offset).exp()
    a, b = (positive + negative) / 2, (positive - negative) / 2
    weights = (
        torch.stack((a, b)).detach().abs().clamp_min(torch.finfo(z.real.dtype).eps)
    )
    u, v = (weights / weights.sum()).sqrt().to(z.dtype)
    prepare = torch.stack((u, -v, v, u)).reshape(2, 2)
    row = torch.stack((a / u, b / v))
    scale = torch.linalg.vector_norm(row)
    x, y = row / scale
    finish = torch.stack((x, y, -y.conj(), x.conj())).reshape(2, 2)
    instructions = [Instruction("unitary", (0,), matrix=prepare)]
    instructions.extend(
        Instruction("c" + letter.lower(), (0, wire))
        for wire, letter in enumerate(word, 1)
        if letter != "I"
    )
    instructions.append(Instruction("unitary", (0,), matrix=finish))
    ir = CircuitIR(
        len(word) + 1, tuple(instructions), dtype=str(z.dtype).split(".")[-1]
    )
    return ProjectedBlock(ir, offset + scale.log())
