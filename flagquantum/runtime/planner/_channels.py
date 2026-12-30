"""Identify channel instructions without loading the noisy planner."""

from typing import Any

from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir


def carries_noise_channels(circuit_or_ir: Any) -> bool:
    """Whether a program already contains channel instructions.

    A program is noisy because it carries channels, not because a caller passed a
    model: `lower_noise_model` writes the same instructions either way, and a
    channel built directly by `Circuit` is on the qubit already. Reading the
    program keeps one answer for both routes.
    """

    return _has_channel_instructions(ensure_circuit_ir(circuit_or_ir))


def _has_channel_instructions(ir: CircuitIR) -> bool:
    """Scan an IR that has already passed execution validation."""
    return any(
        instruction.metadata.get("is_channel") for instruction in ir.instructions
    )
