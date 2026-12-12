"""Instruction construction shared by the public native circuit frontend."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.operators.schema import canonical_opcode, get_operator_schema
from flagquantum.core.parameters import bind_parameter_value, parameter_names_in_value
from flagquantum.core.qubit_mapping import normalize_qubits
from flagquantum.errors import ValidationError


def require_width_covers_recorded_qubits(
    instructions: Sequence[Instruction], n_qubits: int
) -> None:
    """Refuse widths that would strand recorded qubits."""
    for index, instruction in enumerate(instructions):
        stranded = tuple(qubit for qubit in instruction.wires if qubit >= n_qubits)
        if stranded:
            raise ValidationError(
                f"Circuit n_qubits must cover every recorded qubit: instruction "
                f"{index} references qubit {stranded[0]}, which needs n_qubits >= "
                f"{stranded[0] + 1}."
            )


def gate_instruction(
    name: str,
    qubits: Iterable[int] | int,
    *,
    n_qubits: int,
    params: Mapping[str, Any] | None,
    matrix: Any | None,
    **kwargs: Any,
) -> Instruction:
    """Construct one checked instruction without mutating a builder or executing it."""
    merged_params = dict(params or {})
    merged_params.update(kwargs)
    normalized_qubits = normalize_qubits(qubits, owner=f"Gate {name!r}")
    outside = tuple(qubit for qubit in normalized_qubits if qubit >= n_qubits)
    if outside:
        raise ValidationError(
            f"Gate {name!r} references qubit(s) {outside} outside circuit "
            f"range [0, {n_qubits - 1}]."
        )
    opcode = canonical_opcode(name)
    schema = get_operator_schema(opcode)
    metadata: dict[str, Any] = {}
    if schema is not None and schema.channel:
        if matrix is not None:
            raise ValidationError(
                f"Channel {opcode!r} derives its Kraus operators from its "
                "declared parameters; pass parameters instead of a matrix."
            )
        from flagquantum.core.operators.channels import channel_from_parameters

        channel = channel_from_parameters(opcode, merged_params)
        matrix = channel.kraus
        # Preserve stored channel parameters in both inline/noise-model IR identities.
        merged_params = dict(channel.parameters)
        metadata["is_channel"] = True
    instruction = Instruction(
        name=opcode,
        wires=normalized_qubits,
        params=merged_params,
        matrix=matrix,
        metadata=metadata,
    )
    return instruction


def instruction_parameter_names(instructions: Sequence[Instruction]) -> tuple[str, ...]:
    """Read the sorted symbolic parameter names in recorded instructions."""
    names: set[str] = set()
    for instruction in instructions:
        for value in instruction.params.values():
            names.update(parameter_names_in_value(value))
    return tuple(sorted(names))


def bind_instructions(
    instructions: Sequence[Instruction], values: Mapping[str | Any, Any]
) -> tuple[Instruction, ...]:
    """Bind instruction parameters while preserving matrices and metadata."""
    return tuple(
        Instruction(
            name=instruction.name,
            wires=instruction.wires,
            params=bind_parameter_value(instruction.params, values),
            matrix=instruction.matrix,
            metadata=instruction.metadata,
        )
        for instruction in instructions
    )


def _embedded_input_state(
    inputs: torch.Tensor | None,
    n_qubits: int,
    width: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor | None:
    """Embed existing inputs with qubit zero most significant and added low bits zero."""

    if inputs is None:
        return None
    resolved = inputs.to(device=device, dtype=dtype)
    if resolved.ndim == 1:
        resolved = resolved.reshape(1, -1)
    trailing = 2 ** (width - n_qubits)
    embedded = torch.zeros(
        (*resolved.shape[:-1], resolved.shape[-1] * trailing),
        dtype=dtype,
        device=device,
    )
    embedded.view(*resolved.shape[:-1], resolved.shape[-1], trailing)[..., 0] = resolved
    return embedded
