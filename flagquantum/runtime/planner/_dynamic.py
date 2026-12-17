"""Validate the supported dynamic planning request before lowering."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...core.classical.control import validate_classical_control
from ...errors import CapabilityError, ValidationError
from ._channels import carries_noise_channels

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR
    from flagquantum.core.noise import NoiseModel

    from ..options_resolver import ResolvedExecutionOptions


def _requires_dynamic_gradients(program: object, source_ir: CircuitIR) -> bool:
    inputs = getattr(program, "inputs", None)
    if getattr(inputs, "requires_grad", False) is True:
        return True
    return any(
        getattr(value, "requires_grad", False) is True
        for instruction in source_ir.instructions
        for value in instruction.params.values()
    )


def _validate_dynamic_plan_request(
    program: object,
    source_ir: CircuitIR,
    *,
    resolved: ResolvedExecutionOptions,
    noise_model: NoiseModel | None,
    world_size: int,
) -> None:
    """Validate the approved local planning slice before compilation."""

    validate_classical_control(source_ir.instructions, n_qubits=source_ir.n_wires)
    if resolved.method != "auto":
        raise CapabilityError("dynamic planning supports mode='auto' only")
    if resolved.backend not in {"auto", "pytorch"}:
        raise CapabilityError(
            "dynamic planning supports backend='auto' or backend='pytorch' only"
        )
    if str(resolved.device).split(":", 1)[0] not in {"auto", "cpu"}:
        raise CapabilityError("dynamic planning supports a local CPU device only")
    if resolved.target not in {"auto", "samples"}:
        raise CapabilityError(
            "dynamic planning supports target='auto' or target='samples' only"
        )
    if resolved.shots is None:
        raise ValidationError(
            "dynamic planning requires a positive shots value in ExecutionOptions"
        )
    if resolved.require_gradients or _requires_dynamic_gradients(program, source_ir):
        raise CapabilityError("dynamic planning does not support gradients")
    if resolved.allow_approximate:
        raise CapabilityError("dynamic planning does not allow approximation")
    if resolved.allow_backend_fallback:
        raise CapabilityError("dynamic planning does not allow backend fallback")
    if world_size > 1:
        raise CapabilityError(
            "dynamic_conditional_execution_unsupported: dynamic planning requires "
            "world_size=1"
        )
    if noise_model is not None or carries_noise_channels(source_ir):
        raise CapabilityError(
            "dynamic planning does not yet support noise through the stable path"
        )
