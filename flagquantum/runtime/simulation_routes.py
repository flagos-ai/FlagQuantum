"""Admission of built-in simulation backend/device combinations."""

from __future__ import annotations

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import CapabilityError, ValidationError

from .options_resolver import ResolvedExecutionOptions


def validate_simulation_route(
    backend: str,
    device: str,
    *,
    program: CircuitIR,
    options: ResolvedExecutionOptions,
    world_size: int,
    has_noise: bool = False,
) -> None:
    """Validate explicit routes without changing legacy or extension defaults."""
    family = device.split(":", 1)[0]
    if backend not in {"torch", "pytorch", "jax", "triton"}:
        return
    if backend in {"torch", "pytorch"}:
        return
    allowed = {"jax": {"cpu", "cuda", "auto"}, "triton": {"flagos"}}
    if family not in allowed[backend]:
        raise ValidationError(f"backend={backend!r} does not support device={device!r}")
    if backend == "triton":
        _validate_triton_flagos(program, options, world_size, has_noise, device)
        return
    if world_size != 1 or options.batch_size != 1:
        raise CapabilityError(
            "unified JAX execution currently requires one device and batch_size=1"
        )
    if (
        options.method not in {"auto", "statevector"}
        or has_noise
        or options.shots is not None
    ):
        raise CapabilityError(
            "unified JAX execution supports noiseless statevector without shots"
        )
    if any(item.metadata.get("is_channel") for item in program.instructions):
        raise CapabilityError("unified JAX execution does not support noise channels")
    from flagquantum.core.classical.control import is_classical_control_instruction

    if any(is_classical_control_instruction(item) for item in program.instructions):
        raise CapabilityError(
            "unified JAX execution does not support classical control"
        )
    from flagquantum.core.operators.schema import get_operator_schema

    from .executors.jax.statevector.local import require_jax_device

    for item in program.instructions:
        schema = get_operator_schema(item.name)
        if schema is None or not schema.unitary:
            raise CapabilityError(
                f"unified JAX execution requires a unitary gate: {item.name!r}"
            )

    require_jax_device(device)


def _validate_triton_flagos(
    program: CircuitIR,
    options: ResolvedExecutionOptions,
    world_size: int,
    has_noise: bool,
    device: str,
) -> None:
    """Admit only operation/dtype combinations implemented for FlagOS."""
    if world_size != 1 or options.batch_size != 1:
        raise CapabilityError(
            "unified Triton-TLE execution currently requires one device and batch_size=1"
        )
    if options.precision != "complex64":
        raise CapabilityError(
            "unified Triton-TLE execution currently supports complex64 only"
        )
    if (
        options.method not in {"auto", "statevector"}
        or has_noise
        or options.shots is not None
    ):
        raise CapabilityError(
            "unified Triton-TLE execution supports noiseless statevector without shots"
        )
    if any(item.metadata.get("is_channel") for item in program.instructions):
        raise CapabilityError("Triton-TLE statevector does not support noise channels")
    from flagquantum.core.operators.schema import get_operator_schema

    for item in program.instructions:
        schema = get_operator_schema(item.name)
        if schema is None or not schema.unitary:
            raise CapabilityError(
                f"Triton-TLE has no unified FlagOS kernel for gate {item.name!r}"
            )

    from flagquantum.core.classical.control import is_classical_control_instruction

    if any(is_classical_control_instruction(item) for item in program.instructions):
        raise CapabilityError("Triton-TLE does not support classical control")
    from flagquantum.compute.local import resolve_platform_device
    from flagquantum.simulation.kernels.flagtree import require_flagos_tle

    try:
        resolve_platform_device(device)
    except RuntimeError as error:
        raise CapabilityError(f"FlagOS TLE kernels are unavailable: {error}") from error
    require_flagos_tle(device)
