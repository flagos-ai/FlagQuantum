"""Admission of built-in simulation backend/device combinations."""

from __future__ import annotations

from flagquantum.core.ir.circuit import CircuitIR, Instruction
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
    allowed = {"jax": {"cpu", "cuda", "auto"}, "triton": {"cuda", "flagos"}}
    if family not in allowed[backend]:
        raise ValidationError(f"backend={backend!r} does not support device={device!r}")
    if backend == "triton":
        _validate_triton(program, options, world_size, has_noise, device)
        return
    if world_size != 1 or options.batch_size != 1:
        raise CapabilityError(
            "unified JAX execution currently requires one device and batch_size=1"
        )
    if (
        options.method not in {"auto", "statevector", "density_matrix"}
        or has_noise
        or options.shots is not None
    ):
        raise CapabilityError(
            "unified JAX execution supports noiseless statevector or "
            "density_matrix without shots"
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


def _validate_triton(
    program: CircuitIR,
    options: ResolvedExecutionOptions,
    world_size: int,
    has_noise: bool,
    device: str,
) -> None:
    """Admit static statevector and explicit CUDA tensor-network workloads."""
    cuda = device.split(":", 1)[0] == "cuda"
    route = "Triton CUDA" if cuda else "Triton-TLE"
    if world_size != 1 or options.batch_size != 1:
        raise CapabilityError(
            f"unified {route} execution currently requires one device and batch_size=1"
        )
    if options.precision != "complex64" and not (
        cuda
        and options.precision == "complex128"
        and options.method
        in {"statevector", "auto", "tensor_network", "mps", "density_matrix"}
    ):
        raise CapabilityError(
            f"unified {route} execution currently supports complex64 only"
        )
    methods = {"auto", "statevector"}
    if cuda:
        methods.add("tensor_network")
        methods.add("mps")
        methods.add("density_matrix")
    if options.method not in methods or has_noise or options.shots is not None:
        if cuda and options.method == "tensor_network":
            raise CapabilityError(
                "Triton CUDA tensor network requires noiseless execution without shots"
            )
        raise CapabilityError(
            f"unified {route} execution supports noiseless statevector without shots"
        )
    if any(item.metadata.get("is_channel") for item in program.instructions):
        raise CapabilityError(f"{route} does not support noise channels")
    _validate_triton_instructions(program, cuda=cuda)

    from flagquantum.core.classical.control import is_classical_control_instruction

    if any(is_classical_control_instruction(item) for item in program.instructions):
        raise CapabilityError(f"{route} does not support classical control")
    if cuda:
        _require_triton_cuda(device)
        return

    from flagquantum.compute.local import resolve_platform_device
    from flagquantum.simulation.kernels.flagtree import require_flagos_tle

    try:
        resolve_platform_device(device)
    except RuntimeError as error:
        raise CapabilityError(f"FlagOS TLE kernels are unavailable: {error}") from error
    require_flagos_tle(device)


def _validate_triton_instructions(program: CircuitIR, *, cuda: bool) -> None:
    """Check gate admission on source and finalized CUDA programs."""

    from flagquantum.core.operators.schema import get_operator_schema

    for instruction in program.instructions:
        if cuda and instruction.name == "unitary":
            _validate_triton_cuda_unitary(instruction)
            continue
        schema = get_operator_schema(instruction.name)
        if schema is None or not schema.unitary:
            raise CapabilityError(
                f"Triton CUDA has no unified CUDA kernel for gate {instruction.name!r}"
                if cuda
                else f"Triton-TLE has no unified FlagOS kernel for gate {instruction.name!r}"
            )


def _validate_triton_cuda_unitary(instruction: Instruction) -> None:
    import torch

    arity = len(instruction.wires)
    if arity not in (1, 2):
        raise CapabilityError("Triton CUDA explicit unitary requires one or two qubits")
    if instruction.matrix is None or instruction.params:
        raise CapabilityError("Triton CUDA explicit unitary requires a constant matrix")
    carried = getattr(instruction.matrix, "tensor", instruction.matrix)
    if getattr(carried, "requires_grad", False):
        raise CapabilityError("Triton CUDA explicit unitary requires a constant matrix")
    dimension = 2**arity
    try:
        matrix = torch.as_tensor(carried, dtype=torch.complex128, device="cpu")
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValidationError(
            "Triton CUDA explicit unitary requires a dense matrix"
        ) from error
    if matrix.layout != torch.strided or matrix.numel() != dimension**2:
        raise ValidationError(
            f"Triton CUDA explicit unitary requires a {dimension}x{dimension} matrix"
        )
    matrix = matrix.reshape(dimension, dimension)
    identity = torch.eye(dimension, dtype=matrix.dtype, device=matrix.device)
    if not torch.allclose(matrix.mH @ matrix, identity, atol=1e-6, rtol=1e-5):
        raise ValidationError("Triton CUDA explicit unitary must satisfy U†U = I")


def _require_triton_cuda(device: str) -> None:
    import torch

    from flagquantum.compute.local import resolve_platform_device
    from flagquantum.simulation.kernels.provenance import triton_module_spec

    try:
        resolve_platform_device(device)
        if torch.version.cuda is None:
            raise RuntimeError("PyTorch does not provide NVIDIA CUDA")
        if triton_module_spec() is None:
            raise ImportError("the Triton module is not installed")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise CapabilityError(
            f"Triton CUDA kernels are unavailable: {error}"
        ) from error
