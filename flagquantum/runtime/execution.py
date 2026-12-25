"""Canonical execution services for FlagQuantum circuits and devices."""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, MeasurementNode, ensure_circuit_ir

from ..compiler import compile as compile_program
from ..compiler import lower_noise_model
from ..core.classical.control import is_classical_control_instruction
from ..core.numerics import coerce_accuracy_requirement, coerce_precision_plan
from ..core.runtime_config import (
    RuntimeConfig,
    get_runtime_config,
    runtime_config,
)
from ..errors import CapabilityError, ExecutionError, ValidationError
from ._env import env_int
from ._run import run
from .backend_registry import resolve_device, resolve_dtype
from .distributed.backend_policy import (
    DistributedBackendPolicy,
    resolve_distributed_backend_policy,
)
from .distributed.backend_policy import (
    _resolve_backend_policy as _resolve_policy_from_options,
)
from .distributed.scope_state import (
    _resolve_process_group,
    active_distributed_context,
    active_world_size,
)
from .execution_plan import ExecutionPlan
from .planner import build_noisy_execution_plan, select_execution_mode
from .planner import plan_advanced as build_plan

if TYPE_CHECKING:
    from flagquantum.core.noise import NoiseModel
    from flagquantum.runtime.results import ExecutionResult


def _peek_policy_from_options(options: dict[str, Any]) -> DistributedBackendPolicy:
    backend_policy = options.get("distributed_backend_policy")
    jax_backend = options.get("jax_backend")
    torch_backend = options.get("torch_backend")
    if backend_policy is not None:
        if not isinstance(backend_policy, DistributedBackendPolicy):
            raise TypeError(
                "distributed_backend_policy must be a DistributedBackendPolicy"
            )
        policy = backend_policy
    else:
        policy = resolve_distributed_backend_policy(
            profile=options.get("distributed_profile")
        )
    if jax_backend is None and torch_backend is None:
        return policy
    return replace(
        policy,
        jax_backend=str(jax_backend or policy.jax_backend),
        torch_backend=str(torch_backend or policy.torch_backend),
    )


def _resolve_execution_precision(
    program_dtype: str | torch.dtype,
    *,
    requested_dtype: str | torch.dtype | None = None,
    requested_precision: str | torch.dtype | None = None,
) -> torch.dtype:
    if requested_dtype is not None and requested_precision is not None:
        _, dtype_precision = resolve_dtype(requested_dtype)
        _, named_precision = resolve_dtype(requested_precision)
        if dtype_precision != named_precision:
            raise ValueError(
                "dtype and precision request different execution precisions"
            )
    _, program_precision = resolve_dtype(program_dtype)
    _, execution_precision = resolve_dtype(
        requested_dtype or requested_precision or program_precision
    )
    if program_precision == torch.complex128 and execution_precision == torch.complex64:
        raise ValueError(
            "precision=complex64 would demote a complex128 program; construct "
            "the program with complex64 precision instead"
        )
    return execution_precision


def _validate_flagos_statevector(
    ir: CircuitIR,
    options: dict[str, Any],
    *,
    accuracy_requirement: Any = None,
    precision_plan: Any = None,
) -> tuple[Any, Any, Any, Any] | None:
    """Validate the requested FlagOS statevector workload and its numerics."""

    requested_device = options.get("device", "auto")
    device = resolve_device(requested_device)
    if device.type != "flagos":
        if accuracy_requirement is not None or precision_plan is not None:
            raise NotImplementedError(
                "explicit numerical contract enforcement is currently available "
                "only for local statevector execution through flagos"
            )
        return None
    from flagquantum.compute.local import get_platform_runtime

    from .numerical_validation import certify_statevector_local_p0
    from .operator_probes import preflight_statevector_local_p0

    platform = get_platform_runtime("flagos")
    provider = platform.identity().provider
    _, complex_dtype = resolve_dtype(options.get("dtype") or ir.dtype)
    dtype = str(complex_dtype).removeprefix("torch.")
    report = preflight_statevector_local_p0(
        device=device,
        dtype=dtype,
        provider=provider,
    )
    report.require_supported()
    accuracy = coerce_accuracy_requirement(accuracy_requirement, dtype=dtype)
    precision = coerce_precision_plan(precision_plan, dtype=dtype)
    numerical_report = certify_statevector_local_p0(
        device=device,
        dtype=dtype,
        provider=provider,
        accuracy_requirement=accuracy,
        precision_plan=precision,
    )
    numerical_report.require_accepted()
    return report, accuracy, precision, numerical_report


def _distributed_world_size_from_options(
    options: dict[str, Any],
    *,
    backend_policy: DistributedBackendPolicy,
    default: int = 1,
) -> int:
    """Resolve world size from explicit options, torchrun, or local policy."""

    explicit_world_size: int | None = None
    if "world_size" in options and "world_sz" in options:
        world_size = max(1, int(options["world_size"]))
        world_sz = max(1, int(options["world_sz"]))
        if world_size != world_sz:
            raise ValidationError(
                f"world_size={world_size} conflicts with world_sz={world_sz}"
            )
        explicit_world_size = world_size
    elif "world_size" in options:
        explicit_world_size = max(1, int(options["world_size"]))
    elif "world_sz" in options:
        explicit_world_size = max(1, int(options["world_sz"]))

    scoped_world_size = active_world_size()
    if explicit_world_size is not None:
        if (
            scoped_world_size is not None
            and explicit_world_size != scoped_world_size
        ):
            raise ValidationError(
                f"world_size={explicit_world_size} conflicts with active "
                f"fq.distributed world_size={scoped_world_size}"
            )
        return explicit_world_size
    if scoped_world_size is not None:
        return max(1, scoped_world_size)
    env_world_size = env_int("WORLD_SIZE", 0)
    if backend_policy.profile == "production" and env_world_size > 0:
        return max(1, env_world_size)
    if backend_policy.profile == "development" and backend_policy.local_world_size > 1:
        return max(1, int(backend_policy.local_world_size))
    return max(1, int(default))


def _distributed_local_world_size(
    *,
    world_size: int,
    backend_policy: DistributedBackendPolicy,
) -> int:
    if backend_policy.local_world_size > 1:
        return max(1, min(int(world_size), int(backend_policy.local_world_size)))
    return max(1, int(world_size))


def _production_statevector_options(
    device_options: dict[str, Any],
    *,
    world_size: int,
    measure: bool,
) -> dict[str, Any]:
    process_group = _resolve_process_group(device_options.get("process_group"))
    scope = active_distributed_context()
    if process_group is not None and not torch.distributed.is_initialized():
        raise ExecutionError(
            "process_group requires an initialized torch.distributed runtime"
        )
    if world_size > 1 and process_group is None and not torch.distributed.is_initialized():
        raise ExecutionError(
            "production distributed statevector execution requires an initialized "
            "torch.distributed process group"
        )
    if process_group is not None:
        actual_world_size = int(
            torch.distributed.get_world_size(process_group)
        )
    elif scope is not None and not scope.initialized:
        actual_world_size = 1
    elif torch.distributed.is_initialized():
        actual_world_size = int(torch.distributed.get_world_size())
    else:
        actual_world_size = 1
    if actual_world_size != world_size:
        raise ExecutionError(
            "planned distributed world size does not match the active process group: "
            f"{world_size} != {actual_world_size}"
        )
    if measure:
        raise ExecutionError(
            "measure=True is not supported by the rank-local production result; "
            "use a supported distributed observable execution path"
        )
    option_names = {
        "exchange_buffer_bytes",
        "compact_index_threshold",
        "process_group",
        "fuse_cross_shard_gates",
        "pipeline_pair_exchange",
        "wire_layout",
        "preferred_local_wires",
        "persistent_wire_layout",
    }
    resolved = {
        name: device_options[name] for name in option_names if name in device_options
    }
    if process_group is not None:
        resolved["process_group"] = process_group
    return resolved


def run_distributed(
    ir: CircuitIR,
    *,
    device: torch.device | str | None = None,
    measure: bool = False,
    optimize: bool = True,
    return_plan: bool = False,
    coupling_map: Any | None = None,
    **device_options: Any,
) -> Any:
    """Execute a FlagQuantum IR on a native distributed device."""

    if device is not None and not isinstance(device, (str, torch.device)):
        raise TypeError("device must be a torch.device, device string, or None")
    if any(is_classical_control_instruction(item) for item in ir.instructions):
        raise CapabilityError(
            "dynamic_conditional_execution_unsupported: distributed execution "
            "does not carry classical feedback; use "
            "fq.experimental.dynamic.run_dynamic(..., shots=...)"
        )
    provided_execution_plan = device_options.pop("_execution_plan", None)
    execution_ir = (
        ir
        if provided_execution_plan is not None
        else compile_program(
            ir,
            coupling_map=coupling_map,
            optimize=optimize,
        )
    )
    requested_dtype = device_options.pop("dtype", None)
    requested_precision = device_options.pop("precision", None)
    execution_precision = _resolve_execution_precision(
        execution_ir.dtype,
        requested_dtype=requested_dtype,
        requested_precision=requested_precision,
    )
    if "world_size" in device_options and "world_sz" not in device_options:
        device_options["world_sz"] = device_options.pop("world_size")
    backend_policy = _resolve_policy_from_options(device_options)
    if device is None:
        device = device_options.pop("device", None)
    if device is None or str(device) == "auto":
        device = resolve_device(device)
    world_size = _distributed_world_size_from_options(
        device_options,
        backend_policy=backend_policy,
    )
    device_options["world_sz"] = world_size
    batch_size = int(device_options.get("bsz", 1))
    local_world_size = _distributed_local_world_size(
        world_size=world_size,
        backend_policy=backend_policy,
    )
    execution_plan = provided_execution_plan or build_plan(
        execution_ir,
        bsz=batch_size,
        world_size=world_size,
        complex_bytes=execution_precision.itemsize,
        optimize=False,
    )
    if (
        backend_policy.profile == "development"
        and backend_policy.torch_backend == "local_tensor"
    ):
        from ..simulation.statevector.noisy import expectation_z
        from .executors.statevector import simulate_distributed_statevector_local

        local_result = simulate_distributed_statevector_local(
            execution_ir,
            world_size=world_size,
            bsz=batch_size,
            device=device,
            dtype=execution_precision,
            backend_policy=backend_policy,
        )
        result = (
            expectation_z(local_result.state, execution_ir.n_wires)
            if measure
            else local_result
        )
    elif (
        backend_policy.profile == "production"
        and backend_policy.torch_backend == "torch_distributed"
    ):
        from .executors.statevector import execute_torch_distributed_statevector

        executor_options = _production_statevector_options(
            device_options,
            world_size=world_size,
            measure=measure,
        )
        result = execute_torch_distributed_statevector(
            execution_ir,
            device=device,
            dtype=execution_precision,
            local_world_size=local_world_size,
            **executor_options,
        )
    else:
        raise ExecutionError(
            "unsupported distributed statevector backend policy: "
            f"{backend_policy.profile}/{backend_policy.torch_backend}"
        )
    if return_plan:
        return result, execution_plan
    return result


def run_native(
    circuit_or_ir: Any,
    *,
    noise_model: NoiseModel | None = None,
    mode: str = "auto",
    return_plan: bool = False,
    **options: Any,
) -> Any:
    """Run FlagQuantum IR through native local execution paths."""

    ir = ensure_circuit_ir(circuit_or_ir)
    selected_config = options.pop("config", None)
    if selected_config is None:
        manifest = ir.metadata.get("runtime_config")
        selected_config = (
            RuntimeConfig.from_manifest(manifest)
            if manifest is not None
            else get_runtime_config()
        )
    execution_dtype = _resolve_execution_precision(
        ir.dtype, requested_dtype=options.get("dtype")
    )
    selected_config = selected_config.with_overrides(
        complex_dtype=str(execution_dtype).removeprefix("torch.")
    )
    options["dtype"] = execution_dtype
    operator_backend_name = options.pop("operator_backend", None)
    operator_backend_include = options.pop("operator_backend_include", None)
    operator_backend_include_experimental = options.pop(
        "operator_backend_include_experimental", None
    )
    operator_backend_strict = options.pop("operator_backend_strict", None)

    with ExitStack() as contexts:
        contexts.enter_context(runtime_config(selected_config))
        if operator_backend_name is not None or os.environ.get("FQ_OPERATOR_BACKEND"):
            from flagquantum.compute.local.flaggems import (
                operator_backend as operator_backend_context,
            )

            contexts.enter_context(
                operator_backend_context(
                    operator_backend_name,
                    include=operator_backend_include,
                    include_experimental=operator_backend_include_experimental,
                    strict=operator_backend_strict,
                )
            )
        return _run_native(
            circuit_or_ir,
            noise_model=noise_model,
            mode=mode,
            return_plan=return_plan,
            **options,
        )


def _simulation_kernel_options(options: dict[str, Any]) -> dict[str, Any]:
    simulation_options = dict(options)
    for name in (
        "memory_limit_bytes",
        "world_size",
        "world_sz",
        "coupling_map",
        "optimize",
    ):
        simulation_options.pop(name, None)
    return simulation_options


def _noisy_statevector_memory_bytes(
    execution_plan: ExecutionPlan,
    noise_model: NoiseModel,
    options: dict[str, Any],
) -> int:
    active_trajectories = min(
        int(options.get("trajectories", 32)),
        int(options.get("trajectory_batch_size", 32)),
    )
    maximum_kraus_rank = max(
        (len(rule.channel.kraus) for rule in noise_model.rules),
        default=1,
    )
    workspace_factor = 2 + max(
        4 if noise_model.device_profile else 1,
        maximum_kraus_rank,
    )
    return int(execution_plan.state_bytes) * active_trajectories * workspace_factor


def _run_noisy_statevector_mode(
    circuit_or_ir: Any,
    execution_ir: CircuitIR,
    noise_model: NoiseModel,
    *,
    coupling_map: Any,
    options: dict[str, Any],
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
) -> tuple[Any, ExecutionPlan]:
    from .executors.statevector import run_noisy_statevector
    from .executors.statevector.noisy import _run_lowered_noisy_statevector

    statevector_options = dict(options)
    statevector_options.pop("memory_limit_bytes", None)
    if "world_sz" in statevector_options:
        statevector_options["world_size"] = int(statevector_options.pop("world_sz"))
    statevector_options.pop("coupling_map", None)
    statevector_options.pop("optimize", None)

    if provided_execution_plan is not None:
        result = _run_lowered_noisy_statevector(
            execution_ir,
            noise_model,
            **statevector_options,
        )
        return result, provided_execution_plan

    source = execution_ir if coupling_map is not None else circuit_or_ir
    result = run_noisy_statevector(source, noise_model, **statevector_options)
    execution_plan = build_plan(
        execution_ir,
        noise_model=noise_model,
        state_mode="statevector",
        **plan_options,
    )
    noisy_plan = build_noisy_execution_plan(
        execution_plan,
        representation="statevector",
        evolution="quantum_trajectory",
        trajectories=int(options.get("trajectories", 32)),
        seed=options.get("seed", 0),
        min_trajectories=int(options.get("min_trajectories", 1)),
        target_standard_error=options.get("target_standard_error"),
        memory_limit_bytes=options.get("memory_limit_bytes"),
        estimated_memory_bytes=_noisy_statevector_memory_bytes(
            execution_plan,
            noise_model,
            options,
        ),
        noise_model_identity=noise_model.identity,
    )
    return result, replace(execution_plan, noisy_execution_plan=noisy_plan)


def _resolve_simulation_plan(
    execution_ir: CircuitIR,
    *,
    state_mode: str,
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
    world_size: int | None = None,
) -> ExecutionPlan:
    if provided_execution_plan is not None:
        return provided_execution_plan
    options = dict(plan_options)
    if world_size is not None:
        options["world_size"] = world_size
    return build_plan(execution_ir, state_mode=state_mode, **options)


def _run_mps_mode(
    mode: str,
    circuit_or_ir: Any,
    execution_ir: CircuitIR,
    *,
    coupling_map: Any,
    options: dict[str, Any],
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
) -> tuple[Any, ExecutionPlan]:
    source = execution_ir if coupling_map is not None else circuit_or_ir
    mps_options = _simulation_kernel_options(options)
    world_size: int | None = None
    result: Any

    if mode == "mps":
        from ..simulation.mps.entrypoints import run_mps

        result = run_mps(source, **mps_options)
    elif mode == "adaptive_mps":
        from ..simulation.mps.entrypoints import run_mps_adaptive

        result = run_mps_adaptive(source, **mps_options)
    else:
        world_size = _distributed_world_size_from_options(
            options,
            backend_policy=_peek_policy_from_options(options),
        )
        process_group = _resolve_process_group(options.get("process_group"))
        if process_group is not None:
            mps_options["process_group"] = process_group
        if mode == "distributed_mps":
            from .executors.mps import run_distributed_mps

            result = run_distributed_mps(
                source,
                world_size=world_size,
                **mps_options,
            )
        elif mode == "jax_sharded_mps":
            from .executors.jax import run_jax_sharded_mps

            result = run_jax_sharded_mps(
                source,
                world_size=world_size,
                **mps_options,
            )
        else:
            raise ValueError(f"unsupported MPS execution mode: {mode}")

    return result, _resolve_simulation_plan(
        execution_ir,
        state_mode="mps",
        plan_options=plan_options,
        provided_execution_plan=provided_execution_plan,
        world_size=world_size,
    )


def _run_tensor_network_mode(
    mode: str,
    circuit_or_ir: Any,
    execution_ir: CircuitIR,
    *,
    coupling_map: Any,
    options: dict[str, Any],
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
) -> tuple[Any, ExecutionPlan]:
    source = execution_ir if coupling_map is not None else circuit_or_ir
    tensor_network_options = _simulation_kernel_options(options)
    world_size: int | None = None
    result: Any

    if mode == "tensor_network":
        from ..simulation.tensor_network.entrypoints import run_tensor_network

        # A declared memory limit is this run's capacity, and the planner admitted
        # tensor network against it. The estimate the planner compares with is a
        # floor, so it becomes a hard peak budget for every contraction: the run
        # slices
        # to fit it, or raises instead of overrunning the memory it was admitted
        # for. Without a declared limit there is no capacity to enforce.
        tensor_network_options.pop("max_intermediate_bytes", None)
        result = run_tensor_network(
            source,
            max_intermediate_bytes=options.get("memory_limit_bytes"),
            **tensor_network_options,
        )
    else:
        world_size = _distributed_world_size_from_options(
            options,
            backend_policy=_peek_policy_from_options(options),
        )
        process_group = _resolve_process_group(options.get("process_group"))
        if process_group is not None:
            tensor_network_options["process_group"] = process_group
        if mode == "distributed_tensor_network":
            from .executors.tensor_network.execution import (
                run_distributed_tensor_network,
            )

            result = run_distributed_tensor_network(
                source,
                world_size=world_size,
                **tensor_network_options,
            )
        elif mode == "jax_sharded_tensor_network":
            from .executors.jax import run_jax_sharded_tensor_network

            result = run_jax_sharded_tensor_network(
                source,
                world_size=world_size,
                **tensor_network_options,
            )
        else:
            raise ValueError(f"unsupported tensor-network execution mode: {mode}")

    return result, _resolve_simulation_plan(
        execution_ir,
        state_mode="tensor_network",
        plan_options=plan_options,
        provided_execution_plan=provided_execution_plan,
        world_size=world_size,
    )


def _run_statevector_mode(
    circuit_or_ir: Any,
    execution_ir: CircuitIR,
    *,
    coupling_map: Any,
    options: dict[str, Any],
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
) -> tuple[Any, ExecutionPlan]:
    initial_state = options.pop("_initial_state", None)
    cache = options.pop("_statevector_cache", None)
    accuracy_requirement = options.pop("accuracy_requirement", None)
    precision_plan = options.pop("precision_plan", None)
    numerical_contracts = _validate_flagos_statevector(
        execution_ir,
        options,
        accuracy_requirement=accuracy_requirement,
        precision_plan=precision_plan,
    )
    if (
        (
            provided_execution_plan is None
            or getattr(circuit_or_ir, "_inputs", None) is not None
        )
        and coupling_map is None
        and hasattr(circuit_or_ir, "state")
        and getattr(circuit_or_ir, "dtype", None) == options["dtype"]
    ):
        result = circuit_or_ir.state()
    else:
        from ..simulation.statevector.local import run_local_statevector

        state_options = (
            {} if initial_state is None else {"initial_state": initial_state}
        )
        if cache is not None:
            state_options["cache"] = cache
        result = run_local_statevector(
            execution_ir,
            batch_size=int(options.get("bsz", 1)),
            device=resolve_device(options.get("device")),
            dtype=options["dtype"],
            **state_options,
        )

    execution_plan = provided_execution_plan or build_plan(
        execution_ir,
        state_mode="statevector",
        **plan_options,
    )
    if numerical_contracts is None or provided_execution_plan is not None:
        return result, execution_plan

    operator_preflight, accuracy, precision, numerical_validation = numerical_contracts
    routing_plan = dict(execution_plan.routing_plan or {})
    routing_plan.update(
        {
            "operator_preflight": operator_preflight.to_dict(),
            "accuracy_requirement": accuracy.to_dict(),
            "accuracy_requirement_hash": accuracy.content_hash(),
            "precision_plan": precision.to_dict(),
            "precision_plan_hash": precision.content_hash(),
            "numerical_validation": numerical_validation.to_dict(),
        }
    )
    return result, replace(execution_plan, routing_plan=routing_plan)


def _run_density_matrix_mode(
    execution_ir: CircuitIR,
    noise_model: NoiseModel | None,
    *,
    options: dict[str, Any],
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
) -> tuple[Any, ExecutionPlan]:
    from .noise_registry import execute_noisy_plan

    lowered = (
        execution_ir
        if provided_execution_plan is not None
        else lower_noise_model(execution_ir, noise_model)
    )
    execution_plan = provided_execution_plan or build_plan(
        lowered,
        state_mode="density_matrix",
        **plan_options,
    )
    # A declared limit is this run's capacity: the plan states what the run needs.
    limit = options.get("memory_limit_bytes")
    if limit is not None and execution_plan.state_bytes > int(limit):
        raise CapabilityError(
            f"mode='density_matrix' needs {execution_plan.state_bytes} bytes for the "
            f"dense density matrix, above memory_limit_bytes={int(limit)}; the exact "
            "and dense representation has no smaller equivalent to fall back to"
        )
    noisy_plan = build_noisy_execution_plan(
        execution_plan,
        representation="density_matrix",
        evolution="exact_channel",
        memory_limit_bytes=limit,
        noise_model_identity=getattr(noise_model, "identity", None),
    )
    if provided_execution_plan is None:
        execution_plan = replace(execution_plan, noisy_execution_plan=noisy_plan)

    density_options = dict(options)
    density_options.pop("coupling_map", None)
    density_options.pop("optimize", None)
    result = execute_noisy_plan(lowered, noisy_plan, options=density_options)
    return result, execution_plan


def _run_noisy_mps_mode(
    mode: str,
    source: Any,
    execution_ir: CircuitIR,
    noise_model: NoiseModel | None,
    *,
    options: dict[str, Any],
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
) -> tuple[Any, ExecutionPlan]:
    from .executors.mps.noisy import (
        run_lowered_noisy_mps,
        run_lowered_noisy_mps_trajectory,
    )

    mps_options = _simulation_kernel_options(options)
    lowered = (
        execution_ir
        if provided_execution_plan is not None
        else lower_noise_model(execution_ir, noise_model)
    )
    if mode == "mps_trajectory":
        trajectories = 1
        min_trajectories = 1
        target_standard_error = None
        result = run_lowered_noisy_mps_trajectory(
            lowered,
            source=source,
            **mps_options,
        )
    elif mode == "noisy_mps":
        world_size = _distributed_world_size_from_options(
            options,
            backend_policy=_peek_policy_from_options(options),
        )
        if world_size > 1 and "rank" not in options:
            raise NotImplementedError(
                "public noisy_mps execution does not perform distributed statistics "
                "reduction; pass an explicit rank for rank-local execution and "
                "merge_noisy_mps_results, or use noisy_statevector"
            )
        trajectories = int(options.get("trajectories", 32))
        min_trajectories = int(options.get("min_trajectories", 1))
        target_standard_error = options.get("target_standard_error")
        result = run_lowered_noisy_mps(
            lowered,
            source=source,
            noise_model=noise_model,
            world_size=world_size,
            **mps_options,
        )
    else:
        raise ValueError(f"unsupported noisy MPS execution mode: {mode}")

    execution_plan = provided_execution_plan or build_plan(
        execution_ir,
        noise_model=noise_model,
        state_mode="mps",
        **plan_options,
    )
    if provided_execution_plan is not None:
        return result, execution_plan

    noisy_plan = build_noisy_execution_plan(
        execution_plan,
        representation="mps",
        evolution="quantum_trajectory",
        trajectories=trajectories,
        seed=options.get("seed"),
        min_trajectories=min_trajectories,
        target_standard_error=target_standard_error,
        cutoff=float(options.get("cutoff", 0.0)),
        memory_limit_bytes=options.get("memory_limit_bytes"),
        noise_model_identity=getattr(noise_model, "identity", None),
    )
    return result, replace(execution_plan, noisy_execution_plan=noisy_plan)


def _normalize_native_mode(mode: str) -> str:
    return {
        "distributed": "distributed_statevector",
        "tn": "tensor_network",
        "distributed_tn": "distributed_tensor_network",
        "jax_sharded_tn": "jax_sharded_tensor_network",
    }.get(mode, mode)


def _native_plan_options(
    options: dict[str, Any],
    mode: str,
    *,
    output_target: str,
    target_count: int,
    require_gradients: bool,
    allow_approximate: bool,
) -> dict[str, Any]:
    distributed_mode = mode in {
        "auto",
        "distributed_statevector",
        "distributed_mps",
        "jax_sharded_mps",
        "distributed_tensor_network",
        "jax_sharded_tensor_network",
    }
    world_size = int(options.get("world_size", options.get("world_sz", 1)))
    if distributed_mode:
        world_size = _distributed_world_size_from_options(
            options,
            backend_policy=_peek_policy_from_options(options),
        )
    plan_options: dict[str, Any] = {
        "bsz": int(options.get("bsz", 1)),
        "world_size": world_size,
        "target": output_target,
        "target_count": target_count,
        "require_gradients": require_gradients,
        "allow_approximate": allow_approximate,
        "complex_bytes": torch.empty((), dtype=options["dtype"]).element_size(),
    }
    for name in ("max_bond", "cutoff", "memory_limit_bytes", "trajectories"):
        if name in options:
            plan_options[name] = options[name]
    return plan_options


def _with_resolved_native_device(
    options: dict[str, Any],
    source: Any,
) -> dict[str, Any]:
    if options.get("device") is not None and str(options.get("device")) != "auto":
        return options
    resolved = dict(options)
    source_device = getattr(source, "device", None)
    resolved["device"] = (
        str(source_device)
        if source_device is not None and str(source_device) != "auto"
        else str(resolve_device(options.get("device")))
    )
    return resolved


def _run_standard_native_mode(
    mode: str,
    circuit_or_ir: Any,
    execution_ir: CircuitIR,
    noise_model: NoiseModel | None,
    *,
    coupling_map: Any,
    options: dict[str, Any],
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
) -> tuple[Any, ExecutionPlan]:
    if mode not in {"density_matrix", "stabilizer"} and noise_model is not None:
        raise ValueError("Noise models require density_matrix mode.")
    if mode == "statevector":
        return _run_statevector_mode(
            circuit_or_ir,
            execution_ir,
            coupling_map=coupling_map,
            options=options,
            plan_options=plan_options,
            provided_execution_plan=provided_execution_plan,
        )
    if mode == "density_matrix":
        return _run_density_matrix_mode(
            execution_ir,
            noise_model,
            options=options,
            plan_options=plan_options,
            provided_execution_plan=provided_execution_plan,
        )
    if mode in {"mps", "adaptive_mps", "distributed_mps", "jax_sharded_mps"}:
        return _run_mps_mode(
            mode,
            circuit_or_ir,
            execution_ir,
            coupling_map=coupling_map,
            options=options,
            plan_options=plan_options,
            provided_execution_plan=provided_execution_plan,
        )
    if mode == "stabilizer":
        from .executors.stabilizer import run_stabilizer_mode

        # Lower here because a scene becomes positioned channel instructions
        # through a Compiler dependency Runtime owns, not the executor. The
        # density-matrix sibling does the same. A run with a plan does not lower
        # again: that plan's execution program already carries the channels.
        stabilizer_ir = (
            execution_ir
            if provided_execution_plan is not None
            else lower_noise_model(execution_ir, noise_model)
        )
        return run_stabilizer_mode(
            stabilizer_ir,
            options=options,
            plan_options=plan_options,
            provided_execution_plan=provided_execution_plan,
        )
    return _run_tensor_network_mode(
        mode,
        circuit_or_ir,
        execution_ir,
        coupling_map=coupling_map,
        options=options,
        plan_options=plan_options,
        provided_execution_plan=provided_execution_plan,
    )


def _run_noisy_native_mode(
    mode: str,
    circuit_or_ir: Any,
    execution_ir: CircuitIR,
    noise_model: NoiseModel | None,
    *,
    coupling_map: Any,
    options: dict[str, Any],
    plan_options: dict[str, Any],
    provided_execution_plan: ExecutionPlan | None,
) -> tuple[Any, ExecutionPlan]:
    if mode == "noisy_statevector":
        if noise_model is None:
            raise ValueError("noisy_statevector mode requires a noise_model")
        return _run_noisy_statevector_mode(
            circuit_or_ir,
            execution_ir,
            noise_model,
            coupling_map=coupling_map,
            options=options,
            plan_options=plan_options,
            provided_execution_plan=provided_execution_plan,
        )
    source = execution_ir if coupling_map is not None else circuit_or_ir
    return _run_noisy_mps_mode(
        mode,
        source,
        execution_ir,
        noise_model,
        options=options,
        plan_options=plan_options,
        provided_execution_plan=provided_execution_plan,
    )


def _run_native(
    circuit_or_ir: Any,
    *,
    noise_model: NoiseModel | None,
    mode: str,
    return_plan: bool,
    **options: Any,
) -> Any:
    provided_execution_plan = options.pop("_execution_plan", None)
    mode = _normalize_native_mode(mode)
    output_target = options.pop("output_target", "full_state")
    target_count = int(options.pop("target_count", 1))
    require_gradients = bool(options.pop("require_gradients", False))
    allow_approximate = bool(options.pop("allow_approximate", True))
    noise_performance_calibration = options.pop("noise_performance_calibration", None)
    selector_min_trajectories = int(options.get("min_trajectories", 1))
    selector_target_standard_error = options.get("target_standard_error")
    selector_pilot_variance = options.pop("pilot_variance", None)
    selector_pilot_trajectories = options.pop("pilot_trajectories", None)
    selector_pilot_confidence_level = options.pop("pilot_confidence_level", None)
    selector_pilot_observable_count = int(options.pop("pilot_observable_count", 1))
    ir = ensure_circuit_ir(circuit_or_ir)
    plan_options = _native_plan_options(
        options,
        mode,
        output_target=output_target,
        target_count=target_count,
        require_gradients=require_gradients,
        allow_approximate=allow_approximate,
    )
    options = _with_resolved_native_device(options, circuit_or_ir)
    optimize = bool(options.get("optimize", True))
    coupling_map = options.get("coupling_map")
    execution_ir = (
        ir
        if provided_execution_plan is not None
        else compile_program(
            ir,
            coupling_map=coupling_map,
            optimize=optimize if coupling_map is not None else False,
        )
    )
    if mode == "auto":
        mode = select_execution_mode(
            execution_ir,
            noise_model=noise_model,
            trajectory_batch_size=int(options.get("trajectory_batch_size", 32)),
            noise_performance_calibration=noise_performance_calibration,
            min_trajectories=selector_min_trajectories,
            target_standard_error=selector_target_standard_error,
            pilot_variance=selector_pilot_variance,
            pilot_trajectories=selector_pilot_trajectories,
            pilot_confidence_level=selector_pilot_confidence_level,
            pilot_observable_count=selector_pilot_observable_count,
            **plan_options,
        )

    if mode == "distributed_statevector":
        if noise_model is not None:
            raise ValueError("Noise models require density_matrix mode.")
        distributed_options = dict(options)
        distributed_options["precision"] = distributed_options.pop("dtype")
        distributed_options.pop("max_bond", None)
        distributed_options.pop("cutoff", None)
        distributed_options.pop("memory_limit_bytes", None)
        distributed_options.pop("optimize", None)
        return run_distributed(
            execution_ir,
            optimize=False,
            return_plan=return_plan,
            _execution_plan=provided_execution_plan,
            **distributed_options,
        )

    standard_modes = {
        "statevector",
        "density_matrix",
        "mps",
        "adaptive_mps",
        "distributed_mps",
        "jax_sharded_mps",
        "tensor_network",
        "distributed_tensor_network",
        "jax_sharded_tensor_network",
        "stabilizer",
    }
    if mode in standard_modes:
        result, execution_plan = _run_standard_native_mode(
            mode,
            circuit_or_ir,
            execution_ir,
            noise_model,
            coupling_map=coupling_map,
            options=options,
            plan_options=plan_options,
            provided_execution_plan=provided_execution_plan,
        )
    elif mode in {"noisy_statevector", "mps_trajectory", "noisy_mps"}:
        result, execution_plan = _run_noisy_native_mode(
            mode,
            circuit_or_ir,
            execution_ir,
            noise_model,
            coupling_map=coupling_map,
            options=options,
            plan_options=plan_options,
            provided_execution_plan=provided_execution_plan,
        )
    else:
        raise ValueError(
            "mode must be 'auto', 'statevector', 'distributed_statevector', 'density_matrix', 'mps', 'adaptive_mps', 'distributed_mps', 'jax_sharded_mps', 'tensor_network', 'distributed_tensor_network', 'jax_sharded_tensor_network', 'jax_sharded_tn', 'distributed_tn', 'tn', 'noisy_statevector', 'mps_trajectory', 'noisy_mps', or 'stabilizer'."
        )

    if return_plan:
        return result, execution_plan
    return result


def run_advanced(
    program: Any,
    *,
    mode: str = "auto",
    noise_model: Any | None = None,
    measurements: Sequence[MeasurementNode] | None = None,
    **options: Any,
) -> ExecutionResult:
    """Experimental normalized execution with backend-specific controls."""

    source_ir = ensure_circuit_ir(program)
    requests = (
        tuple(source_ir.measurements) if measurements is None else tuple(measurements)
    )
    if any(not isinstance(request, MeasurementNode) for request in requests):
        raise TypeError("measurements must contain MeasurementNode instances")
    from .measurements import validate_measurements

    validate_measurements(requests, n_qubits=source_ir.n_wires)
    output, execution_plan = run_native(
        program,
        noise_model=noise_model,
        mode=mode,
        return_plan=True,
        **options,
    )
    aliases = {
        "distributed": "distributed_statevector",
        "tn": "tensor_network",
        "distributed_tn": "distributed_tensor_network",
        "jax_sharded_tn": "jax_sharded_tensor_network",
    }
    selected_mode = aliases.get(mode, mode)
    if selected_mode == "auto":
        noisy_plan = execution_plan.noisy_execution_plan
        selected_mode = (
            "noisy_statevector"
            if noisy_plan is not None
            and noisy_plan.representation == "statevector"
            and noisy_plan.evolution == "quantum_trajectory"
            else execution_plan.state_mode
        )
    return _normalize_execution_output(
        output,
        execution_plan,
        source_ir=source_ir,
        requests=requests,
        mode=selected_mode,
        noise_model=noise_model,
    )


def _normalize_execution_output(
    output: Any,
    execution_plan: ExecutionPlan,
    *,
    source_ir: CircuitIR,
    requests: Sequence[MeasurementNode],
    mode: str,
    noise_model: NoiseModel | None = None,
    stamp_local_engine: bool = True,
) -> ExecutionResult:
    from flagquantum.runtime.results import normalize_execution_result

    from .measurements import execute_measurements

    result = normalize_execution_result(output, mode=mode, plan=execution_plan)
    if mode == "stabilizer":
        # The tableau is a single-device representation, so the run states that
        # rather than leaving a reader to infer it from an absent field.
        result = replace(
            result,
            runtime={
                **dict(result.runtime),
                "execution_path": "local_stabilizer",
                "simulation_engine": "pauli_stabilizer_tableau",
                "device": "cpu",
                "distribution_semantics": "single_device_fast_path",
                "scalability_claim_allowed": False,
            },
        )
    if (
        stamp_local_engine
        and mode == "statevector"
        and execution_plan.world_size == 1
        and isinstance(result.state, torch.Tensor)
    ):
        from flagquantum.compute.local import get_platform_runtime

        actual_device = result.state.device
        platform = get_platform_runtime(actual_device.type)
        requested_device = str(
            (execution_plan.runtime_config or {}).get("device", actual_device)
        )
        if requested_device.split(":", 1)[0] != actual_device.type:
            raise ExecutionError(
                "local statevector execution returned data on "
                f"{actual_device} instead of planned device {requested_device}"
            )
        native_output = result.__dict__.get("_native_output")
        result = replace(
            result,
            runtime={
                **dict(result.runtime),
                "execution_path": "local_statevector",
                "simulation_engine": "pytorch_statevector",
                "platform_provider": platform.identity().provider,
                "device": str(actual_device),
                "distribution_semantics": "single_device_fast_path",
            },
            provenance={
                **dict(result.provenance),
                "requested_device": requested_device,
                "selected_device": str(actual_device),
                "cpu_fallback_used": False,
            },
        )
        if native_output is not None:
            object.__setattr__(result, "_native_output", native_output)
    measurement_results = execute_measurements(
        output,
        requests,
        n_qubits=source_ir.n_wires,
        noise_model=noise_model,
    )
    first_samples = next(
        (
            item.value
            for item in measurement_results
            if item.kind in {"sample", "sample_ps"}
            and isinstance(item.value, torch.Tensor)
        ),
        result.samples,
    )
    normalized = replace(
        result,
        samples=first_samples,
        measurements=measurement_results,
    )
    native = result.__dict__.get("_native_output")
    if native is not None:
        object.__setattr__(normalized, "_native_output", native)
    return normalized


__all__ = [
    "ExecutionPlan",
    "run",
    "run_distributed",
    "run_native",
]
