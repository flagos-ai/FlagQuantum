"""Exact execution path for a validated executable plan."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from functools import lru_cache
from math import isqrt
from typing import TYPE_CHECKING, Any, cast

import torch

from flagquantum.core.ir.circuit import CircuitIR, MeasurementNode
from flagquantum.runtime.results import ExecutionResult

from ..core.classical.control import is_classical_control_instruction
from ..core.runtime_config import RuntimeConfig
from ..errors import (
    CapabilityError,
    ExecutionError,
    FlagQuantumError,
    ValidationError,
)
from .distributed.scope_state import active_world_size
from .execution_plan import ExecutionPlan
from .execution_plan_contract import (
    ExecutionPlanContractError,
    _canonical_program,
    _noise_model_from_payload,
    _require_mapping,
    has_initial_state_extension,
    has_runtime_inputs_extension,
    inspect_plan_for_execution,
    local_statevector_execution,
    remember_triton_cuda_execution,
    remember_triton_inputs,
    validate_plan_replay_environment,
)
from .measurements import validate_measurements

if TYPE_CHECKING:
    from ..core.target_capabilities import TargetCapabilitySnapshot
    from ._plan_targets import (
        execution_plan_precision_requirements,
        match_execution_plan_target_candidates,
    )


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))


def __getattr__(name: str) -> Any:
    if name in {
        "execution_plan_precision_requirements",
        "match_execution_plan_target_candidates",
    }:
        from . import _plan_targets

        return getattr(_plan_targets, name)
    raise AttributeError(name)


def probe_local_cpu_target_capabilities(
    precision: str,
    *,
    captured_at: datetime | None = None,
    ttl: timedelta = timedelta(minutes=5),
) -> TargetCapabilitySnapshot:
    from flagquantum.compute.local.cpu_target_capabilities import (
        probe_local_cpu_target_capabilities as probe,
    )

    return probe(precision, captured_at=captured_at, ttl=ttl)


@lru_cache(maxsize=4)
def _require_local_cpu_capabilities(
    backend: str,
    precision: str,
) -> None:
    """Validate each process-stable local CPU route once."""

    from ._plan_targets import (
        _LOCAL_CPU_REQUIREMENTS,
        _effective_precision_requirements,
    )
    from .target_capability_matching import (
        CandidateProvenance,
        RouteIntent,
        TargetCapabilityCandidate,
        match_target_capability_candidates,
    )

    snapshot = probe_local_cpu_target_capabilities(precision)
    requirements = _effective_precision_requirements(precision, _LOCAL_CPU_REQUIREMENTS)
    intent = RouteIntent(
        backend=backend,
        device_kind="cpu",
        cpu=True,
        effective_precision=precision,
        algorithm="local_execution",
        approximation="exact",
    )
    provenance = CandidateProvenance(
        intent_id=intent.intent_id,
        snapshot_id=snapshot.snapshot_id,
        backend=intent.backend,
        device_kind=intent.device_kind,
        cpu=intent.cpu,
        effective_precision=intent.effective_precision,
        algorithm=intent.algorithm,
        approximation=intent.approximation,
    )
    decision = match_target_capability_candidates(
        requirements,
        (
            TargetCapabilityCandidate(
                candidate_id=snapshot.snapshot_id,
                snapshot=snapshot,
                provenance=provenance,
            ),
        ),
        route_intent=intent,
    )
    if not decision.executable:
        details = "; ".join(blocker.message for blocker in decision.blockers)
        raise ExecutionError(f"local CPU capability preflight failed: {details}")


def _admitted_executor(name: str) -> Any | None:
    """Return the admitted execution route for ``name``.

    Only a backend the framework does not own is looked up. A route can disappear
    between planning and execution only if the extension that admitted it was
    withdrawn, which is reported instead of falling back to a framework backend.
    """

    from .backend_registry import BUILTIN_BACKEND_NAMES, resolve_backend_executor

    if name.lower() in BUILTIN_BACKEND_NAMES:
        return None
    executor = resolve_backend_executor(name)
    if executor is None:
        raise ExecutionError(
            f"backend {name!r} lost its execution route between planning and "
            "execution; re-admit the extension that owns it"
        )
    return executor


def _execute_through_backend(
    executor: Any,
    execution_plan: ExecutionPlan,
    execution_ir: CircuitIR,
    *,
    source_ir: CircuitIR,
    requests: Sequence[MeasurementNode],
    mode: str,
    decision: Mapping[str, Any],
    target: str,
    batch_size: int,
    world_size: int,
    precision: str,
    selected_config: RuntimeConfig,
) -> ExecutionResult:
    """Execute one plan through an extension-admitted backend."""

    from .backend_registry import get_backend_capabilities
    from .execution import _normalize_execution_output

    declared = get_backend_capabilities(str(decision["backend"]))
    if not declared.scalability_claim_allowed and world_size > 1:
        raise CapabilityError(
            f"backend {declared.name!r} declares distribution_semantics="
            f"{declared.distribution_semantics!r} and cannot serve a "
            f"world_size={world_size} request"
        )
    try:
        output = executor.execute(
            execution_ir,
            options={
                "backend": declared.name,
                "device": str(decision["device"]),
                "mode": mode,
                "dtype": precision,
                "batch_size": batch_size,
                "world_size": world_size,
                "target": target,
                "require_gradients": bool(decision["require_gradients"]),
                "allow_approximate": bool(decision["allow_approximate"]),
                "runtime_config": selected_config,
                "distribution_semantics": declared.distribution_semantics,
            },
        )
    except FlagQuantumError:
        raise
    except Exception as error:
        raise ExecutionError(
            f"backend {declared.name!r} execution failed: "
            f"{type(error).__name__}: {error}"
        ) from error
    result = _normalize_execution_output(
        output,
        execution_plan,
        source_ir=source_ir,
        requests=requests,
        mode=mode,
        noise_model=None,
        stamp_local_engine=False,
    )
    return replace(
        result,
        runtime={
            **dict(result.runtime),
            "backend": declared.name,
            "execution_path": "admitted_extension_backend",
            "simulation_engine": declared.tensor_backend,
            "distribution_semantics": declared.distribution_semantics,
            "scalability_claim_allowed": declared.scalability_claim_allowed,
        },
    )


def execute_plan(
    execution_plan: ExecutionPlan,
    *,
    initial_state: torch.Tensor | None = None,
    inputs: Mapping[str, float | torch.Tensor] | None = None,
) -> ExecutionResult:
    """Execute one verified plan without invoking planner or compiler again."""

    from .execution import _normalize_execution_output, run_native

    scoped_world_size = active_world_size()
    if scoped_world_size is not None and scoped_world_size != int(
        execution_plan.world_size
    ):
        raise ValidationError(
            f"execution plan world_size={execution_plan.world_size} conflicts "
            f"with active fq.distributed world_size={scoped_world_size}"
        )

    payload: Mapping[str, Any]
    prepared = local_statevector_execution(execution_plan)
    if prepared is None:
        payload, source_ir = inspect_plan_for_execution(execution_plan)
    else:
        payload, source_ir = prepared.payload, prepared.program
    prepared = validate_plan_replay_environment(
        execution_plan, payload, source_ir, prepared
    )
    bound_program = None
    direct_values = None
    rotation_inputs = None
    named_inputs_required = has_runtime_inputs_extension(payload)
    if inputs is not None and not named_inputs_required:
        raise CapabilityError(
            "this ExecutionPlan does not accept runtime inputs; run the symbolic Circuit to create a compatible plan"
        )
    if named_inputs_required:
        if initial_state is not None:
            raise CapabilityError("inputs and initial_state cannot be combined yet")
        from ._runtime_inputs import bind_runtime_inputs, checked_runtime_values

        if prepared is None and source_ir is not None:
            prepared = remember_triton_inputs(execution_plan, payload, source_ir)
        if (
            prepared is not None
            and prepared.binding is not None
            and prepared.binding.direct
            and payload["decision"]["method"] == "statevector"
        ):
            direct_values = checked_runtime_values(
                execution_plan,
                prepared.program,
                payload,
                inputs,
                prepared.binding.names,
                scalar=not torch.is_grad_enabled()
                and len(prepared.program.instructions) < 12,
            )
        elif (
            prepared is not None
            and prepared.binding is not None
            and payload["decision"]["backend"] == "triton"
            and payload["decision"]["method"] == "tensor_network"
            and payload["decision"]["world_size"] == 1
            and prepared.binding.rotation_slots
        ):
            from ._runtime_inputs import checked_rotation_inputs

            rotation_inputs = checked_rotation_inputs(execution_plan, prepared, inputs)
        else:
            bound_program = bind_runtime_inputs(
                execution_plan, inputs, prepared=prepared
            )
    input_required = has_initial_state_extension(payload)
    if initial_state is not None and not input_required:
        raise CapabilityError(
            "this ExecutionPlan does not accept external initial_state; run the source Circuit to create a compatible plan"
        )
    owned_input = None
    if input_required:
        from ._initial_state import bind_initial_state

        owned_input = bind_initial_state(
            execution_plan, initial_state, prepared=prepared
        )
    native_profile = payload["version"] in ("1.1", "1.2", "1.3", "2.0")
    if native_profile != (execution_plan.analysis is None):
        raise ExecutionPlanContractError(
            "identity_mismatch", "plan analysis contradicts its sealed program profile"
        )
    if payload["version"] == "2.0":
        from ._qudit_plan import execute_qudit_plan

        _require_local_cpu_capabilities("pytorch", payload["decision"]["precision"])
        return execute_qudit_plan(execution_plan, payload)
    if native_profile:
        from ._ising_plan import execute_ising_plan

        _require_local_cpu_capabilities(
            execution_plan.backend, execution_plan.precision
        )
        return execute_ising_plan(execution_plan)
    decision = _require_mapping("decision", payload["decision"])
    world_size = decision["world_size"]
    batch_size = decision["batch_size"]
    if (
        not isinstance(world_size, int)
        or isinstance(world_size, bool)
        or world_size < 1
    ):
        raise ExecutionPlanContractError(
            "identity_mismatch", "decision world_size must be a positive integer"
        )
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size < 1
    ):
        raise ExecutionPlanContractError(
            "identity_mismatch", "decision batch_size must be a positive integer"
        )
    assert source_ir is not None
    if prepared is None and any(
        is_classical_control_instruction(instruction)
        for instruction in source_ir.instructions
    ):
        if decision["device"] == "cpu" and decision["backend"] == "pytorch":
            _require_local_cpu_capabilities(
                str(decision["backend"]),
                str(decision["precision"]),
            )
        from ..dynamic import DynamicCircuit
        from .dynamic._final_outputs import (
            project_dynamic_final_outputs,
            validate_dynamic_final_outputs,
        )
        from .dynamic.execution import run_dynamic

        resolved = _require_mapping(
            "ExecutionPlan.resolved_options", payload["resolved_options"]
        )
        shots = resolved["shots"]
        seed = resolved["seed"]
        if type(shots) is not int or shots < 1:  # pragma: no cover - plan invariant
            raise ExecutionPlanContractError(
                "options_fingerprint_mismatch",
                "dynamic ExecutionPlan requires a positive integer shots value",
            )
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ExecutionPlanContractError(
                "options_fingerprint_mismatch",
                "dynamic ExecutionPlan seed must be null or a non-negative integer",
            )
        requests = validate_dynamic_final_outputs(
            source_ir, shots=shots, batch_size=batch_size
        )
        program = cast(
            DynamicCircuit,
            DynamicCircuit.from_ir(
                source_ir,
                bsz=batch_size,
                device=str(decision["device"]),
                dtype=getattr(torch, str(decision["precision"])),
            ),
        )
        memory_limit_bytes = cast(int | None, decision["memory_limit_bytes"])
        native = run_dynamic(
            program,
            shots=shots,
            seed=seed,
            max_batched_bytes=(
                memory_limit_bytes if memory_limit_bytes is not None else 256 * 1024**2
            ),
        )
        report = source_ir.metadata.get("select_lowering")
        if report and report["operations"][0]["path"] == "dynamic_unary_iteration":
            logical_qubits = report["logical_qubits"]
            result = cast(ExecutionResult, native.to_execution_result())
            final = result.measurements[0]
            samples = native.samples[:, :logical_qubits]
            return replace(
                result,
                samples=samples,
                measurements=(
                    replace(final, qubits=tuple(range(logical_qubits)), value=samples),
                ),
                runtime={
                    **result.runtime,
                    "select_lowering": report,
                    "mid_circuit_measurements_available": False,
                },
                plan=execution_plan,
                provenance={},
            )
        return replace(
            project_dynamic_final_outputs(
                cast(ExecutionResult, native.to_execution_result()), requests
            ),
            plan=execution_plan,
            provenance={},
        )
    if decision["device"] == "cpu" and decision["backend"] == "pytorch":
        _require_local_cpu_capabilities(
            str(decision["backend"]),
            str(decision["precision"]),
        )
    if prepared is None:
        prepared = remember_triton_cuda_execution(execution_plan, payload, source_ir)
    if bound_program is not None:
        execution_ir = bound_program
    elif prepared is not None:
        execution_ir = prepared.program
    else:
        execution_ir = _canonical_program(source_ir, execution_plan)
    noise_model = _noise_model_from_payload(payload)
    requests = prepared.requests if prepared is not None else source_ir.measurements
    validate_measurements(requests, n_qubits=source_ir.n_wires)
    mode = str(decision["method"])
    if (
        mode == "density_matrix"
        and noise_model is None
        and "construction_reset_repetitions" in source_ir.metadata
    ):
        # The sealed source order retains the repeated epoch boundaries.
        execution_ir = source_ir
    noisy_plan = execution_plan.noisy_execution_plan
    # The plan, not the argument, says what the program needs: an inline channel
    # has no model and still needs the trajectory route, and an MPS
    # representation without it silently returns the noiseless number.
    if (
        noisy_plan is not None
        and noisy_plan.representation == "mps"
        and noisy_plan.evolution == "quantum_trajectory"
    ):
        mode = "noisy_mps"
    if world_size > 1:
        mode = {
            "statevector": "distributed_statevector",
            "mps": "distributed_mps",
            "tensor_network": "distributed_tensor_network",
        }.get(mode, mode)
    precision = str(decision["precision"])
    if decision["backend"] in {"jax", "triton"}:
        if owned_input is not None or noise_model is not None:
            raise CapabilityError(
                "unified JAX/TLE execution does not accept external states or noise"
            )
        tn_metadata: dict[str, object] = {}
        if decision["backend"] == "triton" and mode == "tensor_network":
            from .executors.tensor_network.triton_replay import execute_circuit

            state, tn_metadata = execute_circuit(
                execution_ir,
                str(decision["device"]),
                decision["memory_limit_bytes"],
                gradients=bool(decision["require_gradients"]),
                rotation_inputs=rotation_inputs,
                dtype=getattr(torch, precision),
                binding=(
                    (str(payload["identity"]), prepared.binding.dynamic)
                    if prepared is not None and prepared.binding is not None
                    else None
                ),
            )
        elif decision["backend"] == "triton" and mode in {"mps", "density_matrix"}:
            from .execution import run_native

            state = run_native(
                execution_ir,
                mode=mode,
                device=str(decision["device"]),
                dtype=getattr(torch, precision),
                bsz=batch_size,
            )
        elif decision["backend"] == "jax":
            from .executors.jax.statevector.local import (
                execute_local_jax,
            )

            state = execute_local_jax(
                execution_ir, device=str(decision["device"]), precision=precision
            )
            if mode == "density_matrix":
                state = state.unsqueeze(-1) * state.conj().unsqueeze(-2)
        else:
            from .executors.statevector.triton_local import execute_local_triton

            def eager_triton(program: CircuitIR) -> torch.Tensor:
                return execute_local_triton(
                    program,
                    device=str(decision["device"]),
                    precision=precision,
                    replay=(
                        prepared.triton_replay
                        if prepared is not None and not named_inputs_required
                        else None
                    ),
                )

            adaptive = (
                (prepared is not None or bound_program is not None)
                and mode == "statevector"
                and str(decision["device"]).partition(":")[0] == "cuda"
                and precision == "complex64"
                and decision["batch_size"] == 1
                and not decision["require_gradients"]
                and (
                    (
                        22 <= execution_ir.n_wires <= 27
                        and 32 <= len(execution_ir.instructions) <= 1200
                    )
                    or (
                        direct_values is not None
                        and not torch.is_grad_enabled()
                        and 1 <= execution_ir.n_wires <= 16
                        and 1 <= len(execution_ir.instructions) < 12
                    )
                )
            )
            state = None
            if direct_values is not None:
                assert prepared is not None and prepared.binding is not None
                if adaptive:
                    state = prepared.binding.named_replay(
                        execution_ir,
                        str(decision["device"]),
                        cast(int | None, decision["memory_limit_bytes"]),
                        direct_values,
                    )
                if state is None:
                    execution_ir = prepared.binding.bind(execution_ir, direct_values)
            if state is None and adaptive:
                from .executors.statevector.graphs.adaptive import run_adaptive

                state = run_adaptive(
                    execution_ir,
                    str(decision["device"]),
                    cast(int | None, decision["memory_limit_bytes"]),
                    eager_triton,
                )
            elif state is None:
                state = eager_triton(execution_ir)
        assert state is not None
        provider_metadata: dict[str, object] = {}
        if decision["backend"] == "triton":
            if str(decision["device"]).split(":", 1)[0] == "cuda":
                from flagquantum.simulation.kernels.provenance import (
                    triton_compiler_provenance,
                )

                distribution, _, _, _ = triton_compiler_provenance()
                provider_metadata["compiler_distribution"] = distribution or "unknown"
                provider_metadata["compiler_target"] = "cuda"
                if mode == "tensor_network":
                    engine = "triton_cuda_tensor_network"
                    provider_metadata.update(tn_metadata)
                elif mode == "mps":
                    engine = "triton_cuda_mps"
                elif mode == "density_matrix":
                    engine = "triton_cuda_density_matrix"
                else:
                    engine = "triton_cuda_statevector"
            else:
                from flagquantum.simulation.kernels.flagtree import require_flagos_tle

                provider_metadata["compiler_distribution"] = "flagtree"
                provider_metadata["compiler_target"] = require_flagos_tle(
                    str(decision["device"])
                )
                engine = "triton_tle_statevector"
        else:
            engine = (
                "jax_density_matrix" if mode == "density_matrix" else "jax_statevector"
            )
            from .executors.jax.statevector.local import require_jax_device

            selected = require_jax_device(str(decision["device"]))
            provider_metadata["jax_platform"] = str(selected.platform)
            provider_metadata["jax_device_id"] = int(selected.id)
        runtime = {
            "simulation_engine": engine,
            **provider_metadata,
            "backend": str(decision["backend"]),
            "device": str(state.device),
            "distribution_semantics": "single_device_fast_path",
            "scalability_claim_allowed": False,
        }
        if not requests and type(state) is torch.Tensor:
            from .results import _native_compatibility

            # A plain state has no measurements or native summary to adapt.
            return ExecutionResult(
                state=state,
                plan=execution_plan,
                runtime={"mode": mode, **runtime},
                compatibility=_native_compatibility(state),
            )
        result = _normalize_execution_output(
            state,
            execution_plan,
            source_ir=source_ir,
            requests=requests,
            mode=mode,
            stamp_local_engine=False,
        )
        return replace(result, runtime={**result.runtime, **runtime})
    targets = {
        "auto": "full_state",
        "state": "full_state",
        "expectation": "expectation",
        "samples": "samples",
        "amplitudes": "few_amplitudes",
    }
    selected_config = RuntimeConfig(
        backend=str(decision["backend"]),
        device=str(decision["device"]),
        complex_dtype=precision,
        real_dtype="float64" if precision == "complex128" else "float32",
        jax_enable_x64=precision == "complex128",
    )
    executor = _admitted_executor(str(decision["backend"]))
    if executor is not None:
        if noise_model is not None:
            raise CapabilityError(
                f"backend {decision['backend']!r} has no noise contract; execute "
                "the noisy plan with a backend that declares one"
            )
        return _execute_through_backend(
            executor,
            execution_plan,
            execution_ir,
            source_ir=source_ir,
            requests=requests,
            mode=mode,
            decision=decision,
            target=targets[str(decision["target"])],
            batch_size=batch_size,
            world_size=world_size,
            precision=precision,
            selected_config=selected_config,
        )
    try:
        execution_options: dict[str, object] = {}
        if mode == "noisy_mps":
            assert noisy_plan is not None and noisy_plan.trajectory is not None
            element_bytes = torch.empty(
                (), dtype=getattr(torch, precision)
            ).element_size()
            denominator = batch_size * source_ir.n_wires * 2 * element_bytes
            execution_options = {
                "trajectories": noisy_plan.trajectory.count,
                "seed": noisy_plan.trajectory.seed,
                "min_trajectories": noisy_plan.trajectory.min_count,
                "target_standard_error": noisy_plan.trajectory.target_standard_error,
                "cutoff": noisy_plan.error_budget.truncation_cutoff,
                "max_bond": max(
                    1,
                    isqrt(execution_plan.state_bytes // denominator),
                ),
            }
        if owned_input is not None:
            execution_options["_initial_state"] = owned_input
        if (
            prepared is not None
            and prepared.cache is not None
            and bound_program is None
        ):
            execution_options["_statevector_cache"] = prepared.cache
        output, returned_plan = run_native(
            execution_ir,
            noise_model=noise_model,
            mode=mode,
            return_plan=True,
            _execution_plan=execution_plan,
            bsz=batch_size,
            world_size=world_size,
            device=str(decision["device"]),
            dtype=getattr(torch, precision),
            config=selected_config,
            memory_limit_bytes=decision["memory_limit_bytes"],
            output_target=targets[str(decision["target"])],
            require_gradients=bool(decision["require_gradients"]),
            allow_approximate=bool(decision["allow_approximate"]),
            **execution_options,
        )
    except FlagQuantumError:
        raise
    except Exception as error:
        raise ExecutionError("planned execution failed") from error
    if returned_plan is not execution_plan:
        raise ExecutionPlanContractError(
            "identity_mismatch",
            "executor replaced the supplied plan instead of executing it",
        )
    return _normalize_execution_output(
        output,
        execution_plan,
        source_ir=source_ir,
        requests=requests,
        mode=mode,
        noise_model=noise_model,
    )


__all__ = (
    "execute_plan",
    "execution_plan_precision_requirements",
    "match_execution_plan_target_candidates",
)
