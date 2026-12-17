"""Authoritative Runtime planning and backend-selection entry points."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from importlib import import_module
from os import getenv
from typing import TYPE_CHECKING, Any

from flagquantum.compiler.lowering.select_lowering import (
    SELECT_REPORT,
    is_structured_select,
    lower_select_program,
    supports_dynamic_select,
)
from flagquantum.core.ir.circuit import CircuitIR, MeasurementNode

from ...compiler import compile as compile_program
from ...compiler import lower_noise_model as lower_noise_model
from ...compiler import schedule_layers as schedule_layers
from ...compiler.pipeline import _compile_python_targetless, _use_native_pipeline
from ...core.classical.control import (
    is_classical_control_instruction,
    validate_classical_control,
)
from ...core.ising import IsingBraidProgram
from ...errors import CapabilityError, ValidationError
from ..execution_plan import (
    CircuitAnalysis,
    EvolutionSemantics,
    ExecutionPlan,
    LayerPlan,
    MemoryPlan,
    NoiseErrorBudget,
    NoisyExecutionPlan,
    ParallelPlan,
    StateRepresentation,
    TrajectoryPlan,
)
from ._channels import carries_noise_channels
from .backend_selection import (
    BackendCost,
    BackendSelection,
    OutputTarget,
    interaction_width,
    select_backend_by_cost,
)
from .estimates import (
    _mps_storage_policy,
    estimate_density_bytes,
    estimate_mps_bytes,
    estimate_state_bytes,
    estimate_tensor_network_bytes,
    estimate_tensor_network_working_set_bytes,
)
from .execution_policy import (
    estimate_execution_state_bytes,
    normalize_execution_state_mode,
    recommend_execution_mode,
)
from .models import RuntimeSelectionPlan
from .plan_assembly import build_execution_plan, select_triton_cuda_program
from .tn_calibration import (
    TNWorkingSetCalibration,
    build_tn_working_set_calibration,
    load_tn_working_set_calibration,
)

if TYPE_CHECKING:
    from flagquantum.core.noise import NoiseModel

    from ...circuit import Circuit
    from ..options import ExecutionOptions
    from ..options_resolver import ResolvedExecutionOptions
    from .candidates import RuntimeCandidate
    from .noise_calibration import (
        NOISE_SELECTOR_CALIBRATION_SCHEMA,
        NoiseSelectorCalibration,
        NoiseSelectorCalibrationRecord,
        load_noise_selector_calibration,
    )
    from .noise_selection import (
        NoiseBackendCandidate,
        NoiseExecutionSelection,
        plan_noise_execution_selection,
    )


def analyze(ir: CircuitIR) -> CircuitAnalysis:
    """Analyze circuit structure without executing it."""

    gate_counts: dict[str, int] = {}
    wire_usage = [0] * ir.n_wires
    max_gate_width = 0
    two_qubit_gates = 0
    multi_qubit_gates = 0
    channel_count = 0

    for instruction in ir:
        gate_counts[instruction.name] = gate_counts.get(instruction.name, 0) + 1
        if instruction.metadata.get("is_channel"):
            channel_count += 1
        width = len(instruction.wires)
        max_gate_width = max(max_gate_width, width)
        if width == 2:
            two_qubit_gates += 1
        elif width > 2:
            multi_qubit_gates += 1
        for wire in instruction.wires:
            wire_usage[wire] += 1

    return CircuitAnalysis(
        n_wires=ir.n_wires,
        n_instructions=len(ir),
        depth=len(schedule_layers(ir)),
        gate_counts=gate_counts,
        wire_usage=tuple(wire_usage),
        max_gate_width=max_gate_width,
        two_qubit_gates=two_qubit_gates,
        multi_qubit_gates=multi_qubit_gates,
        channel_count=channel_count,
        has_noise=channel_count > 0,
    )


def build_noisy_execution_plan(
    execution_plan: ExecutionPlan,
    *,
    representation: StateRepresentation,
    evolution: EvolutionSemantics,
    trajectories: int | None = None,
    seed: int | None = None,
    min_trajectories: int = 1,
    target_standard_error: float | None = None,
    cutoff: float = 0.0,
    memory_limit_bytes: int | None = None,
    estimated_memory_bytes: int | None = None,
    noise_model_identity: str | None = None,
) -> NoisyExecutionPlan:
    """Project an execution plan into the noisy Runtime plan product."""

    trajectory = (
        TrajectoryPlan(
            count=trajectories,
            seed=seed,
            min_count=min_trajectories,
            target_standard_error=target_standard_error,
        )
        if evolution == "quantum_trajectory" and trajectories is not None
        else None
    )
    return NoisyExecutionPlan(
        representation=representation,
        evolution=evolution,
        trajectory=trajectory,
        parallel=ParallelPlan(world_size=execution_plan.world_size),
        error_budget=NoiseErrorBudget(
            sampling_error_enabled=evolution == "quantum_trajectory",
            truncation_cutoff=cutoff,
        ),
        memory=MemoryPlan(
            estimated_bytes=(
                execution_plan.state_bytes
                if estimated_memory_bytes is None
                else int(estimated_memory_bytes)
            ),
            limit_bytes=memory_limit_bytes,
        ),
        noise_model_identity=noise_model_identity,
    )


def plan_runtime_selection(
    circuit_or_ir: Any,
    *,
    bsz: int = 1,
    world_size: int = 1,
    local_world_size: int | None = None,
    node_count: int | None = None,
    complex_bytes: int = 8,
    memory_limit_bytes: int | None = None,
    noise_model: Any | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    prefer_jax: bool = False,
    prefer_distributed: bool | None = None,
    require_gradients: bool = True,
    require_deployment: bool = False,
    allow_approximate: bool = True,
    state_mode: str = "auto",
    max_intermediate_size: int | None = None,
    distributed_profile: str | None = None,
    jax_backward_backend: str = "auto",
    inspect_jax_devices: bool = False,
    assume_jax_devices_ready: bool = False,
    target: OutputTarget = "full_state",
    target_count: int = 1,
    tn_memory_calibration: TNWorkingSetCalibration | None = None,
    require_tn_memory_calibration: bool = False,
    accelerator_name: str | None = None,
) -> RuntimeSelectionPlan:
    """Explain how FlagQuantum should run one workload.

    This is an advisory product planner: it does not execute kernels, import JAX,
    initialize process groups, or turn rank-local acceleration into a scalability
    claim.  It gives UI, benchmarks, cloud deployment, and training code one
    shared place to ask "what should run, what is fast, and what is still
    blocked?"
    """

    from .candidates import (
        CandidateBuildContext,
        RuntimeCandidateBuilder,
    )
    from .metadata_projection import (
        _jax_mps_runtime_metadata_from_training_summary,
        _jax_statevector_runtime_metadata_from_training_summary,
    )
    from .providers import (
        add_distributed_candidates,
        add_local_state_candidates,
        add_mps_candidates,
        add_tensor_network_candidates,
    )
    from .selection_context import build_runtime_selection_context
    from .selection_result import finalize_runtime_selection
    from .training_preflight import collect_distributed_training_preflight

    ir = circuit_or_ir.to_ir() if hasattr(circuit_or_ir, "to_ir") else circuit_or_ir
    analysis = analyze(ir)
    cost_selection = select_backend_by_cost(
        ir,
        target=target,
        require_gradients=require_gradients,
        world_size=world_size,
        bsz=bsz,
        complex_bytes=complex_bytes,
        memory_limit_bytes=memory_limit_bytes,
        max_bond=max_bond,
        allow_approximate=allow_approximate,
        requested_backend=state_mode,
        target_count=target_count,
        tn_memory_calibration=tn_memory_calibration,
        require_tn_memory_calibration=require_tn_memory_calibration,
        accelerator_name=accelerator_name,
    )
    tn_cost = next(
        item for item in cost_selection.candidates if item.backend == "tensor_network"
    )
    selection = build_runtime_selection_context(
        analysis,
        bsz=bsz,
        world_size=world_size,
        local_world_size=local_world_size,
        node_count=node_count,
        complex_bytes=complex_bytes,
        max_bond=max_bond,
        max_intermediate_size=(
            max_intermediate_size
            if max_intermediate_size is not None
            else (tn_cost.estimated_memory_bytes if target != "full_state" else None)
        ),
        state_mode=state_mode,
        prefer_jax=prefer_jax,
        prefer_distributed=prefer_distributed,
        require_gradients=require_gradients,
        require_deployment=require_deployment,
        contraction_width=cost_selection.interaction_width_proxy,
        target_count=(
            target_count if target in {"few_amplitudes", "local_observables"} else 1
        ),
    )
    world_size = selection.world_size
    local_world_size = selection.local_world_size
    node_count = selection.node_count
    prefer_distributed = selection.prefer_distributed
    dense_bytes = selection.dense_bytes
    density_bytes = selection.density_bytes
    mps_bytes = selection.mps_bytes
    tn_peak = selection.tensor_network_peak_bytes

    candidates: list[RuntimeCandidate] = []

    builder = RuntimeCandidateBuilder(
        CandidateBuildContext(
            analysis=analysis,
            candidates=candidates,
            require_gradients=require_gradients,
            require_deployment=require_deployment,
            memory_limit_bytes=memory_limit_bytes,
            density_bytes=density_bytes,
            mps_bytes=mps_bytes,
            tensor_network_peak_bytes=tn_peak,
            dense_bytes=dense_bytes,
            world_size=world_size,
            local_world_size=local_world_size,
            node_count=node_count,
            complex_bytes=complex_bytes,
            prefer_jax=prefer_jax,
            prefer_distributed=prefer_distributed,
            requested_state_mode=selection.requested_state_mode,
            statevector_metadata_projector=_jax_statevector_runtime_metadata_from_training_summary,
            mps_metadata_projector=_jax_mps_runtime_metadata_from_training_summary,
        )
    )
    noisy_warning = add_local_state_candidates(
        builder,
        analysis=analysis,
        world_size=world_size,
        dense_bytes=dense_bytes,
        density_bytes=density_bytes,
        require_gradients=require_gradients,
        noise_model_present=noise_model is not None,
    )
    mps_warnings = add_mps_candidates(
        builder,
        analysis=analysis,
        world_size=world_size,
        mps_bytes=mps_bytes,
        require_gradients=require_gradients,
        max_bond=max_bond,
        cutoff=cutoff,
        allow_approximate=allow_approximate,
        memory_limit_bytes=memory_limit_bytes,
        prefer_jax=prefer_jax,
        noisy_warning=noisy_warning,
    )
    add_tensor_network_candidates(
        builder,
        world_size=world_size,
        peak_bytes=tn_peak,
        require_gradients=require_gradients,
        prefer_jax=prefer_jax,
        noisy_warning=noisy_warning,
    )

    if world_size > 1 or prefer_distributed:
        training_preflight = collect_distributed_training_preflight(
            ir,
            enabled=require_gradients,
            world_size=world_size,
            local_world_size=local_world_size,
            bsz=bsz,
            complex_bytes=complex_bytes,
            max_bond=max_bond,
            cutoff=cutoff,
            backward_backend=jax_backward_backend,
            distributed_profile=distributed_profile,
            inspect_devices=inspect_jax_devices,
            assume_devices_ready=assume_jax_devices_ready,
        )
        add_distributed_candidates(
            builder,
            world_size=world_size,
            sharded_dense_bytes=selection.sharded_dense_bytes,
            mps_bytes=mps_bytes,
            tensor_network_peak_bytes=tn_peak,
            require_gradients=require_gradients,
            prefer_jax=prefer_jax,
            mps_warnings=mps_warnings,
            statevector_summary=training_preflight.statevector_summary,
            statevector_blockers=training_preflight.statevector_blockers,
            statevector_claim_allowed=training_preflight.statevector_claim_allowed,
            mps_summary=training_preflight.mps_summary,
            mps_blockers=training_preflight.mps_blockers,
        )

    cost_summary = cost_selection.summary()
    candidates = [
        replace(
            candidate,
            score=(
                candidate.score + 120
                if candidate.state_mode == cost_selection.selected_backend
                else candidate.score
            ),
            reasons=(
                (*candidate.reasons, "selected_by_output_and_structure_cost_model")
                if candidate.state_mode == cost_selection.selected_backend
                else candidate.reasons
            ),
            warnings=(
                (*candidate.warnings, *cost_selection.warnings)
                if candidate.state_mode == cost_selection.selected_backend
                else candidate.warnings
            ),
            metadata={
                **dict(candidate.metadata or {}),
                "backend_cost_selection": cost_summary,
            },
        )
        for candidate in candidates
    ]

    return finalize_runtime_selection(
        analysis=analysis,
        candidates=candidates,
        objective=selection.objective,
        prefer_distributed=prefer_distributed,
        world_size=world_size,
        local_world_size=local_world_size,
        node_count=node_count,
    )


def select_execution_mode(
    circuit_or_ir: Any,
    *,
    bsz: int = 1,
    world_size: int = 1,
    complex_bytes: int = 8,
    memory_limit_bytes: int | None = None,
    noise_model: Any | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    trajectories: int | None = None,
    trajectory_batch_size: int = 32,
    target: OutputTarget = "full_state",
    require_gradients: bool = False,
    allow_approximate: bool = True,
    target_count: int = 1,
    noise_performance_calibration: Any | None = None,
    min_trajectories: int = 1,
    target_standard_error: float | None = None,
    pilot_variance: float | None = None,
    pilot_trajectories: int | None = None,
    pilot_confidence_level: float | None = None,
    pilot_observable_count: int = 1,
) -> str:
    """Choose the native execution mode for automatic dispatch."""

    ir = circuit_or_ir.to_ir() if hasattr(circuit_or_ir, "to_ir") else circuit_or_ir
    if noise_model is not None or carries_noise_channels(ir):
        from .noise_selection import plan_noise_execution_selection

        return plan_noise_execution_selection(
            ir,
            noise_model,
            bsz=bsz,
            world_size=world_size,
            complex_bytes=complex_bytes,
            memory_limit_bytes=memory_limit_bytes,
            trajectories=trajectories,
            trajectory_batch_size=trajectory_batch_size,
            max_bond=max_bond,
            cutoff=cutoff,
            allow_approximate=allow_approximate,
            calibration=noise_performance_calibration,
            min_trajectories=min_trajectories,
            target_standard_error=target_standard_error,
            pilot_variance=pilot_variance,
            pilot_trajectories=pilot_trajectories,
            pilot_confidence_level=pilot_confidence_level,
            pilot_observable_count=pilot_observable_count,
        ).selected_mode
    selection = select_backend_by_cost(
        ir,
        target=target,
        require_gradients=require_gradients,
        world_size=world_size,
        bsz=bsz,
        complex_bytes=complex_bytes,
        memory_limit_bytes=memory_limit_bytes,
        max_bond=max_bond,
        allow_approximate=allow_approximate,
        target_count=target_count,
    )
    selected = selection.selected_backend
    if int(world_size) > 1:
        if selected == "statevector":
            return "distributed_statevector"
        if selected == "mps":
            return "distributed_mps"
        if selected == "tensor_network":
            return "distributed_tensor_network"
    return selected


def plan_advanced(
    circuit_or_ir: Any,
    *,
    bsz: int = 1,
    world_size: int = 1,
    complex_bytes: int = 8,
    memory_limit_bytes: int | None = None,
    state_mode: str = "auto",
    noise_model: Any | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    trajectories: int | None = None,
    target: OutputTarget = "full_state",
    require_gradients: bool = False,
    allow_approximate: bool = True,
    target_count: int = 1,
    coupling_map: Any | None = None,
    routing_strategy: str = "restore_after_each_gate",
    optimize: bool = True,
    config: Any | None = None,
) -> ExecutionPlan:
    """Build an expert execution plan with backend-specific controls.

    This function is intentionally outside the Stable Core. Normal callers
    should use :func:`plan` with an ``ExecutionOptions`` object.
    """

    ir = circuit_or_ir.to_ir() if hasattr(circuit_or_ir, "to_ir") else circuit_or_ir
    from ...core.runtime_config import get_runtime_config

    selected_config = config or get_runtime_config()
    if (
        optimize
        and coupling_map is None
        and selected_config.backend == "triton"
        and selected_config.device.partition(":")[0] == "cuda"
        and getenv("FQ_RUST_STATIC_PIPELINE") is None
        and _use_native_pipeline()
    ):
        ir = select_triton_cuda_program(
            ir,
            compile_python=lambda source: _compile_python_targetless(
                source, config=selected_config
            ),
            compile_rust=lambda source: compile_program(source, config=selected_config),
            gradients=require_gradients,
        )
    else:
        ir = compile_program(
            ir,
            coupling_map=coupling_map,
            routing_strategy=routing_strategy,
            optimize=optimize,
            config=selected_config,
        )
    if noise_model is not None:
        ir = lower_noise_model(ir, noise_model)
    analysis = analyze(ir)
    auto_selected_mode = None
    if state_mode == "auto":
        auto_selected_mode = select_execution_mode(
            circuit_or_ir,
            bsz=bsz,
            world_size=world_size,
            complex_bytes=complex_bytes,
            memory_limit_bytes=memory_limit_bytes,
            noise_model=noise_model,
            max_bond=max_bond,
            cutoff=cutoff,
            trajectories=trajectories,
            target=target,
            require_gradients=require_gradients,
            allow_approximate=allow_approximate,
            target_count=target_count,
        )
    state_mode = normalize_execution_state_mode(
        state_mode,
        auto_selected_mode=auto_selected_mode,
    )
    if state_mode == "stabilizer":
        _require_stabilizer_representation(bsz, world_size, require_gradients)
    state_bytes = estimate_execution_state_bytes(
        state_mode,
        n_qubits=ir.n_wires,
        bsz=bsz,
        complex_bytes=complex_bytes,
        max_bond=max_bond,
        contraction_width=(
            interaction_width(ir) if state_mode == "tensor_network" else None
        ),
        target_count=(
            target_count if target in {"few_amplitudes", "local_observables"} else 1
        ),
        require_gradients=require_gradients,
    )
    recommended_mode = recommend_execution_mode(
        state_mode,
        world_size=world_size,
        has_noise=analysis.has_noise,
        state_bytes=state_bytes,
        memory_limit_bytes=memory_limit_bytes,
    )

    return build_execution_plan(
        ir=ir,
        analysis=analysis,
        state_bytes=state_bytes,
        recommended_mode=recommended_mode,
        world_size=world_size,
        state_mode=state_mode,
        runtime_config=selected_config.to_manifest(),
    )


def _require_executable_backend(
    name: str,
    *,
    mode: str,
    world_size: int,
    require_gradients: bool,
) -> None:
    """Fail closed unless the requested backend can actually execute the plan.

    A backend the framework does not own is executable only after an extension
    admitted it into the capability registry. A registered but unadmitted record
    is a declaration, so it is rejected here rather than at execution time.
    """

    from ..backend_registry import (
        BUILTIN_BACKEND_NAMES,
        get_backend_capabilities,
        resolve_backend_executor,
    )

    key = name.lower()
    if key in BUILTIN_BACKEND_NAMES:
        return
    try:
        declared = get_backend_capabilities(name)
    except KeyError as exc:
        raise CapabilityError(
            f"stable fq.run backend {name!r} is not available; admit it from an "
            "extension with flagquantum.ecosystem.extensions.admit_backend_extension, "
            "or use fq.Module for JAX kernels or the owning Runtime or Simulation "
            "expert interface for backend-native execution"
        ) from exc
    if resolve_backend_executor(name) is None:
        raise CapabilityError(
            f"stable fq.run backend {declared.name!r} is declared but has no "
            "execution route; it was not admitted by an extension"
        )
    blockers = declared.admission_blockers(
        mode=mode, world_size=world_size, require_gradients=require_gradients
    )
    if blockers:
        raise CapabilityError(
            f"stable fq.run backend {declared.name!r} cannot serve this plan: "
            + "; ".join(blockers)
        )


def _require_stabilizer_request(
    resolved: Any,
    source_ir: CircuitIR,
    *,
    has_noise: bool,
    noise_model: Any | None,
) -> None:
    """Refuse a stabilizer request the option vocabulary cannot express.

    These are the refusals that need the requested options rather than the plan:
    the output target, the measurement kinds, the presence of a shot count, and
    the device. The representation's own structural limits -- one circuit per
    tableau, no gradient, one device -- are checked in ``plan_advanced``, which
    owns those fields for every caller.

    The measurement kinds this route serves are read from the engine rather than
    restated here. The engine owns the representation, so it owns which requests
    a request against that representation is; a list kept in the planner would be
    a second answer to a question the engine already answers, and the executor
    reads the same one.

    A noisy program is admitted for sampling only. The engine gathers a noisy
    circuit's statistics by drawing frames shot by shot, so there is no exact
    Pauli value to report, and returning the noiseless expansion's value instead
    would be a different circuit's answer. The census of which programs that
    route can execute comes from the engine's own survey of the program the
    executor will receive, which for a caller-supplied model means the lowered
    program; the survey is a classification and runs nothing, so asking it here
    costs no execution and moves the refusal ahead of a published plan.
    """

    from ...simulation.stabilizer import (
        STABILIZER_MEASUREMENT_KINDS,
        STABILIZER_SAMPLING_KINDS,
        require_clifford_program,
        survey_stabilizer_program,
    )

    if resolved.target in {"state", "amplitudes"}:
        raise CapabilityError(
            "mode='stabilizer' returns measurement outcomes and exact Pauli "
            f"expectations rather than a state; target={resolved.target!r} has no "
            "stabilizer route"
        )
    unsupported = sorted(
        {node.kind for node in source_ir.measurements} - STABILIZER_MEASUREMENT_KINDS
    )
    if unsupported:
        raise CapabilityError(
            "mode='stabilizer' samples measurement outcomes and reads exact Pauli "
            f"expectations; it cannot serve measurement kind(s) "
            f"{', '.join(unsupported)}"
        )
    if not source_ir.measurements and resolved.shots is None:
        raise ValidationError(
            "mode='stabilizer' requires an expectation or sampling measurement in "
            "the program, or a shot count; it returns measurement outcomes and "
            "exact Pauli expectations rather than a state"
        )
    requested_device = str(resolved.device)
    if requested_device not in {"auto", "cpu"}:
        raise CapabilityError(
            f"mode='stabilizer' runs on cpu only and cannot use device="
            f"{requested_device!r}; it does not fall back silently"
        )
    if not has_noise:
        require_clifford_program(source_ir)
        return
    unsupported = sorted(
        {
            node.kind
            for node in source_ir.measurements
            if node.kind not in STABILIZER_SAMPLING_KINDS
        }
    )
    if unsupported:
        raise CapabilityError(
            "mode='stabilizer' draws the frames a noisy program samples, so it has "
            "no exact value for one; it cannot serve measurement kind(s) "
            f"{', '.join(unsupported)} on a program that carries noise. Request "
            "outcomes with outputs=fq.samples() or fq.counts() and a shot count"
        )
    classified = (
        source_ir if noise_model is None else lower_noise_model(source_ir, noise_model)
    )
    survey = survey_stabilizer_program(classified)
    if survey.blockers:
        raise CapabilityError(
            "mode='stabilizer' executes a noisy program as Pauli frames over a "
            f"Clifford circuit, and this one is outside that set: "
            f"{'; '.join(survey.blockers)}"
        )


def _require_stabilizer_representation(
    bsz: int,
    world_size: int,
    require_gradients: bool,
) -> None:
    """Refuse a stabilizer plan whose own fields contradict the representation.

    Every caller that builds a stabilizer plan reaches this, including the expert
    planner and a bare ``run_native``, because these three fields are already
    fixed by the time a plan exists: a tableau holds one circuit, carries no
    differentiable state, and has no layout to partition. Accepting any of them
    would record a batch, a gradient, or a rank count that the engine that
    actually ran never produced.
    """

    if bsz != 1:
        raise CapabilityError(
            "state_mode='stabilizer' holds one Clifford tableau per run, so bsz "
            f"must be 1, got {bsz}"
        )
    if require_gradients:
        raise CapabilityError(
            "state_mode='stabilizer' produces discrete samples and has no "
            "gradient route; request gradients from 'statevector', 'mps', or "
            "'tensor_network'"
        )
    if world_size > 1:
        raise CapabilityError(
            "state_mode='stabilizer' is a single-device representation and "
            f"cannot be partitioned across world_size={world_size}; the tableau "
            "has no sharded layout"
        )


def _validated_plan_program(
    program: Circuit | CircuitIR,
    *,
    measurements: Sequence[MeasurementNode] | None,
    noise_model: NoiseModel | None,
) -> CircuitIR:
    construction = getattr(program, "circuit_param", {})
    if isinstance(construction, Mapping) and construction.get("inputs") is not None:
        # Plans cannot preserve live tensors; refuse before lossy IR conversion.
        raise CapabilityError(
            "execution planning does not support custom initial states because "
            "ExecutionPlan v1 does not serialize them; use Circuit.state() for "
            "local statevector execution, or express state preparation as gates"
        )
    source_ir = program.to_ir() if hasattr(program, "to_ir") else program
    if not isinstance(source_ir, CircuitIR):
        raise TypeError("program must be a Circuit or CircuitIR")
    is_dynamic = any(
        is_classical_control_instruction(instruction)
        for instruction in source_ir.instructions
    )
    if measurements is not None:
        if source_ir.measurements:
            raise ValidationError(
                "measurements cannot be supplied when the program already contains "
                "measurement requests"
            )
        if any(not isinstance(request, MeasurementNode) for request in measurements):
            raise TypeError("measurements must contain MeasurementNode instances")
        requests = tuple(measurements)
        if is_dynamic:
            from ..dynamic._final_outputs import mark_dynamic_final_outputs

            requests = mark_dynamic_final_outputs(source_ir, requests)
        source_ir = replace(source_ir, measurements=requests)
    if noise_model is not None:
        from flagquantum.core.noise import NoiseModel

        if not isinstance(noise_model, NoiseModel):
            raise TypeError(
                "noise_model must be a flagquantum.core.noise.NoiseModel or None"
            )
    return source_ir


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


def plan(
    program: Circuit | CircuitIR | IsingBraidProgram,
    *,
    options: ExecutionOptions | None = None,
    measurements: Sequence[MeasurementNode] | None = None,
    noise_model: NoiseModel | None = None,
) -> ExecutionPlan:
    """Build an execution plan from the stable, backend-neutral options.

    Examples:
        Inspect the selected execution mode before running a circuit:

        >>> import flagquantum as fq
        >>> plan = fq.plan(fq.Circuit(2).h(0).cx(0, 1))
        >>> plan.state_mode
        'statevector'
    """

    from ..distributed.backend_policy import (
        resolve_distributed_backend_policy,
    )
    from ..options import ExecutionOptions
    from ..options_resolver import (
        circuit_execution_constraints,
        resolve_execution_options,
    )

    if isinstance(program, IsingBraidProgram):
        if measurements is not None or noise_model is not None:
            raise CapabilityError(
                "native Ising planning accepts matrix outputs through fq.plan"
            )
        from .._ising_plan import plan_ising

        return plan_ising(program, options=options)

    if options is not None and not isinstance(options, ExecutionOptions):
        raise TypeError("options must be an ExecutionOptions or None")
    source_ir = _validated_plan_program(
        program,
        measurements=measurements,
        noise_model=noise_model,
    )
    is_dynamic = any(
        is_classical_control_instruction(instruction)
        for instruction in source_ir.instructions
    )
    if is_dynamic and options is not None and options.batch_size is not None:
        raise ValidationError(
            "dynamic planning takes batch size from DynamicCircuit; "
            "ExecutionOptions.batch_size must be None"
        )
    if is_dynamic and options is not None and options.precision is not None:
        raise ValidationError(
            "dynamic planning takes precision from DynamicCircuit; "
            "ExecutionOptions.precision must be None"
        )
    if is_dynamic:
        from ..dynamic._final_outputs import resolve_dynamic_final_output_options

        options = resolve_dynamic_final_output_options(source_ir, options)
    runtime_config = getattr(program, "runtime_config", None)
    resolved = resolve_execution_options(
        options,
        program_constraints=circuit_execution_constraints(program),
        runtime_config=runtime_config,
    )
    world_size = resolve_distributed_backend_policy().effective_world_size
    if (
        not is_dynamic
        and not source_ir.measurements
        and not source_ir.observables
        and resolved.shots is not None
        and resolved.target in {"auto", "samples"}
        and resolved.method == "auto"
        and resolved.backend in {"auto", "pytorch"}
        and str(resolved.device).split(":", 1)[0] in {"auto", "cpu"}
        and resolved.batch_size == 1
        and options is not None
        and options.precision is None
        and options.batch_size is None
        and world_size == 1
        and noise_model is None
        and not carries_noise_channels(source_ir)
        and not resolved.require_gradients
        and not _requires_dynamic_gradients(program, source_ir)
        and not resolved.allow_approximate
        and not resolved.allow_backend_fallback
        and any(map(supports_dynamic_select, source_ir.instructions))
    ):
        candidate = lower_select_program(source_ir, "dynamic_unary_iteration")
        if any(is_classical_control_instruction(op) for op in candidate.instructions):
            source_ir = candidate
            is_dynamic = True
    if is_dynamic:
        from ..dynamic._final_outputs import validate_dynamic_final_outputs

        validate_dynamic_final_outputs(
            source_ir, shots=resolved.shots, batch_size=resolved.batch_size
        )
        _validate_dynamic_plan_request(
            program,
            source_ir,
            resolved=resolved,
            noise_model=noise_model,
            world_size=world_size,
        )
    from ..simulation_routes import validate_simulation_route

    validate_simulation_route(
        resolved.backend,
        resolved.device,
        program=source_ir,
        options=resolved,
        world_size=world_size,
        has_noise=noise_model is not None,
    )
    if resolved.backend in {"jax", "triton"}:
        resolved = replace(resolved, method="statevector")
    if resolved.backend == "auto":
        backend_name = "pytorch"
    else:
        backend_name = resolved.backend
    if backend_name not in {"jax", "triton"}:
        _require_executable_backend(
            backend_name,
            mode=resolved.method,
            world_size=world_size,
            require_gradients=bool(resolved.require_gradients),
        )
    # The model is one of two ways channel instructions reach the program; the
    # other is a channel the caller wrote with `Circuit`. Everything below is a
    # statement about the instructions, so it reads the program rather than the
    # argument, and an inline channel gets the same route an equivalent model
    # would. Reading only the argument left `mode="auto"` with an inline channel
    # on a plain MPS representation, which returned the noiseless number.
    has_noise = noise_model is not None or carries_noise_channels(source_ir)
    # The stabilizer route names its own obstacles -- a channel is not a Clifford
    # operation, and a noisy program has frames rather than an exact value -- and
    # those are different questions from the representation rule below, so the
    # engine-backed check runs first and this rule answers for the rest. The
    # answer is computed once above and both rules read it.
    if resolved.method == "stabilizer":
        _require_stabilizer_request(
            resolved,
            source_ir,
            has_noise=has_noise,
            noise_model=noise_model,
        )
    if has_noise and resolved.method not in {"auto", "density_matrix", "stabilizer"}:
        # The channel's Kraus operators are not a unitary, so a representation that
        # holds amplitudes cannot execute them. Refusing here is what keeps
        # `mode="mps"` from returning the noiseless number instead of a failure.
        # The stabilizer representation holds no amplitudes and samples the frames
        # instead, so it is named here as the second route a channel has.
        raise ValidationError(
            "stable noisy execution supports mode='auto', mode='density_matrix', or "
            "mode='stabilizer'"
        )
    from ...core.runtime_config import get_runtime_config

    selected_config = runtime_config or get_runtime_config()
    selected_config = selected_config.with_overrides(
        backend=resolved.backend,
        device=resolved.device,
        complex_dtype=resolved.precision,
    )
    targets: dict[str, OutputTarget] = {
        "auto": "full_state",
        "state": "full_state",
        "expectation": "expectation",
        "samples": "samples",
        "amplitudes": "few_amplitudes",
    }
    measurements = tuple(source_ir.measurements)
    if (
        not is_dynamic
        and not measurements
        and (resolved.target == "samples" or resolved.shots is not None)
    ):
        if resolved.shots is None:
            raise ValidationError("target='samples' requires shots")
        measurements = (
            MeasurementNode(
                "sample",
                tuple(range(source_ir.n_wires)),
                shots=resolved.shots,
                metadata={} if resolved.seed is None else {"seed": resolved.seed},
            ),
        )
        source_ir = replace(source_ir, measurements=measurements)
    if not measurements and resolved.target in {"expectation", "amplitudes"}:
        raise CapabilityError(
            f"target={resolved.target!r} requires a measurement embedded in the program"
        )
    stable_trajectory_count = 32
    complex_bytes = 16 if resolved.precision == "complex128" else 8
    stable_mps_max_bond, basis_mps = _mps_storage_policy(
        source_ir,
        resolved,
        has_noise,
        is_dynamic,
        world_size,
        zero_initial_state=isinstance(program, CircuitIR),
        complex_bytes=complex_bytes,
        trajectory_count=stable_trajectory_count,
    )
    internal_plan = plan_advanced(
        source_ir,
        bsz=resolved.batch_size,
        world_size=world_size,
        complex_bytes=complex_bytes,
        memory_limit_bytes=resolved.memory_limit_bytes,
        state_mode="statevector" if is_dynamic else resolved.method,
        noise_model=noise_model,
        max_bond=stable_mps_max_bond,
        target="samples" if is_dynamic else targets[resolved.target],
        require_gradients=resolved.require_gradients,
        allow_approximate=resolved.allow_approximate,
        config=selected_config,
        # Retain the proved vocabulary: floating Euler replacements can create
        # tiny intermediate superpositions and invalidate the rank-one bound.
        optimize=not (is_dynamic or basis_mps),
    )
    if has_noise:
        noisy_mps = internal_plan.state_mode == "mps"
        # A tableau is neither an amplitude representation nor a bond-limited one:
        # it carries the error exactly as a Pauli frame per drawing, which is what
        # the engine calls it, so the plan names the representation that actually
        # ran instead of the density-matrix default.
        noisy_stabilizer = internal_plan.state_mode == "stabilizer"
        internal_plan = replace(
            internal_plan,
            noisy_execution_plan=build_noisy_execution_plan(
                internal_plan,
                representation=(
                    "stabilizer"
                    if noisy_stabilizer
                    else ("mps" if noisy_mps else "density_matrix")
                ),
                evolution=("quantum_trajectory" if noisy_mps else "exact_channel"),
                trajectories=stable_trajectory_count if noisy_mps else None,
                seed=resolved.seed,
                memory_limit_bytes=resolved.memory_limit_bytes,
                estimated_memory_bytes=(
                    internal_plan.state_bytes * stable_trajectory_count
                    if noisy_mps
                    else internal_plan.state_bytes
                ),
                # A caller who passed a model gets that model's identity. An
                # inline channel has no model, and the program digest is the
                # honest identity for it: it is what already names the channels.
                noise_model_identity=(
                    noise_model.identity
                    if noise_model is not None
                    else source_ir.content_hash
                ),
            ),
        )
    from ..execution_plan_contract import attach_execution_contract

    if SELECT_REPORT not in source_ir.metadata and any(
        map(is_structured_select, source_ir.instructions)
    ):
        reported = {
            "logical_qubits": source_ir.n_wires,
            "workspace_qubits": 0,
            "operations": [
                {"instruction_index": index, "path": "dense", "workspace_qubits": 0}
                for index, instruction in enumerate(source_ir.instructions)
                if is_structured_select(instruction)
            ],
        }
        source_ir = replace(
            source_ir, metadata={**source_ir.metadata, SELECT_REPORT: reported}
        )
    return attach_execution_contract(
        internal_plan,
        program=source_ir,
        requested_options=options or ExecutionOptions(),
        resolved_options=resolved,
        noise_model=noise_model,
        preserve_program_instructions=has_noise or is_dynamic,
    )


def plan_for_backend(
    circuit_or_ir: Any,
    *,
    backend: str | None = None,
    device: str | None = "auto",
    dtype: str | None = None,
    mode: str = "auto",
    **options: Any,
) -> ExecutionPlan:
    """Build an execution plan after normalizing backend policy."""

    from ..configuration import backend_execution_options

    backend_options = backend_execution_options(
        mode=mode,
        backend=backend,
        device=device,
        dtype=dtype,
        world_size=int(options.get("world_size", options.get("world_sz", 1))),
    )
    normalized_mode = "distributed_statevector" if mode == "distributed" else mode
    state_mode = (
        normalized_mode
        if normalized_mode
        in {
            "statevector",
            "density_matrix",
            "mps",
            "adaptive_mps",
            "distributed_mps",
            "tensor_network",
            "distributed_tensor_network",
            "tn",
        }
        else "auto"
    )
    complex_bytes = (
        16 if str(backend_options["complex_dtype"]).endswith("complex128") else 8
    )
    return plan_advanced(
        circuit_or_ir,
        state_mode=state_mode,
        complex_bytes=complex_bytes,
        world_size=backend_options["world_size"],
        **options,
    )


_LAZY_EXPORTS = {
    "RuntimeCandidate": "candidates",
    "NOISE_SELECTOR_CALIBRATION_SCHEMA": "noise_calibration",
    "NoiseSelectorCalibration": "noise_calibration",
    "NoiseSelectorCalibrationRecord": "noise_calibration",
    "load_noise_selector_calibration": "noise_calibration",
    "NoiseBackendCandidate": "noise_selection",
    "NoiseExecutionSelection": "noise_selection",
    "plan_noise_execution_selection": "noise_selection",
}


def __getattr__(name: str) -> Any:
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS.keys())


__all__ = [
    "BackendCost",
    "BackendSelection",
    "NOISE_SELECTOR_CALIBRATION_SCHEMA",
    "LayerPlan",
    "CircuitAnalysis",
    "ExecutionPlan",
    "NoiseBackendCandidate",
    "NoiseExecutionSelection",
    "NoiseSelectorCalibration",
    "NoiseSelectorCalibrationRecord",
    "OutputTarget",
    "RuntimeCandidate",
    "RuntimeSelectionPlan",
    "analyze",
    "build_execution_plan",
    "build_noisy_execution_plan",
    "build_tn_working_set_calibration",
    "carries_noise_channels",
    "estimate_density_bytes",
    "estimate_mps_bytes",
    "estimate_tensor_network_bytes",
    "estimate_tensor_network_working_set_bytes",
    "estimate_stabilizer_bytes",
    "estimate_state_bytes",
    "interaction_width",
    "load_noise_selector_calibration",
    "load_tn_working_set_calibration",
    "plan",
    "plan_advanced",
    "plan_for_backend",
    "plan_noise_execution_selection",
    "plan_runtime_selection",
    "select_backend_by_cost",
    "select_execution_mode",
]
