"""Versioned identity, serialization, and preflight for executable plans."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import torch

from flagquantum.core.ir.circuit import (
    IR_VERSION,
    CircuitIR,
    IRSerializationError,
    MeasurementNode,
    _measurement_from_dict,
)

from ..core.classical.control import is_classical_control_instruction
from ..core.contracts import (
    CapabilityContract,
    EstimatedResources,
    RequestedExecution,
    RuntimePlanContract,
)
from ..errors import PlanningError
from ..version import __version__

if TYPE_CHECKING:
    from ..core.ir.program.model import ProgramRecord
    from ..simulation.statevector._plan_cache import _StatevectorPlanCache
    from ._runtime_inputs import _BindingTemplate
    from .execution_plan import ExecutionPlan, LayerPlan
    from .executors.statevector.triton_local import _PreparedTritonReplay
    from .options import ExecutionOptions
    from .options_resolver import ResolvedExecutionOptions

EXECUTION_PLAN_SCHEMA = "flagquantum.execution_plan"
EXECUTION_PLAN_VERSION = "1.0"
NOISE_EXTENSION_NAMESPACE = "flagquantum.noise"
NOISE_EXTENSION_KIND = "noise_model"
NOISE_EXTENSION_VERSION = "1.0"
_COMPILER_PIPELINE = "flagquantum.compiler.stable.v1"
_FINGERPRINT_NAMES = ("program", "options", "environment", "compiler")
_IMMUTABLE_GATE_PARAMETERS = (int, float, complex, bool, str, type(None))
_DECISION_FIELDS = {
    "method",
    "backend",
    "device",
    "target",
    "batch_size",
    "precision",
    "world_size",
    "state_bytes",
    "recommended_mode",
    "require_gradients",
    "allow_approximate",
    "allow_backend_fallback",
    "memory_limit_bytes",
}
_TOP_LEVEL_FIELDS = {
    "schema",
    "version",
    "identity",
    "program",
    "requested_options",
    "resolved_options",
    "fingerprints",
    "environment_requirements",
    "decision",
    "extensions",
}


class ExecutionPlanContractError(PlanningError):
    """Internal typed failure carrying the Proposal 003 reason code."""

    def __init__(self, reason_code: str, message: str):
        super().__init__(f"{reason_code}: {message}")
        self.reason_code = reason_code


@dataclass(frozen=True)
class _LocalStatevectorExecution:
    seal: str | None
    layers: tuple[LayerPlan, ...]
    compiler: Mapping[str, str]
    payload: Mapping[str, Any]
    requests: tuple[MeasurementNode, ...]
    program: CircuitIR
    cache: _StatevectorPlanCache | None
    triton_replay: dict[torch.device, _PreparedTritonReplay | None] | None = None
    triton_route_admitted: bool = False
    binding: _BindingTemplate | None = None


def canonical_json(payload: object, *, indent: int | None = None) -> str:
    """Serialize a contract payload deterministically."""

    return json.dumps(
        payload,
        ensure_ascii=True,
        indent=indent,
        separators=(",", ":") if indent is None else None,
        sort_keys=True,
    )


def canonical_hash(payload: object) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def build_layer_plans(
    ir: CircuitIR, *, copy_instructions: bool = False
) -> tuple[LayerPlan, ...]:
    """Rebuild the immutable layer description carried by a plan product."""

    from .execution_plan import LayerPlan
    from .planner import schedule_layers

    return tuple(
        LayerPlan(
            index=index,
            instructions=(
                tuple(replace(instruction) for instruction in layer)
                if copy_instructions
                else tuple(layer)
            ),
            wires=tuple(
                sorted({wire for instruction in layer for wire in instruction.wires})
            ),
        )
        for index, layer in enumerate(schedule_layers(ir))
    )


def execution_plan_contract(plan: ExecutionPlan) -> RuntimePlanContract:
    """Return the existing lossy audit projection of an execution plan."""

    config = dict(plan.runtime_config or {})
    requested = RequestedExecution(
        mode=plan.state_mode,
        backend=str(config.get("backend", "pytorch")),
        device=str(config.get("device", "cpu")),
        dtype=str(config.get("complex_dtype", "complex64")),
        world_size=plan.world_size,
    )
    if plan.analysis is None:
        from ._ising_plan import braid_depth

        depth = braid_depth(plan)
        plan_id = plan.identity
    else:
        depth = plan.analysis.depth
        identity = (
            f"{plan.analysis.n_qubits}:{plan.analysis.n_instructions}:"
            f"{plan.state_mode}:{plan.world_size}:{plan.state_bytes}"
        )
        plan_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return RuntimePlanContract(
        requested=requested,
        estimated=EstimatedResources(
            memory_bytes=plan.state_bytes,
            depth=depth,
        ),
        capability=CapabilityContract(
            backend=requested.backend,
            devices=(requested.device,),
            dtypes=(requested.dtype,),
            modes=(plan.state_mode,),
            supports_distributed=plan.world_size > 1,
        ),
        plan_id=plan_id,
    )


def attach_execution_contract(
    plan: ExecutionPlan,
    *,
    program: CircuitIR,
    requested_options: ExecutionOptions,
    resolved_options: ResolvedExecutionOptions,
    noise_model: Any | None = None,
    preserve_program_instructions: bool = False,
    input_extension: dict[str, object] | None = None,
) -> ExecutionPlan:
    """Attach one immutable canonical payload to an internally built plan."""

    executable_program = (
        program if preserve_program_instructions else _canonical_program(program, plan)
    )
    resolved = _resolved_mapping(resolved_options)
    backend = (
        "pytorch" if resolved_options.backend == "auto" else resolved_options.backend
    )
    device = _resolve_planned_device(resolved_options.device, backend=backend)
    if backend == "triton" and device.split(":", 1)[0] == "cuda":
        from .simulation_routes import _validate_triton_instructions

        _validate_triton_instructions(executable_program, cuda=True)
    decision = {
        "method": plan.state_mode,
        "backend": backend,
        "device": device,
        "target": resolved_options.target,
        "batch_size": resolved_options.batch_size,
        "precision": resolved_options.precision,
        "world_size": plan.world_size,
        "state_bytes": plan.state_bytes,
        "recommended_mode": plan.recommended_mode,
        "require_gradients": resolved_options.require_gradients,
        "allow_approximate": resolved_options.allow_approximate,
        "allow_backend_fallback": resolved_options.allow_backend_fallback,
        "memory_limit_bytes": resolved_options.memory_limit_bytes,
    }
    environment = _environment_requirements(decision)
    compiler = _compiler_identity()
    program_payload = executable_program.to_dict()
    fingerprints = {
        "program": canonical_hash(program_payload),
        "options": canonical_hash(resolved),
        "environment": canonical_hash(environment),
        "compiler": canonical_hash(compiler),
    }
    extensions = [] if noise_model is None else [_noise_extension(noise_model)]
    if input_extension is not None:
        extensions.append(input_extension)
    payload: dict[str, object] = {
        "schema": EXECUTION_PLAN_SCHEMA,
        "version": EXECUTION_PLAN_VERSION,
        "identity": "",
        "program": program_payload,
        "requested_options": requested_options.to_dict(),
        "resolved_options": resolved,
        "fingerprints": fingerprints,
        "environment_requirements": environment,
        "decision": decision,
        "extensions": extensions,
    }
    payload["identity"] = _identity(payload, compiler=compiler)
    sealed = replace(plan, _contract_payload_json=canonical_json(payload))
    if _uses_local_statevector_execution(payload, executable_program):
        requests = tuple(
            _measurement_from_dict(item) for item in program_payload["measurements"]
        )
        _remember_local_statevector(sealed, payload, requests, executable_program)
    return sealed


def plan_to_dict(plan: ExecutionPlan) -> dict[str, object]:
    return validate_plan_payload(_payload(plan))


def plan_to_json(plan: ExecutionPlan, *, indent: int | None = None) -> str:
    return canonical_json(plan_to_dict(plan), indent=indent)


def plan_from_dict(payload: Mapping[str, Any]) -> ExecutionPlan:
    """Restore a plan without replanning and verify every identity component."""

    normalized, program = _inspect_plan_payload(
        payload, compiler_identity=_compiler_identity()
    )
    if normalized["version"] in ("1.1", "1.2", "1.3"):
        from ._ising_plan import restore_ising_plan

        return restore_ising_plan(normalized)
    assert program is not None
    is_local_statevector = _uses_local_statevector_execution(normalized, program)
    is_triton_cuda = _uses_triton_cuda_execution(normalized, program)
    if not is_local_statevector and not is_triton_cuda:
        program = CircuitIR.from_dict(normalized["program"])
    decision = normalized["decision"]

    from .execution_plan import ExecutionPlan
    from .planner import analyze

    planned_program = program
    noise_extension = next(
        (
            extension
            for extension in normalized["extensions"]
            if extension["kind"] == NOISE_EXTENSION_KIND
        ),
        None,
    )
    if noise_extension is not None:
        from flagquantum.core.noise import NoiseModel

        from .planner import lower_noise_model

        noise_model = NoiseModel.from_dict(noise_extension["payload"])
        planned_program = lower_noise_model(program, noise_model)
    analysis = analyze(planned_program)
    plan = ExecutionPlan(
        analysis=analysis,
        # Keep the validated Triton operands private from editable layer mappings.
        layers=build_layer_plans(planned_program, copy_instructions=is_triton_cuda),
        state_bytes=int(decision["state_bytes"]),
        recommended_mode=str(decision["recommended_mode"]),
        world_size=int(decision["world_size"]),
        shardable_wires=tuple(range(max(0, program.n_wires - 1))),
        state_mode=str(decision["method"]),
        user_tier=(
            "production_distributed"
            if int(decision["world_size"]) > 1
            else "single_device"
        ),
        usability_contract=(
            "single_api_distributed_scale_out"
            if int(decision["world_size"]) > 1
            else "single_api_fast_path"
        ),
        runtime_config=_runtime_config_manifest(decision),
        _contract_payload_json=canonical_json(normalized),
    )
    # A model arrives as an extension; an inline channel is already in
    # `planned_program`. Both make the plan a noisy one, so the condition reads
    # the restored program as well as the extension list. Restoring from the
    # extension alone turned a saved inline-channel plan back into a noiseless
    # one, and executing it returned the noiseless number.
    from .planner import carries_noise_channels

    if noise_extension is not None or carries_noise_channels(planned_program):
        from .planner import build_noisy_execution_plan

        extension = noise_extension
        noisy_mps = plan.state_mode == "mps"
        resolved = normalized["resolved_options"]
        plan = replace(
            plan,
            noisy_execution_plan=build_noisy_execution_plan(
                plan,
                representation="mps" if noisy_mps else "density_matrix",
                evolution="quantum_trajectory" if noisy_mps else "exact_channel",
                trajectories=32 if noisy_mps else None,
                seed=resolved["seed"],
                memory_limit_bytes=decision["memory_limit_bytes"],
                estimated_memory_bytes=(
                    plan.state_bytes * 32 if noisy_mps else plan.state_bytes
                ),
                noise_model_identity=(
                    str(extension["identity"])
                    if extension is not None
                    else program.content_hash
                ),
            ),
        )
    if is_local_statevector and plan.noisy_execution_plan is None:
        _remember_local_statevector(
            plan, normalized, program.measurements, _canonical_program(program, plan)
        )
    elif is_triton_cuda:
        _attach_triton_cuda_execution(plan, normalized, program)
    return plan


def _uses_local_statevector_execution(
    payload: Mapping[str, Any], program: CircuitIR
) -> bool:
    decision = payload["decision"]
    return (
        decision["method"] == "statevector"
        and decision["backend"] == "pytorch"
        and decision["world_size"] == 1
        and not any(
            item["kind"] == NOISE_EXTENSION_KIND for item in payload["extensions"]
        )
        and not any(map(is_classical_control_instruction, program.instructions))
    )


def _remember_local_statevector(
    plan: ExecutionPlan,
    payload: Mapping[str, Any],
    requests: tuple[MeasurementNode, ...],
    program: CircuitIR,
) -> None:
    from ..simulation.statevector._plan_cache import (
        _StatevectorCudaRuntime,
        _StatevectorPlanCache,
    )

    decision = payload["decision"]
    is_cuda = str(decision["device"]).partition(":")[0] == "cuda"
    cuda = None
    if is_cuda:
        from ..compute.local.pytorch import (
            capture_cuda_graph,
            cuda_current_stream,
            cuda_stream_is_capturing,
        )

        cuda = _StatevectorCudaRuntime(
            cuda_current_stream, cuda_stream_is_capturing, capture_cuda_graph
        )
    owned_program = None
    if (
        is_cuda
        and decision["precision"] == "complex64"
        and decision["batch_size"] == 1
        and not payload["extensions"]
        and all(
            instruction.matrix is None
            and not instruction.metadata
            and all(
                type(name) is str and type(value) in _IMMUTABLE_GATE_PARAMETERS
                for name, value in instruction.params.items()
            )
            for instruction in program.instructions
        )
    ):
        # Instruction construction copies the parameter mapping. Keep this
        # copy private so Circuit and LayerPlan edits cannot change a capture.
        owned_program = replace(
            program,
            instructions=tuple(
                replace(instruction) for instruction in program.instructions
            ),
        )
        program = owned_program

    # Keep live layer tensors for autograd and the sealed readout instructions
    # for result normalization. This attachment is outside the public schema.
    object.__setattr__(
        plan,
        "_local_statevector_execution",
        _LocalStatevectorExecution(
            plan._contract_payload_json,
            plan.layers,
            _compiler_identity(),
            {key: value for key, value in payload.items() if key != "program"},
            requests,
            program,
            _StatevectorPlanCache(owned_program=owned_program, cuda=cuda),
        ),
    )


def local_statevector_execution(
    plan: ExecutionPlan,
) -> _LocalStatevectorExecution | None:
    prepared = plan._local_statevector_execution
    if (
        prepared is not None
        and prepared.seal is plan._contract_payload_json
        and prepared.layers is plan.layers
        and prepared.compiler == _compiler_identity()
        and (prepared.binding is None or prepared.binding.unchanged())
    ):
        return prepared
    return None


def remember_triton_inputs(
    plan: ExecutionPlan, payload: Mapping[str, Any], program: CircuitIR
) -> _LocalStatevectorExecution | None:
    """Reuse the decoded template only after payload and route validation."""
    decision = payload["decision"]
    if (
        decision["backend"] != "triton"
        or str(decision["device"]).partition(":")[0] != "cuda"
        or decision["require_gradients"]
    ):
        return None
    from ._runtime_inputs import prepare_binding_template

    live = _canonical_program(program, plan)
    if live.content_hash != payload["fingerprints"]["program"]:
        raise ExecutionPlanContractError(
            "program_fingerprint_mismatch",
            "live layers differ from the sealed symbolic template",
        )
    binding = prepare_binding_template(live)
    if binding is None:
        return None
    prepared = _LocalStatevectorExecution(
        plan._contract_payload_json,
        plan.layers,
        _compiler_identity(),
        {k: v for k, v in payload.items() if k != "program"},
        program.measurements,
        program,
        None,
        triton_route_admitted=True,
        binding=binding,
    )
    object.__setattr__(plan, "_local_statevector_execution", prepared)
    return prepared


def remember_triton_cuda_execution(
    plan: ExecutionPlan, payload: Mapping[str, Any], program: CircuitIR
) -> _LocalStatevectorExecution | None:
    """Retain a validated, detached snapshot for static CUDA Triton replay."""

    if not _uses_triton_cuda_execution(payload, program):
        return None
    return _attach_triton_cuda_execution(plan, payload, program, route_admitted=True)


def _uses_triton_cuda_execution(payload: Mapping[str, Any], program: CircuitIR) -> bool:
    decision = payload["decision"]
    return (
        decision["backend"] == "triton"
        and str(decision["device"]).partition(":")[0] == "cuda"
        and decision["method"] == "statevector"
        and decision["world_size"] == 1
        and not decision["require_gradients"]
        and not payload["extensions"]
        and not any(request.metadata for request in program.measurements)
        and not any(
            instruction.matrix is not None
            or instruction.metadata
            or is_classical_control_instruction(instruction)
            or any(
                type(value) not in _IMMUTABLE_GATE_PARAMETERS
                for value in instruction.params.values()
            )
            for instruction in program.instructions
        )
    )


def _attach_triton_cuda_execution(
    plan: ExecutionPlan,
    payload: Mapping[str, Any],
    program: CircuitIR,
    *,
    route_admitted: bool = False,
) -> _LocalStatevectorExecution:
    # The sealed program is already in executable order. Its instructions
    # belong to the decoded snapshot, independent of the public plan layers.
    prepared = _LocalStatevectorExecution(
        plan._contract_payload_json,
        plan.layers,
        _compiler_identity(),
        {key: value for key, value in payload.items() if key != "program"},
        program.measurements,
        program,
        None,
        triton_replay={},
        triton_route_admitted=route_admitted,
    )
    object.__setattr__(plan, "_local_statevector_execution", prepared)
    return prepared


def plan_from_json(text: str) -> ExecutionPlan:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExecutionPlanContractError(
            "unsupported_schema", f"invalid ExecutionPlan JSON: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise ExecutionPlanContractError(
            "unsupported_schema", "serialized ExecutionPlan must be a JSON object"
        )
    return plan_from_dict(payload)


def _validate_plan_schema(values: Mapping[str, Any]) -> None:
    expected = _TOP_LEVEL_FIELDS | (
        {"outputs"} if values.get("version") in ("1.1", "1.2", "1.3") else set()
    )
    unknown = set(values) - expected
    missing = expected - set(values)
    if unknown or missing:
        details = []
        if unknown:
            details.append("unknown=" + ",".join(sorted(unknown)))
        if missing:
            details.append("missing=" + ",".join(sorted(missing)))
        raise ExecutionPlanContractError("unsupported_schema", "; ".join(details))
    if values["schema"] != EXECUTION_PLAN_SCHEMA:
        raise ExecutionPlanContractError(
            "unsupported_schema", "invalid ExecutionPlan schema"
        )
    if values["version"] not in (EXECUTION_PLAN_VERSION, "1.1", "1.2", "1.3"):
        raise ExecutionPlanContractError(
            "unsupported_schema",
            f"unsupported ExecutionPlan version {values['version']!r}",
        )


def _validate_plan_options(values: Mapping[str, Any]) -> dict[str, Any]:
    from .options import ExecutionOptions

    requested = _require_mapping("requested_options", values["requested_options"])
    try:
        ExecutionOptions.from_dict(requested)
    except (TypeError, ValueError) as exc:
        raise ExecutionPlanContractError(
            "options_fingerprint_mismatch", str(exc)
        ) from exc

    resolved = _require_mapping("resolved_options", values["resolved_options"])
    expected_fields = {field.name for field in fields(ExecutionOptions)}
    if set(resolved) != expected_fields:
        raise ExecutionPlanContractError(
            "options_fingerprint_mismatch",
            "resolved options fields do not match ExecutionOptions v1",
        )
    try:
        ExecutionOptions(**resolved)
    except (TypeError, ValueError) as exc:
        raise ExecutionPlanContractError(
            "options_fingerprint_mismatch", str(exc)
        ) from exc
    return resolved


def _validate_plan_identity(
    values: Mapping[str, Any],
    *,
    program: CircuitIR | ProgramRecord,
    resolved: Mapping[str, Any],
    fingerprints: Mapping[str, Any],
    environment: Mapping[str, Any],
    decision: Mapping[str, Any],
    compiler_identity: Mapping[str, str] | None = None,
) -> None:
    compiler = _compiler_identity() if compiler_identity is None else compiler_identity
    if isinstance(program, CircuitIR):
        program_fingerprint = program.content_hash
    else:
        from ..core.ir.program.physical_codec import native_program_to_dict

        program_fingerprint = canonical_hash(native_program_to_dict(program))
    expected_fingerprints = {
        "program": program_fingerprint,
        "options": canonical_hash(resolved),
        "environment": canonical_hash(environment),
        "compiler": canonical_hash(compiler),
    }
    reasons = {
        "program": "program_fingerprint_mismatch",
        "options": "options_fingerprint_mismatch",
        "environment": "environment_incompatible",
        "compiler": "compiler_incompatible",
    }
    for name in _FINGERPRINT_NAMES:
        if fingerprints[name] != expected_fingerprints[name]:
            raise ExecutionPlanContractError(
                reasons[name], f"{name} fingerprint mismatch"
            )
    if environment != _environment_requirements(
        decision,
        rng_torch_version=(
            str(torch.__version__) if values["version"] == "1.3" else None
        ),
    ):
        raise ExecutionPlanContractError(
            "environment_incompatible",
            "environment requirements disagree with the execution decision",
        )
    if values["identity"] != _identity(values, compiler=compiler):
        raise ExecutionPlanContractError(
            "identity_mismatch", "ExecutionPlan identity does not match its payload"
        )


def validate_plan_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a serialized execution plan and return it in canonical form.

    This is the contract a plan has to satisfy to be consumed by something that
    did not build it, so the checks are about identity rather than shape: the
    program still has to deserialize to the same IR, the fingerprint and
    decision field sets have to match the schema exactly, and the extensions
    have to be a JSON array. A plan that passes is one whose recorded identity
    can be recomputed from its contents.

    Raises:
        TypeError: if the payload is not a mapping.
        ExecutionPlanContractError: if any part of the identity, fingerprint,
            decision or extension record is missing, unknown, or inconsistent
            with the schema, or if the program cannot be read back.
    """
    return _validate_plan_payload(payload, compiler_identity=_compiler_identity())


def _validate_plan_payload(
    payload: Mapping[str, Any], *, compiler_identity: Mapping[str, str]
) -> dict[str, Any]:
    """Validate a historical data snapshot without authorizing its execution."""
    return _inspect_plan_payload(payload, compiler_identity=compiler_identity)[0]


def _inspect_plan_payload(
    payload: Mapping[str, Any], *, compiler_identity: Mapping[str, str]
) -> tuple[dict[str, Any], CircuitIR | None]:
    """Return the validated payload and the IR decoded during validation."""
    if not isinstance(payload, Mapping):
        raise TypeError("execution plan payload must be a mapping")
    values = dict(payload)
    _validate_plan_schema(values)
    if values["version"] in ("1.1", "1.2", "1.3"):
        from ._ising_plan import validate_ising_payload

        return validate_ising_payload(values), None

    program_payload = _require_mapping("program", values["program"])
    try:
        program = CircuitIR.from_dict(program_payload)
    except (IRSerializationError, KeyError, TypeError, ValueError) as exc:
        raise ExecutionPlanContractError(
            "program_fingerprint_mismatch", str(exc)
        ) from exc

    resolved = _validate_plan_options(values)

    fingerprints = _require_mapping("fingerprints", values["fingerprints"])
    if set(fingerprints) != set(_FINGERPRINT_NAMES):
        raise ExecutionPlanContractError(
            "identity_mismatch", "fingerprint fields do not match schema v1"
        )
    environment = _require_mapping(
        "environment_requirements", values["environment_requirements"]
    )
    decision = _require_mapping("decision", values["decision"])
    if set(decision) != _DECISION_FIELDS:
        raise ExecutionPlanContractError(
            "identity_mismatch", "decision fields do not match schema v1"
        )
    _validate_decision(decision)
    extensions = values["extensions"]
    if not isinstance(extensions, Sequence) or isinstance(extensions, (str, bytes)):
        raise ExecutionPlanContractError(
            "extension_incompatible", "extensions must be a JSON array"
        )
    _validate_extensions(extensions)
    if has_initial_state_extension(values):
        from ..errors import CapabilityError, ValidationError
        from ._initial_state import validate_input_decision

        try:
            validate_input_decision(program, decision, resolved)
        except (CapabilityError, ValidationError) as exc:
            raise ExecutionPlanContractError(
                "extension_incompatible", str(exc)
            ) from exc
    if has_runtime_inputs_extension(values):
        from ..errors import CapabilityError, ValidationError
        from ._runtime_inputs import validate_runtime_decision

        try:
            validate_runtime_decision(program, decision, resolved)
        except (CapabilityError, ValidationError) as exc:
            raise ExecutionPlanContractError(
                "extension_incompatible", str(exc)
            ) from exc
        if extensions[0] != runtime_inputs_extension(program):
            raise ExecutionPlanContractError(
                "extension_incompatible",
                "runtime input names disagree with the symbolic program",
            )

    _validate_plan_identity(
        values,
        program=program,
        resolved=resolved,
        fingerprints=fingerprints,
        environment=environment,
        decision=decision,
        compiler_identity=compiler_identity,
    )
    normalized: object = json.loads(canonical_json(values))
    if not isinstance(normalized, dict):
        raise ExecutionPlanContractError(
            "unsupported_schema", "serialized ExecutionPlan must be a JSON object"
        )
    return normalized, program


def _inspect_plan(plan: ExecutionPlan) -> tuple[dict[str, Any], CircuitIR]:
    # Match the canonical transport ordering before decoding nested metadata.
    snapshot = json.loads(canonical_json(_payload(plan)))
    payload, program = _inspect_plan_payload(
        snapshot, compiler_identity=_compiler_identity()
    )
    if program is None:
        program = CircuitIR.from_dict(_require_mapping("program", payload["program"]))
    return payload, program


def inspect_plan_for_execution(
    plan: ExecutionPlan,
) -> tuple[dict[str, Any], CircuitIR | None]:
    return _inspect_plan_payload(_payload(plan), compiler_identity=_compiler_identity())


def validate_plan_environment(plan: ExecutionPlan) -> None:
    """Fail before kernel launch when the current environment cannot run a plan."""

    payload = plan_to_dict(plan)
    _validate_plan_environment_payload(payload)
    decision = _require_mapping("decision", payload["decision"])
    device = str(decision["device"])
    if decision["backend"] == "triton" and device.partition(":")[0] == "cuda":
        from ..simulation.kernels.provenance import require_nvidia_triton_target

        require_nvidia_triton_target(device)


def _validate_plan_environment_payload(
    payload: Mapping[str, Any],
    *,
    program: CircuitIR | None = None,
    triton_cuda_admitted: bool = False,
) -> None:
    """Check live requirements after the caller has validated the sealed payload."""

    decision = payload["decision"]
    backend = str(decision["backend"])
    device = str(decision["device"])
    device_type = device.partition(":")[0]
    admitted_cuda = (
        triton_cuda_admitted and backend == "triton" and device_type == "cuda"
    )
    if admitted_cuda:
        from .simulation_routes import _require_triton_cuda

        _require_triton_cuda(device)
    elif backend in {"jax", "triton"}:
        from .options_resolver import ResolvedExecutionOptions
        from .simulation_routes import validate_simulation_route

        resolved = dict(payload["resolved_options"])
        resolved.pop("sources", None)
        resolved.pop("schema", None)
        resolved.pop("version", None)
        validate_simulation_route(
            backend,
            device,
            program=program
            if program is not None
            else CircuitIR.from_dict(payload["program"]),
            options=ResolvedExecutionOptions(**resolved, sources=()),
            world_size=int(decision["world_size"]),
        )

    from .backend_registry import _live_triton_capabilities, get_backend_capabilities

    try:
        capabilities = (
            _live_triton_capabilities()
            if admitted_cuda
            else get_backend_capabilities(backend, refresh=True)
        )
    except KeyError as exc:
        raise ExecutionPlanContractError(
            "backend_unavailable", f"backend {backend!r} is not registered"
        ) from exc
    if device_type not in capabilities.devices and device_type != "flagos":
        raise ExecutionPlanContractError(
            "environment_incompatible",
            f"backend {backend!r} does not expose device {device_type!r}",
        )
    if str(decision["precision"]) not in capabilities.dtypes:
        raise ExecutionPlanContractError(
            "environment_incompatible",
            f"backend {backend!r} does not support precision {decision['precision']!r}",
        )
    from .distributed.backend_policy import (
        resolve_distributed_backend_policy,
    )

    actual_world_size = resolve_distributed_backend_policy().effective_world_size
    if actual_world_size != int(decision["world_size"]):
        raise ExecutionPlanContractError(
            "world_size_mismatch",
            f"plan requires world_size={decision['world_size']}, "
            f"current environment provides {actual_world_size}",
        )


def validate_plan_replay_environment(
    plan: ExecutionPlan,
    payload: Mapping[str, Any],
    program: CircuitIR | None,
    prepared: _LocalStatevectorExecution | None,
) -> _LocalStatevectorExecution | None:
    """Validate the live environment and retain admission for the sealed route."""
    admitted = prepared is not None and prepared.triton_route_admitted
    _validate_plan_environment_payload(
        payload, program=program, triton_cuda_admitted=admitted
    )
    if prepared is not None and prepared.triton_replay is not None and not admitted:
        prepared = replace(prepared, triton_route_admitted=True)
        object.__setattr__(plan, "_local_statevector_execution", prepared)
    return prepared


def plan_program(plan: ExecutionPlan) -> CircuitIR:
    return _inspect_plan(plan)[1]


def plan_execution_program(plan: ExecutionPlan) -> CircuitIR:
    """Restore the compiled instructions already carried by a plan."""

    return _canonical_program(plan_program(plan), plan)


def plan_decision(plan: ExecutionPlan) -> dict[str, object]:
    return _require_mapping("ExecutionPlan.decision", plan_to_dict(plan)["decision"])


def plan_resolved_options(plan: ExecutionPlan) -> dict[str, object]:
    """Return the validated concrete options whose identity the plan carries."""

    return _require_mapping(
        "ExecutionPlan.resolved_options", plan_to_dict(plan)["resolved_options"]
    )


def plan_noise_model(plan: ExecutionPlan) -> Any | None:
    """Restore the optional stable noise extension carried by a plan."""

    return _noise_model_from_payload(plan_to_dict(plan))


def _noise_model_from_payload(payload: Mapping[str, Any]) -> Any | None:
    extensions = payload["extensions"]
    if not isinstance(extensions, list):  # pragma: no cover - validated invariant
        raise ExecutionPlanContractError(
            "unsupported_schema", "ExecutionPlan.extensions must be a JSON array"
        )
    if not extensions:
        return None
    from flagquantum.core.noise import NoiseModel

    extension = _require_mapping("ExecutionPlan.extension", extensions[0])
    if extension["kind"] != NOISE_EXTENSION_KIND:
        return None
    payload = _require_mapping("ExecutionPlan.extension.payload", extension["payload"])
    return NoiseModel.from_dict(payload)


def _payload(plan: ExecutionPlan) -> dict[str, Any]:
    text = getattr(plan, "_contract_payload_json", None)
    if text is None:
        raise ExecutionPlanContractError(
            "unsupported_schema",
            "this internal analysis plan is not an executable ExecutionPlan",
        )
    payload = json.loads(text)
    if not isinstance(payload, dict):  # pragma: no cover - internal invariant
        raise ExecutionPlanContractError(
            "unsupported_schema", "invalid internal ExecutionPlan payload"
        )
    return payload


def _canonical_program(program: CircuitIR, plan: ExecutionPlan) -> CircuitIR:
    metadata = dict(program.metadata)
    metadata.pop("runtime_config", None)
    instructions = tuple(
        instruction
        for layer in sorted(plan.layers, key=lambda item: item.index)
        for instruction in layer.instructions
    )
    return CircuitIR(
        n_wires=program.n_wires,
        instructions=instructions,
        version=program.version,
        dtype=program.dtype,
        shape=program.shape,
        observables=program.observables,
        measurements=program.measurements,
        metadata=metadata,
    )


def _noise_extension(noise_model: Any) -> dict[str, object]:
    from flagquantum.core.noise import NoiseModel

    if not isinstance(noise_model, NoiseModel):
        raise TypeError(
            "noise_model must be a flagquantum.core.noise.NoiseModel or None"
        )
    return {
        "namespace": NOISE_EXTENSION_NAMESPACE,
        "kind": NOISE_EXTENSION_KIND,
        "version": NOISE_EXTENSION_VERSION,
        "identity": noise_model.identity,
        "payload": noise_model.to_dict(),
    }


def initial_state_extension() -> dict[str, object]:
    """Return the versioned arbitrary-input requirement, without live data."""
    payload = {"representation": "statevector"}
    return {
        "namespace": "flagquantum.execution",
        "kind": "initial_state",
        "version": "1.0",
        "identity": canonical_hash(payload),
        "payload": payload,
    }


def has_initial_state_extension(payload: Mapping[str, Any]) -> bool:
    """Read the initial-input requirement from an already validated payload."""
    extensions = payload["extensions"]
    return bool(extensions and extensions[0]["kind"] == "initial_state")


def runtime_inputs_extension(program: CircuitIR) -> dict[str, object]:
    """Record declared parameter names without retaining any runtime values."""
    from ._runtime_inputs import parameter_names

    payload = {"parameters": list(parameter_names(program))}
    return {
        "namespace": "flagquantum.execution",
        "kind": "runtime_inputs",
        "version": "1.0",
        "identity": canonical_hash(payload),
        "payload": payload,
    }


def has_runtime_inputs_extension(payload: Mapping[str, Any]) -> bool:
    extensions = payload["extensions"]
    return bool(extensions and extensions[0]["kind"] == "runtime_inputs")


def _validate_extensions(extensions: Sequence[object]) -> None:
    if len(extensions) > 1:
        raise ExecutionPlanContractError(
            "extension_incompatible", "ExecutionPlan v1 accepts at most one extension"
        )
    if not extensions:
        return
    extension = _require_mapping("plan extension", extensions[0])
    if extension == initial_state_extension():
        return
    expected = {"namespace", "kind", "version", "identity", "payload"}
    if set(extension) != expected:
        raise ExecutionPlanContractError(
            "extension_incompatible", "noise extension fields do not match schema v1"
        )
    if (
        extension["namespace"] == "flagquantum.execution"
        and extension["kind"] == "runtime_inputs"
        and extension["version"] == "1.0"
    ):
        payload = _require_mapping("runtime inputs payload", extension["payload"])
        names = payload.get("parameters")
        if (
            set(payload) != {"parameters"}
            or not isinstance(names, list)
            or not names
            or any(type(name) is not str or not name for name in names)
            or names != sorted(set(names))
            or extension["identity"] != canonical_hash(payload)
        ):
            raise ExecutionPlanContractError(
                "extension_incompatible", "invalid runtime inputs extension"
            )
        return
    if (
        extension["namespace"] != NOISE_EXTENSION_NAMESPACE
        or extension["kind"] != NOISE_EXTENSION_KIND
        or extension["version"] != NOISE_EXTENSION_VERSION
    ):
        raise ExecutionPlanContractError(
            "extension_incompatible", "unsupported executable plan extension"
        )
    from flagquantum.core.noise import NoiseModel

    try:
        noise_model = NoiseModel.from_dict(
            _require_mapping("noise extension payload", extension["payload"])
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ExecutionPlanContractError("extension_incompatible", str(exc)) from exc
    if extension["identity"] != noise_model.identity:
        raise ExecutionPlanContractError(
            "extension_incompatible", "noise model identity mismatch"
        )


def _resolved_mapping(resolved: ResolvedExecutionOptions) -> dict[str, object]:
    return {
        field.name: getattr(resolved, field.name)
        for field in fields(resolved)
        if field.name != "sources"
    }


def _resolve_planned_device(device: str, *, backend: str) -> str:
    if backend == "jax" and device.startswith("cpu:"):
        # Unified admission has already verified the index on the JAX runtime.
        # The Torch bridge uses host tensors even when JAX has several CPU devices.
        return device
    from .backend_registry import resolve_device

    try:
        return str(resolve_device(device, backend=backend))
    except (KeyError, RuntimeError, ValueError) as exc:
        raise ExecutionPlanContractError(
            "backend_unavailable",
            f"cannot resolve backend={backend!r}, device={device!r}: {exc}",
        ) from exc


def _environment_requirements(
    decision: Mapping[str, object], *, rng_torch_version: str | None = None
) -> dict[str, object]:
    world_size_value = decision["world_size"]
    if not isinstance(world_size_value, int) or isinstance(world_size_value, bool):
        raise ExecutionPlanContractError(
            "identity_mismatch", "decision world_size must be an integer"
        )
    world_size = world_size_value
    requirements: dict[str, object] = {
        "protocol": "flagquantum.execution_environment",
        "version": "1.0",
        "backend": decision["backend"],
        "device_kind": str(decision["device"]).split(":", 1)[0],
        "precision": decision["precision"],
        "world_size": world_size,
        "distribution_semantics": (
            "sharded_across_ranks" if world_size > 1 else "single_device_fast_path"
        ),
        "require_gradients": decision["require_gradients"],
        "allow_approximate": decision["allow_approximate"],
    }

    if rng_torch_version is not None:
        requirements.update(version="1.1", rng_torch_version=rng_torch_version)
    return requirements


def _compiler_identity() -> dict[str, str]:
    return {
        "pipeline": _COMPILER_PIPELINE,
        "flagquantum_version": __version__,
        "ir_version": IR_VERSION,
    }


def _identity(payload: Mapping[str, object], *, compiler: Mapping[str, str]) -> str:
    if payload.get("version") in ("1.1", "1.2", "1.3"):
        return canonical_hash(
            {key: value for key, value in payload.items() if key != "identity"}
        )
    fingerprints = _require_mapping("fingerprints", payload["fingerprints"])
    identity_payload = {
        "schema": payload["schema"],
        "version": payload["version"],
        "program_fingerprint": fingerprints["program"],
        "resolved_execution_semantics": payload["resolved_options"],
        "compiler": compiler,
        "environment_requirements": payload["environment_requirements"],
        "decision": payload["decision"],
        "extension_identities": payload["extensions"],
    }
    return canonical_hash(identity_payload)


def _require_mapping(name: str, value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ExecutionPlanContractError(
            "unsupported_schema", f"{name} must be a JSON object"
        )
    return dict(value)


def _validate_decision(decision: Mapping[str, object]) -> None:
    if decision["method"] not in {
        "statevector",
        "mps",
        "tensor_network",
        "density_matrix",
        "stabilizer",
    }:
        raise ExecutionPlanContractError(
            "identity_mismatch", f"invalid planned method {decision['method']!r}"
        )
    for name in ("backend", "device", "target", "precision", "recommended_mode"):
        if not isinstance(decision[name], str) or not decision[name]:
            raise ExecutionPlanContractError(
                "identity_mismatch", f"decision {name} must be a non-empty string"
            )
    for name in ("batch_size", "world_size"):
        value = decision[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ExecutionPlanContractError(
                "identity_mismatch", f"decision {name} must be a positive integer"
            )
    state_bytes = decision["state_bytes"]
    if (
        not isinstance(state_bytes, int)
        or isinstance(state_bytes, bool)
        or state_bytes < 0
    ):
        raise ExecutionPlanContractError(
            "identity_mismatch", "decision state_bytes must be a non-negative integer"
        )
    for name in (
        "require_gradients",
        "allow_approximate",
        "allow_backend_fallback",
    ):
        if type(decision[name]) is not bool:
            raise ExecutionPlanContractError(
                "identity_mismatch", f"decision {name} must be a bool"
            )
    memory = decision["memory_limit_bytes"]
    if memory is not None and (type(memory) is not int or memory < 1):
        raise ExecutionPlanContractError(
            "identity_mismatch",
            "decision memory_limit_bytes must be null or a positive integer",
        )


def _runtime_config_manifest(decision: Mapping[str, object]) -> dict[str, object]:
    from ..core.runtime_config import RuntimeConfig

    return RuntimeConfig(
        backend=str(decision["backend"]),
        device=str(decision["device"]),
        complex_dtype=str(decision["precision"]),
        real_dtype=("float64" if decision["precision"] == "complex128" else "float32"),
        jax_enable_x64=decision["precision"] == "complex128",
    ).to_manifest()


__all__ = (
    "EXECUTION_PLAN_SCHEMA",
    "EXECUTION_PLAN_VERSION",
    "ExecutionPlanContractError",
    "attach_execution_contract",
    "build_layer_plans",
    "canonical_hash",
    "canonical_json",
    "execution_plan_contract",
    "plan_decision",
    "plan_execution_program",
    "plan_from_dict",
    "plan_from_json",
    "plan_program",
    "plan_resolved_options",
    "plan_to_dict",
    "plan_to_json",
    "validate_plan_environment",
    "validate_plan_payload",
)
