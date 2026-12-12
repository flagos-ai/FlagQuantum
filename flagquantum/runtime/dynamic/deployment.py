"""Dynamic compatibility, packaging, and submission implementation."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from os import getpid
from threading import local
from typing import TYPE_CHECKING, Any

from flagquantum.compiler.artifacts.routing_evidence import (
    DEPLOYMENT_PACKAGE_SCHEMA,
    build_deployment_routing_evidence,
    deployment_artifact_sha256,
    same_undirected_device,
    stable_payload_sha256,
)
from flagquantum.compute.remote.package import DeploymentPackage
from flagquantum.dynamic import DynamicCircuit

from ...core._artifacts import CircuitArtifactBindingResult, ProgramArtifactV2
from ...core.ir.circuit import CircuitIR
from ...core.ir.levels import SUPPORTED_EXACT
from ...core.ir.program.lowering import (
    _admits_straight_line_circuit,
    _roundtrip_circuit_program,
)
from ...errors import CapabilityError
from ._conditions import classical_width, instruction_condition_clauses
from .dialects.openqasm3 import export_dynamic_qasm3_for_backend
from .routing import route_dynamic_circuit

if TYPE_CHECKING:
    from ...compiler.artifacts.upstream_static_compilation import (
        _PreparedUpstreamCompiler,
    )
    from ...core.artifacts._feedback import (
        FeedbackCompilationArtifact,
        _ValidatedUpstreamFeedbackDevice,
    )
    from ...core.target_capabilities import TargetCapabilitySnapshot
    from .projected_deployment import _ProjectedDynamicTarget
    from .remote_sealing import _ProjectedFeedbackTopology


@dataclass(frozen=True)
class DynamicBackendCompatibility:
    compatible: bool
    required_classical_bits: int
    blockers: tuple[str, ...]
    program_ir_verified: bool = False
    qasm_version: float = 3.0
    dynamic_dialect: str = "openqasm3"

    def summary(self) -> dict[str, Any]:
        return {
            "compatible": self.compatible,
            "required_classical_bits": self.required_classical_bits,
            "qasm_version": self.qasm_version,
            "dynamic_dialect": self.dynamic_dialect,
            "program_ir_verified": self.program_ir_verified,
            "blockers": self.blockers,
        }


def _dynamic_program_ir_blockers(circuit: DynamicCircuit) -> tuple[str, ...]:
    """Return typed blockers unless the dynamic IR lowers and restores exactly."""

    return _circuit_program_ir_blockers(circuit.to_ir())


def _circuit_program_ir_blockers(
    program: CircuitIR, *, admit_straight_line: bool = False
) -> tuple[str, ...]:
    if admit_straight_line and _admits_straight_line_circuit(program):
        return ()
    lowered, restored = _roundtrip_circuit_program(program)
    if restored is None:
        codes = tuple(diagnostic.code for diagnostic in lowered.diagnostics)
        return tuple(
            f"dynamic_program_ir_lowering_failed:{code}" for code in codes
        ) or ("dynamic_program_ir_lowering_failed:missing_record",)
    if restored.state != SUPPORTED_EXACT:
        codes = tuple(diagnostic.code for diagnostic in restored.diagnostics)
        return tuple(
            f"dynamic_program_ir_round_trip_failed:{code}" for code in codes
        ) or ("dynamic_program_ir_round_trip_failed:missing_diagnostic",)
    return ()


def _assess_dynamic_package_compatibility(
    circuit: DynamicCircuit, backend: Any
) -> DynamicBackendCompatibility:
    """Check experimental package and dialect constraints only."""

    blockers: list[str] = []
    if any(
        instruction.name == "classical_xor" for instruction in circuit._instructions
    ):
        blockers.append("backend_classical_computation_is_unqualified")
    program_ir_blockers = _dynamic_program_ir_blockers(circuit)
    blockers.extend(program_ir_blockers)
    raw_capacity = getattr(backend, "n_qubits", None)
    if raw_capacity is None:
        raw_capacity = getattr(backend, "n_wires", 0)
    capacity = 0 if raw_capacity is None else int(raw_capacity)
    if circuit.n_qubits > capacity:
        blockers.append("circuit_exceeds_backend_qubit_capacity")
    if not bool(getattr(backend, "supports_openqasm", False)):
        blockers.append("backend_does_not_support_openqasm")
    if not bool(getattr(backend, "supports_dynamic_circuits", False)):
        blockers.append("backend_does_not_declare_dynamic_circuit_support")
    required = classical_width(circuit)
    maximum = getattr(backend, "max_classical_bits", None)
    if maximum is not None and required > int(maximum):
        blockers.append("required_classical_bits_exceed_backend_limit")
    dialect = getattr(backend, "dynamic_dialect", None) or "openqasm3"
    basis_gates = tuple(getattr(backend, "basis_gates", ()) or ())
    if dialect == "openqasm3" and basis_gates:
        supported = set(basis_gates)
        for instruction in circuit._instructions:
            if (
                instruction_condition_clauses(instruction)
                and instruction.name not in supported
            ):
                blockers.append(
                    f"conditional_gate_not_in_backend_basis:{instruction.name}"
                )
    try:
        export_dynamic_qasm3_for_backend(circuit, backend)
    except (TypeError, ValueError) as exc:
        blockers.append(str(exc))
    return DynamicBackendCompatibility(
        compatible=not blockers,
        required_classical_bits=required,
        blockers=tuple(dict.fromkeys(blockers)),
        program_ir_verified=not program_ir_blockers,
        dynamic_dialect=dialect,
    )


def assess_dynamic_backend(
    circuit: DynamicCircuit, backend: Any
) -> DynamicBackendCompatibility:
    """Assess remote admission without treating coarse profile flags as proof."""

    packaging = _assess_dynamic_package_compatibility(circuit, backend)
    if not packaging.program_ir_verified:
        return packaging

    admission_blockers: tuple[str, ...]
    provider = getattr(backend, "provider", None)
    name = getattr(backend, "name", None)
    if (
        not isinstance(provider, str)
        or not provider
        or not isinstance(name, str)
        or not name
    ):
        admission_blockers = ("dynamic_remote_target_invalid",)
    else:
        from .remote_preflight import evaluate_dynamic_remote_preflight

        decision = evaluate_dynamic_remote_preflight(
            circuit,
            target=f"{provider}:{name}",
        )
        admission_blockers = decision.blocker_codes

    blockers = tuple(dict.fromkeys((*admission_blockers, *packaging.blockers)))
    return DynamicBackendCompatibility(
        compatible=not blockers,
        required_classical_bits=packaging.required_classical_bits,
        blockers=blockers,
        program_ir_verified=packaging.program_ir_verified,
        qasm_version=packaging.qasm_version,
        dynamic_dialect=packaging.dynamic_dialect,
    )


def _require_dynamic_compatibility(
    circuit: DynamicCircuit,
    backend: Any,
    *,
    stage: str,
) -> DynamicBackendCompatibility:
    compatibility = _assess_dynamic_package_compatibility(circuit, backend)
    if not compatibility.compatible:
        raise CapabilityError(
            f"dynamic_backend_incompatible:{stage}: "
            + ", ".join(compatibility.blockers)
        )
    return compatibility


def _validate_deployment_builder(circuit: DynamicCircuit) -> None:
    if circuit.bsz != 1 or circuit._inputs is not None:
        raise ValueError(
            "dynamic hardware deployment requires one circuit with the default "
            "|0...0> initial state"
        )
    if circuit.parameter_names:
        raise ValueError("dynamic deployment requires all parameters to be bound")


def create_dynamic_deployment_package(
    circuit: (
        DynamicCircuit | CircuitIR | ProgramArtifactV2 | CircuitArtifactBindingResult
    ),
    *,
    backend: Any,
    name: str = "flagquantum_dynamic_job",
    shots: int = 1024,
    metadata: Mapping[str, Any] | None = None,
    compiled_artifact: "FeedbackCompilationArtifact | None" = None,
) -> DeploymentPackage:
    """Build a deployable package for a dynamic circuit on a given backend.

    A qualified projected target accepts a canonical CircuitIR directly,
    or a trusted source artifact and its independently replayable compilation.
    A dynamic circuit carries control flow, so the backend has to support it:
    compatibility is assessed before and again after routing, because a
    coupling map that cannot host the circuit's conditionals would otherwise
    only show up at execution time.

    The circuit has to be fully bound and start from the default state, since
    the package is a self-contained artifact and there is nowhere for a caller
    to supply inputs to it.

    Raises:
        ValueError: if `shots` is not positive, or if the circuit carries
            parameters that are still unbound or a non-default initial state.
        CapabilityError: if the backend cannot host the circuit, either before
            routing or after it.
    """
    if int(shots) <= 0:
        raise ValueError("shots must be a positive integer")
    from .projected_deployment import (
        _create_projected_dynamic_deployment_package,
        _ProjectedDynamicTarget,
    )

    if compiled_artifact is not None and isinstance(backend, str):
        backend = _resolve_feedback_artifact_target(backend)
    if isinstance(backend, _ProjectedDynamicTarget):
        return _create_projected_dynamic_deployment_package(
            circuit,
            backend,
            name=name,
            shots=int(shots),
            metadata=metadata,
            compiled_artifact=compiled_artifact,
        )
    if compiled_artifact is not None or isinstance(
        circuit, (ProgramArtifactV2, CircuitArtifactBindingResult)
    ):
        raise TypeError(
            "compiled feedback deployment requires a qualified projected target"
        )
    if isinstance(circuit, CircuitIR):
        raise TypeError("CircuitIR deployment requires a qualified projected target")

    _validate_deployment_builder(circuit)
    compatibility = _require_dynamic_compatibility(
        circuit, backend, stage="before_routing"
    )
    source_ir = circuit.to_ir()
    existing_routing = source_ir.metadata.get("routing")
    routing_reused = bool(
        isinstance(existing_routing, Mapping)
        and backend.coupling_map is not None
        and same_undirected_device(
            existing_routing.get("coupling_edges", ()),
            backend.coupling_map.edges,
        )
        and existing_routing.get("mapping_restored") is True
    )
    deployment_circuit = (
        circuit
        if backend.coupling_map is None or routing_reused
        else route_dynamic_circuit(circuit, backend.coupling_map)
    )
    _require_dynamic_compatibility(deployment_circuit, backend, stage="after_routing")
    deployment_ir = deployment_circuit.to_ir()
    qasm = export_dynamic_qasm3_for_backend(deployment_circuit, backend)
    routing_evidence = build_deployment_routing_evidence(
        dict(deployment_ir.metadata.get("routing", {}) or {}),
        routing_reused=routing_reused,
        n_qubits=circuit.n_qubits,
        coupling_map=backend.coupling_map,
    )
    routing_hash = stable_payload_sha256(routing_evidence)
    package_metadata = {
        **dict(metadata or {}),
        "source": "flagquantum",
        "compiled": backend.coupling_map is not None,
        "dynamic_circuit": True,
        "program_ir_verified": compatibility.program_ir_verified,
        "dynamic_execution_semantics": "provider_mid_circuit_measurement",
        "dynamic_dialect": compatibility.dynamic_dialect,
        "mid_circuit_measurements_returned": (
            False if compatibility.dynamic_dialect == "braket_iqm" else None
        ),
        "target_provider": backend.provider,
        "target_backend": backend.name,
        "deployment_package_schema": DEPLOYMENT_PACKAGE_SCHEMA,
        "deployment_program_format": "openqasm-3",
        "routing_evidence": routing_evidence,
        "routing_plan": routing_evidence["routing_plan"],
        "routing_reused": routing_reused,
        "routing_evidence_sha256": routing_hash,
        "dynamic_backend_compatibility": compatibility.summary(),
    }
    package_metadata["deployment_artifact_sha256"] = deployment_artifact_sha256(
        name=name,
        backend_provider=backend.provider,
        backend_name=backend.name,
        shots=int(shots),
        program_format="openqasm-3",
        program=qasm,
        routing_evidence_sha256=routing_hash,
    )
    return DeploymentPackage(
        name=name,
        ir=deployment_ir,
        qasm=qasm,
        shots=int(shots),
        qasm_version=3.0,
        backend=backend,
        metadata=package_metadata,
    )


def deploy_dynamic_circuit(
    circuit: (
        DynamicCircuit | CircuitIR | ProgramArtifactV2 | CircuitArtifactBindingResult
    ),
    provider: Any,
    *,
    backend: Any,
    name: str = "flagquantum_dynamic_job",
    shots: int = 1024,
    metadata: Mapping[str, Any] | None = None,
    compiled_artifact: "FeedbackCompilationArtifact | None" = None,
) -> Any:
    """Submit through a provider or an active qualified feedback target.

    A transported compilation may be submitted with provider=None and the
    target name returned by a provider qualification context.
    """
    from .projected_deployment import (
        _ProjectedDynamicTarget,
        _run_projected_dynamic_deployment,
    )

    if compiled_artifact is not None and isinstance(backend, str):
        backend = _resolve_feedback_artifact_target(backend)
        if provider is None:
            provider = backend.adapter
    if isinstance(backend, _ProjectedDynamicTarget):
        if provider is not backend.adapter:
            raise CapabilityError("projected_dynamic_deployment_adapter_mismatch")
        return _run_projected_dynamic_deployment(
            circuit,
            backend,
            name=name,
            shots=int(shots),
            metadata=metadata,
            compiled_artifact=compiled_artifact,
        )
    return provider.run(
        create_dynamic_deployment_package(
            circuit,
            backend=backend,
            name=name,
            shots=shots,
            metadata=metadata,
            compiled_artifact=compiled_artifact,
        )
    )


def _resolve_feedback_artifact_target(name: str) -> "_ProjectedDynamicTarget":
    from .projected_execution import _resolve_qualified_projected_target

    target = _resolve_qualified_projected_target(name)
    if target is None:
        raise CapabilityError("compiled feedback requires its qualified target context")
    return target


_prepared_feedback_state = local()


def _prepare_projected_feedback(
    snapshot: "TargetCapabilitySnapshot",
    coupling: "_ProjectedFeedbackTopology",
    evaluated_at: datetime | None,
) -> "_PreparedUpstreamCompiler":
    from ...compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )

    # Compilation resources are mutable and confined to the calling thread.
    key = (getpid(), snapshot.snapshot_id, coupling.topology_identity, evaluated_at)
    previous: (
        tuple[tuple[int, str, str, datetime | None], _PreparedUpstreamCompiler] | None
    ) = getattr(_prepared_feedback_state, "compiler", None)
    if previous is not None and previous[0] == key:
        return previous[1]
    compiler = _prepare_upstream_compiler(
        snapshot, coupling, evaluated_at=evaluated_at, feedback=True
    )
    _prepared_feedback_state.compiler = key, compiler
    return compiler


def _compile_projected_feedback_program(
    source: CircuitIR,
    snapshot: "TargetCapabilitySnapshot",
    coupling: "_ProjectedFeedbackTopology",
    *,
    evaluated_at: datetime | None,
    initial_layout: tuple[int, ...] | None,
) -> "_ValidatedUpstreamFeedbackDevice":
    from ...compiler.artifacts.upstream_feedback_artifact import (
        _compile_validated_upstream_feedback_device,
    )

    compiler = _prepare_projected_feedback(snapshot, coupling, evaluated_at)
    return _compile_validated_upstream_feedback_device(
        source, compiler, initial_layout=initial_layout
    )


def _read_projected_feedback_source(
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
) -> CircuitIR:
    from ...compiler.artifacts.artifact_compilation import (
        _read_bound_circuit_artifact,
        _resolve_circuit_artifact_lineage,
    )

    bound, _, _ = _resolve_circuit_artifact_lineage(source)
    return _read_bound_circuit_artifact(bound)


__all__ = (
    "DynamicBackendCompatibility",
    "assess_dynamic_backend",
    "create_dynamic_deployment_package",
    "deploy_dynamic_circuit",
)
