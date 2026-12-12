"""Transport and independently verify native feedback compilation artifacts."""

from __future__ import annotations

import json
from datetime import datetime

from ...core._artifacts import CircuitArtifactBindingResult, ProgramArtifactV2
from ...core.artifacts._feedback import (
    FeedbackCompilationArtifact as FeedbackCompilationArtifact,
)
from ...core.classical.control import is_classical_control_instruction
from ...core.ir.circuit import CircuitIR
from ...core.target_capabilities import (
    ComparisonOperator,
    RequirementSet,
    TargetCapabilitySnapshot,
    match_target_capabilities,
)
from ..lowering.schedule_legalization import schedule_circuit_dependencies
from ..lowering.target_legalization import _requirement
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from .artifact_compilation import (
    ArtifactCompilationError,
    _read_bound_circuit_artifact,
    _resolve_circuit_artifact_lineage,
)
from .projected_handoff import _check_freshness, _check_topology, _prepared_target
from .upstream_feedback_artifact import (
    _compile_validated_upstream_feedback_device,
    _requested_feedback_layout,
    _ValidatedUpstreamFeedbackDevice,
)


def _compile_feedback_artifact(
    artifact: ProgramArtifactV2 | CircuitArtifactBindingResult,
    circuit: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    producer: str,
    evaluated_at: datetime | None,
    initial_layout: tuple[int, ...] | None,
    max_schedule_depth: int | None,
) -> FeedbackCompilationArtifact:
    conformance = _compile_feedback_device(
        circuit,
        snapshot,
        coupling,
        evaluated_at=evaluated_at,
        initial_layout=initial_layout,
    )
    if max_schedule_depth is not None:
        schedule_circuit_dependencies(
            conformance.replay.program,
            target_snapshot_id=snapshot.snapshot_id,
            max_depth=max_schedule_depth,
        )
    bound, source_id, binding_id = _resolve_circuit_artifact_lineage(artifact)
    return FeedbackCompilationArtifact(
        producer, source_id, bound.artifact_identity, binding_id, conformance.artifact
    )


def verify_feedback_compilation_artifact(
    artifact: FeedbackCompilationArtifact,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    evaluated_at: datetime | None,
    expected_initial_layout: tuple[int, ...] | None = None,
) -> _ValidatedUpstreamFeedbackDevice:
    """Recompile from a separately supplied source before admitting serialized output."""
    if not isinstance(artifact, FeedbackCompilationArtifact):
        raise TypeError("expected a feedback compilation artifact")
    bound, source_id, binding_id = _resolve_circuit_artifact_lineage(source)
    if (
        artifact.source_artifact_identity,
        artifact.circuit_artifact_identity,
        artifact.binding_identity,
    ) != (source_id, bound.artifact_identity, binding_id):
        raise ArtifactCompilationError(
            "feedback compilation artifact source lineage mismatch"
        )
    program = _read_bound_circuit_artifact(bound)
    try:
        fields = json.loads(artifact.device.receipt)
        if not isinstance(fields, dict):
            raise ValueError("feedback receipt must be an object")
        initial = _requested_feedback_layout(fields, program.n_wires, coupling.n_qubits)
    except (TypeError, ValueError) as error:
        raise ArtifactCompilationError(
            "invalid feedback compilation receipt"
        ) from error
    if expected_initial_layout is not None and initial != expected_initial_layout:
        raise ArtifactCompilationError("feedback compilation artifact layout mismatch")
    conformance = _compile_feedback_device(
        program, snapshot, coupling, evaluated_at=evaluated_at, initial_layout=initial
    )
    if conformance.artifact != artifact.device:
        raise ArtifactCompilationError(
            "feedback compilation artifact failed native replay"
        )
    return conformance


def _compile_feedback_device(
    program: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    evaluated_at: datetime | None,
    initial_layout: tuple[int, ...] | None,
) -> _ValidatedUpstreamFeedbackDevice:
    if (
        program.measurements
        or program.observables
        or not any(is_classical_control_instruction(op) for op in program)
        or program.shape not in ((2**program.n_wires,), (1, 2**program.n_wires))
        or program.metadata.get("batch_size", 1) != 1
    ):
        raise ArtifactCompilationError(
            "native feedback requires one dynamic circuit with inline measurements"
        )
    _check_freshness(snapshot, evaluated_at)
    _check_topology(snapshot, coupling)
    compiler = _prepared_target(snapshot, coupling, evaluated_at, feedback=True)
    conformance = _compile_validated_upstream_feedback_device(
        program, compiler, initial_layout=initial_layout
    )
    operation_limit = "limits.maximum_program_operations"
    if any(fact.name == operation_limit for fact in snapshot.facts):
        requirements = RequirementSet(
            requirements=(
                _requirement(
                    operation_limit,
                    ComparisonOperator.AT_LEAST,
                    len(conformance.replay.program.instructions),
                ),
            )
        )
        if not match_target_capabilities(
            requirements, snapshot, evaluated_at=evaluated_at
        ).executable:
            raise ArtifactCompilationError(
                "feedback program exceeds the qualified operation limit"
            )
    return conformance
