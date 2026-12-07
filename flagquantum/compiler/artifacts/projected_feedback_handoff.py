"""Transport and independently verify native feedback compilation artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime

from ...core._artifacts import CircuitArtifactBindingResult, ProgramArtifactV2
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
from .routing_evidence import stable_payload_sha256
from .upstream_feedback_artifact import (
    _compile_validated_upstream_feedback_device,
    _requested_feedback_layout,
    _UpstreamFeedbackDeviceArtifact,
    _ValidatedUpstreamFeedbackDevice,
)

_SCHEMA = "flagquantum.projected_feedback_artifact.v1"
_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class FeedbackCompilationArtifact:
    """Transfer a sealed device program together with its bound source lineage."""

    producer: str
    source_artifact_identity: str
    circuit_artifact_identity: str
    binding_identity: str | None
    device: _UpstreamFeedbackDeviceArtifact
    artifact_identity: str = ""

    def __post_init__(self) -> None:
        if type(self.producer) is not str or not self.producer.strip():
            raise ValueError("feedback artifact requires a producer")
        for digest in (self.source_artifact_identity, self.circuit_artifact_identity):
            if type(digest) is not str or _DIGEST.fullmatch(digest) is None:
                raise ValueError("invalid feedback artifact source lineage")
        binding = self.binding_identity
        if binding is not None and (
            type(binding) is not str or _DIGEST.fullmatch(binding) is None
        ):
            raise ValueError("invalid feedback artifact parameter binding")
        if type(self.device) is not _UpstreamFeedbackDeviceArtifact or any(
            type(value) is not str or not value
            for value in (
                self.device.openqasm,
                self.device.receipt,
                self.device.identity,
            )
        ):
            raise ValueError("feedback artifact requires a sealed device program")
        if (
            hashlib.sha256(self.device.receipt.encode()).hexdigest()
            != self.device.identity
        ):
            raise ValueError("feedback device receipt identity mismatch")
        identity = stable_payload_sha256(self._fields())
        if self.artifact_identity and self.artifact_identity != identity:
            raise ValueError("feedback compilation artifact identity mismatch")
        object.__setattr__(self, "artifact_identity", identity)

    def _fields(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "producer": self.producer,
            "source_artifact_identity": self.source_artifact_identity,
            "circuit_artifact_identity": self.circuit_artifact_identity,
            "binding_identity": self.binding_identity,
            "device": {
                "openqasm": self.device.openqasm,
                "receipt": self.device.receipt,
                "identity": self.device.identity,
            },
        }

    def to_json(self) -> str:
        return json.dumps(
            self._fields() | {"artifact_identity": self.artifact_identity},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> FeedbackCompilationArtifact:
        fields = json.loads(text)
        if (
            not isinstance(fields, dict)
            or set(fields)
            != {
                "schema",
                "producer",
                "source_artifact_identity",
                "circuit_artifact_identity",
                "binding_identity",
                "device",
                "artifact_identity",
            }
            or fields.pop("schema") != _SCHEMA
        ):
            raise ValueError("invalid feedback compilation artifact fields")
        device = fields.pop("device")
        if not isinstance(device, dict) or set(device) != {
            "openqasm",
            "receipt",
            "identity",
        }:
            raise ValueError("invalid feedback compilation device artifact")
        result = cls(device=_UpstreamFeedbackDeviceArtifact(**device), **fields)
        if result.to_json() != text:
            raise ValueError("feedback compilation artifact is not canonical")
        return result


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
    """Recompile from a separately supplied source before admitting wire output."""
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
