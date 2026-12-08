"""Draft projected-target artifact evidence with source recompilation."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from os import getpid
from threading import local
from typing import TypedDict

from ...core._artifacts import (
    ArtifactKind,
    CircuitArtifactBindingResult,
    ProgramArtifactV2,
    ProgramArtifactV3,
)
from ...core.artifacts._topology import PROJECTED_TOPOLOGY as PROJECTED_TOPOLOGY
from ...core.artifacts.compilation._shared import CouplingEvidence
from ...core.artifacts.compilation._v2 import DirectedCouplingEvidence
from ...core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
from ...core.artifacts.program._shared import PROGRAM_ARTIFACT_V3_VERSION
from ...core.ir.circuit import CircuitIR
from ...core.target_capabilities import (
    RequirementSet,
    TargetCapabilitySnapshot,
    match_target_capabilities,
)
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from .artifact_compilation import (
    ArtifactCompilationError,
    _read_bound_circuit_artifact,
    _resolve_circuit_artifact_lineage,
    _validate_bound_circuit_artifact,
)
from .routing_evidence import stable_payload_sha256
from .upstream_sample_artifact import (
    _EVIDENCE_SCHEMA,
    _digest,
    _replay_upstream_sample_device,
    _seal_upstream_sample_device,
    _UpstreamSampleDeviceArtifact,
    _verify_upstream_sample_recompilation,
)
from .upstream_static_compilation import (
    _prepare_upstream_compiler,
    _PreparedUpstreamCompiler,
    _UpstreamSampleCompilation,
)

_handoff_state = local()


def _check_topology(
    snapshot: TargetCapabilitySnapshot, coupling: CouplingMap | DirectedCouplingMap
) -> None:
    if snapshot.extensions.get(PROJECTED_TOPOLOGY) != coupling.topology_identity:
        raise ArtifactCompilationError(
            "projected topology does not match the trusted target snapshot"
        )


def _check_freshness(
    snapshot: TargetCapabilitySnapshot, evaluated_at: datetime | None
) -> None:
    if not match_target_capabilities(
        RequirementSet(requirements=()),
        snapshot,
        evaluated_at=evaluated_at,
    ).executable:
        raise ArtifactCompilationError("projected target snapshot is not current")


def _prepared_target(
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    evaluated_at: datetime | None,
    *,
    feedback: bool = False,
) -> _PreparedUpstreamCompiler:
    # PreparedTarget owns mutable Rust resources and is confined to its thread.
    slot = "prepared_feedback" if feedback else "prepared"
    key = (getpid(), snapshot.snapshot_id, coupling.topology_identity)
    prepared: tuple[tuple[int, str, str], _PreparedUpstreamCompiler] | None = getattr(
        _handoff_state, slot, None
    )
    if prepared is None or prepared[0] != key:
        compiler = _prepare_upstream_compiler(
            snapshot, coupling, evaluated_at=evaluated_at, feedback=feedback
        )
        setattr(_handoff_state, slot, (key, compiler))
        return compiler
    return replace(prepared[1], evaluated_at=evaluated_at)


def _projected_handoff_identity(
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    snapshot: TargetCapabilitySnapshot,
    artifact: ProgramArtifactV3,
    evidence: CompilationEvidenceBundleV5,
) -> str:
    bound, source_id, binding_id = _resolve_circuit_artifact_lineage(source)
    return stable_payload_sha256(
        {
            "schema": "flagquantum.projected_static_handoff.v1",
            "target": snapshot.snapshot_id,
            "source": source_id,
            "bound_source": bound.artifact_identity,
            "binding": binding_id,
            "executable": artifact.artifact_identity,
            "evidence": evidence.bundle_identity,
        }
    )


def _record_projected_handoff_proof(identity: str) -> None:
    # Only a locally proven producer identity may bypass sender recompilation.
    _handoff_state.proof = (getpid(), identity)


class _ExecutableFields(TypedDict):
    producer: str
    profile: dict[str, str]
    payload: str
    circuit_content_hash: str
    requirements: RequirementSet
    target: dict[str, str]
    compilation: dict[str, str]
    parameter_schema: dict[str, str | list[str]]
    result_schema: dict[str, str | list[int]]


def _executable_fields(
    compiled: _UpstreamSampleCompilation,
    receipt_identity: str,
    coupling: CouplingMap | DirectedCouplingMap,
    producer: str,
) -> _ExecutableFields:
    legalization = compiled.legalization
    emission, conformance = compiled.device_evidence
    slots = compiled.final_layout
    allocation = stable_payload_sha256(
        {
            "schema": "flagquantum.projected_allocation",
            "topology": coupling.topology_identity,
            "width": legalization.program.n_wires,
            "initial": compiled.initial_layout,
            "final": slots,
        }
    )
    plan = stable_payload_sha256(
        {
            "schema": "flagquantum.projected_source_plan",
            "allocation": allocation,
            "receipt": receipt_identity,
        }
    )
    return _ExecutableFields(
        producer=producer,
        profile={
            "name": emission.profile,
            "media_type": emission.media_type,
            "encoding": "utf-8",
        },
        payload=emission.text,
        circuit_content_hash=emission.source_circuit_hash,
        requirements=legalization.requirements,
        target={"snapshot_id": legalization.target_snapshot_id},
        compilation={
            "target_legalization_identity": legalization.legalization_identity,
            "physical_plan_identity": plan,
            "allocation_identity": allocation,
            "schedule_identity": legalization.schedule.schedule_identity,
            "emission_identity": emission.emission_identity,
            "conformance_identity": conformance.conformance_identity,
        },
        parameter_schema={"binding": "fully_bound", "parameters": []},
        result_schema={
            "kind": "samples",
            "logical_wires": list(range(len(slots))),
            "physical_result_slots": list(slots),
            "ordering": "logical_wire_order",
            "shots_source": "execution_request",
        },
    )


def _executable(
    compiled: _UpstreamSampleCompilation,
    receipt_identity: str,
    coupling: CouplingMap | DirectedCouplingMap,
    producer: str,
) -> ProgramArtifactV3:
    return ProgramArtifactV3(
        kind=ArtifactKind.EXECUTABLE,
        **_executable_fields(compiled, receipt_identity, coupling, producer),
    )


def _verify_executable(
    artifact: ProgramArtifactV3,
    compiled: _UpstreamSampleCompilation,
    receipt_identity: str,
    coupling: CouplingMap | DirectedCouplingMap,
    producer: str,
) -> None:
    if type(artifact) is ProgramArtifactV3:
        fields = _executable_fields(compiled, receipt_identity, coupling, producer)
        expected = {
            **fields,
            "schema": "flagquantum.program_artifact",
            "version": PROGRAM_ARTIFACT_V3_VERSION,
            "kind": ArtifactKind.EXECUTABLE.value,
            "payload_sha256": compiled.device_evidence[0].payload_sha256,
            "requirements": fields["requirements"].to_dict(),
        }
        content = artifact._identity_payload()
        if (
            content == expected
            and stable_payload_sha256(expected) == artifact.artifact_identity
        ):
            return
    elif artifact == _executable(compiled, receipt_identity, coupling, producer):
        return
    raise ArtifactCompilationError("projected artifact differs from the source replay")


def compile_projected_handoff(
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    producer: str,
    evaluated_at: datetime | None = None,
    initial_layout: tuple[int, ...] | None = None,
) -> tuple[ProgramArtifactV3, CompilationEvidenceBundleV5]:
    """Produce a V3 executable and independently verifiable source evidence."""
    _, artifact, evidence = _compile_projected_handoff(
        source,
        snapshot,
        coupling,
        producer=producer,
        evaluated_at=evaluated_at,
        initial_layout=initial_layout,
    )
    return artifact, evidence


def _compile_projected_handoff(
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    producer: str,
    evaluated_at: datetime | None,
    initial_layout: tuple[int, ...] | None,
    local_program: CircuitIR | None = None,
    max_schedule_depth: int | None = None,
) -> tuple[_UpstreamSampleCompilation, ProgramArtifactV3, CompilationEvidenceBundleV5]:
    if max_schedule_depth is not None and (
        type(max_schedule_depth) is not int or max_schedule_depth < 0
    ):
        raise ArtifactCompilationError(
            "max_schedule_depth must be a non-negative integer"
        )
    _check_freshness(snapshot, evaluated_at)
    _check_topology(snapshot, coupling)
    compiler = _prepared_target(snapshot, coupling, evaluated_at)
    circuit_artifact, _, _ = _resolve_circuit_artifact_lineage(source)
    if type(local_program) is not CircuitIR:
        program = _read_bound_circuit_artifact(circuit_artifact)
    else:
        _validate_bound_circuit_artifact(circuit_artifact)
        # Sealing still verifies that the compiled source digest matches the
        # exact canonical source artifact created by the caller.
        program = local_program
    compiled = compiler.compile_samples(program, seed=19, initial_layout=initial_layout)
    depth = compiled.legalization.schedule.depth
    if max_schedule_depth is not None and depth > max_schedule_depth:
        raise ArtifactCompilationError(
            f"logical schedule depth {depth} exceeds maximum {max_schedule_depth}"
        )
    device = _seal_upstream_sample_device(
        source,
        compiled,
        coupling,
        seed=19,
        initial_layout=initial_layout,
    )
    artifact = _executable(compiled, device.identity, coupling, producer)
    topology = (
        DirectedCouplingEvidence(coupling.n_qubits, coupling.edges)
        if isinstance(coupling, DirectedCouplingMap)
        else CouplingEvidence(coupling.n_qubits, coupling.edges)
    )
    evidence = CompilationEvidenceBundleV5(
        producer, topology, device.receipt, artifact.artifact_identity
    )
    # The native compiler just proved this source-to-output relation. Cache
    # only its exact identities, never a decision from the executable payload.
    _record_projected_handoff_proof(
        _projected_handoff_identity(source, snapshot, artifact, evidence)
    )
    return compiled, artifact, evidence


def verify_projected_handoff(
    evidence: CompilationEvidenceBundleV5,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    artifact: ProgramArtifactV3,
    *,
    snapshot: TargetCapabilitySnapshot,
    evaluated_at: datetime | None = None,
    expected_producer_identity: str | None = None,
) -> _UpstreamSampleCompilation | None:
    """Reproduce the executable or replay it with an authenticated producer proof.

    The optional identity is supplied independently by the trusted producer.
    Computing it from the submitted artifacts does not authenticate their source.
    """
    if artifact.artifact_identity != evidence.executable:
        raise ArtifactCompilationError("projected executable does not match evidence")
    _check_freshness(snapshot, evaluated_at)
    identity = _projected_handoff_identity(source, snapshot, artifact, evidence)
    if expected_producer_identity is not None:
        if identity != expected_producer_identity:
            raise ArtifactCompilationError(
                "projected handoff producer identity mismatch"
            )
    elif getattr(_handoff_state, "proof", None) == (getpid(), identity):
        return None
    topology = evidence.coupling
    coupling = (
        DirectedCouplingMap(topology.n_wires, topology.directed_edges)
        if isinstance(topology, DirectedCouplingEvidence)
        else CouplingMap(topology.n_wires, topology.edges)
    )
    _check_topology(snapshot, coupling)
    try:
        fields = json.loads(evidence.receipt)
        if fields["schema"] != _EVIDENCE_SCHEMA:
            raise ValueError(
                "projected source evidence requires emission and conformance"
            )
        bound, source_id, binding_id = _resolve_circuit_artifact_lineage(source)
        if (
            fields["source_artifact"] != source_id
            or fields.get("binding_identity") != binding_id
            or (
                binding_id is not None
                and fields.get("circuit_artifact") != bound.artifact_identity
            )
        ):
            raise ValueError("projected receipt source binding mismatch")
        seed = fields["seed"]
        placement = fields["requested_initial_layout"]
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("invalid source replay seed")
        if placement is not None and (
            not isinstance(placement, list)
            or any(type(wire) is not int for wire in placement)
        ):
            raise ValueError("invalid requested source placement")
        initial = None if placement is None else tuple(placement)
    except (TypeError, KeyError, ValueError) as exc:
        raise ArtifactCompilationError(f"invalid projected receipt: {exc}") from exc
    device = _UpstreamSampleDeviceArtifact(artifact.payload, evidence.receipt)
    if expected_producer_identity is None:
        compiler = _prepared_target(snapshot, coupling, evaluated_at)
        compiled = _verify_upstream_sample_recompilation(
            device,
            source,
            compiler,
            seed=seed,
            initial_layout=initial,
        )
    else:
        compiled = _replay_upstream_sample_device(
            device,
            source,
            snapshot,
            coupling,
            expected_identity=device.identity,
            evaluated_at=evaluated_at,
        )
    _verify_executable(
        artifact, compiled, _digest(evidence.receipt), coupling, evidence.producer
    )
    if expected_producer_identity is None:
        _record_projected_handoff_proof(identity)
    return compiled
