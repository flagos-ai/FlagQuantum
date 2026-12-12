"""Offline identity sealing for admitted dynamic remote packages."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypeAlias

from flagquantum.compiler.artifacts.routing_evidence import stable_payload_sha256
from flagquantum.compute.remote.package import (
    CloudBackendProfile,
    DeploymentPackage,
    validate_deployment_package,
)
from flagquantum.core._artifacts import CircuitArtifactBindingResult, ProgramArtifactV2
from flagquantum.core.artifacts._feedback import (
    FeedbackCompilationArtifact,
    _UpstreamFeedbackDeviceArtifact,
    _ValidatedUpstreamFeedbackDevice,
)
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.target_capabilities import TargetCapabilitySnapshot
from flagquantum.dynamic import DynamicCircuit
from flagquantum.errors import CapabilityError
from flagquantum.runtime.dynamic.deployment import create_dynamic_deployment_package
from flagquantum.runtime.dynamic.routing_rematch import _DynamicRoutingRematchDecision

if TYPE_CHECKING:
    from flagquantum.compiler.topology.coupling import CouplingMap
    from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap

    _ProjectedFeedbackTopology: TypeAlias = CouplingMap | DirectedCouplingMap

_SEAL_SCHEMA = "flagquantum_dynamic_remote_package_seal_v1"


def _required_text(payload: Mapping[str, Any], name: str) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"provider legality summary is missing {name}")
    return value


def _seal_payload(
    package: DeploymentPackage,
    *,
    rematch: _DynamicRoutingRematchDecision,
    provider_legality_identity: str,
) -> dict[str, Any]:
    metadata = package.metadata
    return {
        "schema": _SEAL_SCHEMA,
        "source_requirement_set_id": rematch.rematch.source_requirement_set_id,
        "target_snapshot_id": rematch.rematch.snapshot_id,
        "calibration_id": rematch.rematch.target_identity.target_revision,
        "routed_artifact_sha256": rematch.routed_artifact_sha256,
        "routing_evidence_sha256": rematch.routing_evidence_sha256,
        "provider_legality_identity": provider_legality_identity,
        "package_artifact_sha256": metadata["deployment_artifact_sha256"],
    }


def _seal_dynamic_remote_package(
    routed_circuit: DynamicCircuit,
    *,
    backend: Any,
    rematch: _DynamicRoutingRematchDecision,
    provider_legality: Mapping[str, Any],
    name: str = "flagquantum_dynamic_job",
    shots: int = 1024,
) -> DeploymentPackage:
    """Seal one package only after rematch and provider legality both accept it."""

    if not isinstance(routed_circuit, DynamicCircuit):
        raise TypeError("routed_circuit must be a DynamicCircuit")
    if not isinstance(rematch, _DynamicRoutingRematchDecision):
        raise TypeError("rematch must be a dynamic routing rematch decision")
    if not rematch.compatible:
        raise CapabilityError("dynamic_package_sealing_blocked:post_routing_rematch")
    if provider_legality.get(
        "provider_legality"
    ) != "accepted" or provider_legality.get("blockers") not in ((), []):
        raise CapabilityError("dynamic_package_sealing_blocked:provider_legality")

    target = _required_text(provider_legality, "target")
    snapshot_id = _required_text(provider_legality, "snapshot_id")
    program_sha256 = _required_text(provider_legality, "program_sha256")
    expected_target = rematch.rematch.target_identity.target_id
    if target != expected_target or snapshot_id != rematch.rematch.snapshot_id:
        raise CapabilityError("dynamic_package_sealing_blocked:identity_mismatch")
    if provider_legality.get("shots") != int(shots):
        raise CapabilityError("dynamic_package_sealing_blocked:shots_mismatch")
    if provider_legality.get("physical_mapping_binding") == "not_exposed":
        raise CapabilityError(
            "dynamic_package_sealing_blocked:physical_mapping_unbound"
        )

    provider_legality_identity = stable_payload_sha256(dict(provider_legality))
    package = create_dynamic_deployment_package(
        routed_circuit,
        backend=backend,
        name=name,
        shots=shots,
    )
    validate_deployment_package(package)
    encoded_program = package.qasm.encode("utf-8")
    if hashlib.sha256(encoded_program).hexdigest() != program_sha256:
        raise CapabilityError(
            "dynamic_package_sealing_blocked:program_identity_mismatch"
        )
    if package.ir.content_hash != rematch.routed_artifact_sha256:
        raise CapabilityError("dynamic_package_sealing_blocked:routed_artifact_changed")
    if (
        package.metadata.get("routing_evidence_sha256")
        != rematch.routing_evidence_sha256
    ):
        raise CapabilityError(
            "dynamic_package_sealing_blocked:routing_evidence_changed"
        )

    seal = _seal_payload(
        package,
        rematch=rematch,
        provider_legality_identity=provider_legality_identity,
    )
    metadata = {
        **package.metadata,
        "dynamic_remote_package_seal": seal,
        "dynamic_remote_package_seal_sha256": stable_payload_sha256(seal),
    }
    return replace(package, metadata=metadata)


def _validate_dynamic_remote_package_seal(
    package: DeploymentPackage,
) -> DeploymentPackage:
    """Reject a package whose private dynamic identity chain was altered."""

    validate_deployment_package(package)
    seal = package.metadata.get("dynamic_remote_package_seal")
    if not isinstance(seal, Mapping) or seal.get("schema") != _SEAL_SCHEMA:
        raise ValueError("dynamic remote package seal is missing or unsupported")
    if package.metadata.get("dynamic_remote_package_seal_sha256") != (
        stable_payload_sha256(dict(seal))
    ):
        raise ValueError("dynamic remote package seal digest mismatch")
    if seal.get("package_artifact_sha256") != package.metadata.get(
        "deployment_artifact_sha256"
    ):
        raise ValueError("dynamic remote package seal does not identify this package")
    return package


__all__: tuple[str, ...] = ()


def _verify_projected_feedback_text(
    artifact: _UpstreamFeedbackDeviceArtifact,
    source: CircuitIR,
    coupling: _ProjectedFeedbackTopology,
    snapshot: TargetCapabilitySnapshot,
    *,
    evaluated_at: datetime | None,
    local_conformance: _ValidatedUpstreamFeedbackDevice | None,
) -> _ValidatedUpstreamFeedbackDevice:
    """Verify device text independently, or rebind a local verification."""
    from flagquantum.compiler.artifacts.upstream_feedback_artifact import (
        _bind_validated_feedback_device,
        _validate_replayed_feedback_device,
    )

    if local_conformance is None:
        return _validate_replayed_feedback_device(
            artifact, source, snapshot, coupling, evaluated_at=evaluated_at
        )
    # Readers always parse the payload independently. The sender can reuse its proof
    # only while the exact circuit, target and receipt are still identical.
    _bind_validated_feedback_device(
        local_conformance,
        artifact,
        source,
        snapshot,
        coupling,
        evaluated_at=evaluated_at,
    )
    return local_conformance


def _projected_feedback_topology(
    backend: CloudBackendProfile,
) -> _ProjectedFeedbackTopology:
    from flagquantum.compiler.topology.coupling import CouplingMap
    from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap

    coupling = backend.coupling_map
    if not isinstance(coupling, (CouplingMap, DirectedCouplingMap)) or (
        coupling.n_qubits != backend.n_qubits
    ):
        raise CapabilityError("projected_dynamic_target_incompatible")
    return coupling


def _verify_projected_feedback_artifact(
    artifact: FeedbackCompilationArtifact,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    snapshot: TargetCapabilitySnapshot,
    coupling: _ProjectedFeedbackTopology,
    *,
    evaluated_at: datetime | None,
    expected_initial_layout: tuple[int, ...] | None,
) -> _ValidatedUpstreamFeedbackDevice:
    """Replay a transported compiler artifact at the deployment boundary."""
    from flagquantum.compiler.artifacts.projected_feedback_handoff import (
        verify_feedback_compilation_artifact,
    )

    return verify_feedback_compilation_artifact(
        artifact,
        source,
        snapshot,
        coupling,
        evaluated_at=evaluated_at,
        expected_initial_layout=expected_initial_layout,
    )
