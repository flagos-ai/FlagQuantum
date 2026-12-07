"""Prepare verified executable artifacts for remote adaptation without submission."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from flagquantum.core._artifacts import (
    CircuitArtifactBindingResult,
    ProgramArtifactV2,
    ProgramArtifactV3,
)
from flagquantum.core._compilation_evidence import CompilationEvidenceBundle
from flagquantum.core._compilation_evidence_v2 import CompilationEvidenceBundleV2
from flagquantum.core._compilation_evidence_v3 import CompilationEvidenceBundleV3
from flagquantum.core._compilation_evidence_v4 import CompilationEvidenceBundleV4
from flagquantum.core.target_capabilities import (
    CapabilityMatchResult,
    TargetCapabilitySnapshot,
)
from flagquantum.errors import ExecutionError
from flagquantum.runtime.compilation_evidence import verify_compilation_evidence_handoff

from flagquantum.core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
from flagquantum.runtime.artifact_preflight import preflight_executable_artifact

if TYPE_CHECKING:
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _UpstreamSampleCompilation,
    )

_DeploymentEvidence = (
    CompilationEvidenceBundle
    | CompilationEvidenceBundleV2
    | CompilationEvidenceBundleV3
    | CompilationEvidenceBundleV4
    | CompilationEvidenceBundleV5
)


@dataclass(frozen=True)
class ArtifactDeploymentDryRun:
    """Immutable handoff prepared without credentials or provider side effects."""

    artifact: ProgramArtifactV2 | ProgramArtifactV3 = field(repr=False)
    provider: str
    target_id: str
    shots: int
    capability_match: CapabilityMatchResult = field(repr=False)
    compilation_evidence: (
        CompilationEvidenceBundle
        | CompilationEvidenceBundleV2
        | CompilationEvidenceBundleV3
        | CompilationEvidenceBundleV4
        | CompilationEvidenceBundleV5
        | None
    ) = field(
        default=None,
        repr=False,
    )

    @property
    def profile(self) -> str:
        return str(self.artifact.profile["name"])

    @property
    def program(self) -> str:
        payload = self.artifact.payload
        if not isinstance(payload, str):
            raise ExecutionError("executable artifact payload must be target text")
        return payload

    @property
    def artifact_identity(self) -> str:
        return self.artifact.artifact_identity

    @property
    def snapshot_id(self) -> str:
        target = self.artifact.target
        if target is None:
            raise ExecutionError("executable artifact target binding is missing")
        return str(target["snapshot_id"])

    @property
    def compilation_evidence_identity(self) -> str | None:
        evidence = self.compilation_evidence
        return None if evidence is None else evidence.bundle_identity

    @property
    def result_schema(self) -> Mapping[str, Any]:
        """Return the immutable, already-verified executable result contract."""

        schema = self.artifact.result_schema
        if not isinstance(schema, Mapping):
            raise ExecutionError("executable artifact result schema is missing")
        return schema

    @property
    def logical_result_width(self) -> int:
        """Return the result width exposed to the caller."""

        key = (
            "logical_wires" if isinstance(self.artifact, ProgramArtifactV3) else "wires"
        )
        return len(tuple(self.result_schema[key]))

    @property
    def physical_result_slots(self) -> tuple[int, ...] | None:
        """Return compilation-local slots for v3, never provider qubit IDs."""

        if not isinstance(self.artifact, ProgramArtifactV3):
            return None
        return tuple(self.result_schema["physical_result_slots"])


def prepare_artifact_deployment(
    artifact: ProgramArtifactV2 | ProgramArtifactV3,
    *,
    snapshot: TargetCapabilitySnapshot,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult | None = None,
    compilation_evidence: (
        CompilationEvidenceBundle
        | CompilationEvidenceBundleV2
        | CompilationEvidenceBundleV3
        | CompilationEvidenceBundleV4
        | CompilationEvidenceBundleV5
        | None
    ) = None,
    provider: str,
    target_id: str,
    shots: int,
    evaluated_at: datetime | None = None,
) -> ArtifactDeploymentDryRun:
    """Build a side-effect-free handoff after target and capability checks."""
    request, _ = _prepare_artifact_deployment(
        artifact,
        snapshot=snapshot,
        source=source,
        compilation_evidence=compilation_evidence,
        provider=provider,
        target_id=target_id,
        shots=shots,
        evaluated_at=evaluated_at,
        expected_producer_identity=None,
    )
    return request


def _prepare_attested_projected_deployment(
    artifact: ProgramArtifactV3,
    *,
    snapshot: TargetCapabilitySnapshot,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    compilation_evidence: CompilationEvidenceBundleV5,
    provider: str,
    target_id: str,
    shots: int,
    expected_producer_identity: str,
    evaluated_at: datetime | None = None,
) -> tuple[ArtifactDeploymentDryRun, _UpstreamSampleCompilation]:
    """Receive a compilation identity authenticated independently of the artifact."""
    if not isinstance(compilation_evidence, CompilationEvidenceBundleV5):
        raise TypeError("attested projected deployment requires version 5 evidence")
    if (
        not isinstance(expected_producer_identity, str)
        or not expected_producer_identity
    ):
        raise ValueError("attested projected deployment requires a producer identity")
    request, replay = _prepare_artifact_deployment(
        artifact,
        snapshot=snapshot,
        source=source,
        compilation_evidence=compilation_evidence,
        provider=provider,
        target_id=target_id,
        shots=shots,
        evaluated_at=evaluated_at,
        expected_producer_identity=expected_producer_identity,
    )
    assert replay is not None
    return request, replay


def _prepare_artifact_deployment(
    artifact: ProgramArtifactV2 | ProgramArtifactV3,
    *,
    snapshot: TargetCapabilitySnapshot,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult | None,
    compilation_evidence: _DeploymentEvidence | None,
    provider: str,
    target_id: str,
    shots: int,
    evaluated_at: datetime | None,
    expected_producer_identity: str | None,
) -> tuple[ArtifactDeploymentDryRun, _UpstreamSampleCompilation | None]:

    if not isinstance(artifact, (ProgramArtifactV2, ProgramArtifactV3)):
        raise TypeError("artifact must be a ProgramArtifactV2 or ProgramArtifactV3")
    if not isinstance(provider, str) or not provider:
        raise ValueError("provider must be a non-empty string")
    if not isinstance(target_id, str) or not target_id:
        raise ValueError("target_id must be a non-empty string")
    identity = snapshot.target_identity
    if provider != identity.provider:
        raise ExecutionError(
            "deployment provider does not match the capability snapshot provider"
        )
    if target_id != identity.target_id:
        raise ExecutionError(
            "deployment target does not match the capability snapshot target"
        )

    match = preflight_executable_artifact(
        artifact,
        snapshot=snapshot,
        shots=shots,
        evaluated_at=evaluated_at,
    )
    if (source is None) != (compilation_evidence is None):
        raise ValueError("source and compilation_evidence must be supplied together")
    if isinstance(artifact, ProgramArtifactV3) and not isinstance(
        compilation_evidence, (CompilationEvidenceBundleV3, CompilationEvidenceBundleV5)
    ):
        raise ValueError(
            "ProgramArtifactV3 deployment requires matching version 3 evidence"
        )
    replay = None
    if isinstance(compilation_evidence, CompilationEvidenceBundleV5):
        from flagquantum.errors import CompilationError

        from flagquantum.compiler.artifacts.projected_handoff import (
            verify_projected_handoff,
        )

        if not isinstance(artifact, ProgramArtifactV3) or source is None:
            raise ExecutionError(
                "projected evidence requires a V3 executable and its source"
            )
        try:
            replay = verify_projected_handoff(
                compilation_evidence,
                source,
                artifact,
                snapshot=snapshot,
                evaluated_at=evaluated_at,
                expected_producer_identity=expected_producer_identity,
            )
        except CompilationError as exc:
            raise ExecutionError(
                f"projected deployment evidence failed: {exc}"
            ) from exc
    elif compilation_evidence is not None:
        assert source is not None
        verify_compilation_evidence_handoff(
            compilation_evidence,
            source,
            artifact,
            snapshot=snapshot,
        )
    request = ArtifactDeploymentDryRun(
        artifact=artifact,
        provider=provider,
        target_id=target_id,
        shots=shots,
        capability_match=match,
        compilation_evidence=compilation_evidence,
    )
    return request, replay


__all__ = ("ArtifactDeploymentDryRun", "prepare_artifact_deployment")
