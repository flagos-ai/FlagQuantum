"""Version dispatch and the supported v1 program artifact migration."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ._shared import (
    PROGRAM_ARTIFACT_V2_VERSION,
    PROGRAM_ARTIFACT_V3_VERSION,
    ArtifactKind,
)
from .v1 import (
    ProgramArtifact,
)
from .v2 import (
    ProgramArtifactV2,
)
from .v3 import (
    ProgramArtifactV3,
)


def read_program_artifact(
    payload: Mapping[str, Any],
) -> ProgramArtifact | ProgramArtifactV2 | ProgramArtifactV3:
    """Dispatch a serialized artifact without changing the v1 reader."""

    if not isinstance(payload, Mapping):
        raise TypeError("program artifact payload must be a mapping")
    if payload.get("version") == PROGRAM_ARTIFACT_V2_VERSION:
        return ProgramArtifactV2.from_dict(payload)
    if payload.get("version") == PROGRAM_ARTIFACT_V3_VERSION:
        return ProgramArtifactV3.from_dict(payload)
    return ProgramArtifact.from_dict(payload)


def read_program_artifact_json(
    payload: str,
) -> ProgramArtifact | ProgramArtifactV2 | ProgramArtifactV3:
    """Decode an artifact while rejecting duplicate JSON object keys."""

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate program artifact field {key!r}")
            result[key] = value
        return result

    try:
        decoded = json.loads(payload, object_pairs_hook=reject_duplicates)
    except json.JSONDecodeError as error:
        raise ValueError("program artifact must be valid JSON") from error
    return read_program_artifact(decoded)


def migrate_v1_circuit_artifact(artifact: ProgramArtifact) -> ProgramArtifactV2:
    """Migrate only the approved unambiguous v1 circuit subset."""

    from flagquantum.core.ir.circuit import CircuitIR

    if not isinstance(artifact, ProgramArtifact):
        raise TypeError("v1 circuit migration requires a ProgramArtifact")
    blockers = []
    if artifact.kind is not ArtifactKind.CIRCUIT:
        blockers.append("kind_is_not_circuit")
    if artifact.metadata:
        blockers.append("metadata_is_not_empty")
    if artifact.required_capabilities:
        blockers.append("required_capabilities_are_not_empty")
    if artifact.parent_hashes:
        blockers.append("parent_hashes_are_not_empty")
    if blockers:
        raise ValueError("v1 artifact cannot migrate: " + ", ".join(blockers))
    try:
        circuit = CircuitIR.from_dict(artifact.payload)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "v1 artifact cannot migrate: invalid_circuit_payload"
        ) from error
    return ProgramArtifactV2.from_circuit_ir(circuit, producer=artifact.producer)


read_program_artifact.__module__ = "flagquantum.core._artifacts"
read_program_artifact_json.__module__ = "flagquantum.core._artifacts"
migrate_v1_circuit_artifact.__module__ = "flagquantum.core._artifacts"
