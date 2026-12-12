"""Versioned device feedback artifacts and their logical-to-physical layouts."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime

from ..ir.circuit import CircuitIR
from .compilation._shared import _canonical_bytes


@dataclass(frozen=True)
class _UpstreamFeedbackDeviceArtifact:
    openqasm: str
    receipt: str
    identity: str


_BranchTrace = tuple[
    tuple[tuple[int, int], ...], tuple[int, ...], tuple[tuple[int, int], ...]
]


@dataclass(frozen=True)
class _UpstreamFeedbackCompilation:
    program: CircuitIR
    initial_layout: tuple[int, ...]
    final_layout: tuple[int, ...]
    branch_traces: tuple[_BranchTrace, ...] | None = None
    requested_initial_layout: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _ValidatedUpstreamFeedbackDevice:
    """In-process evidence for a checked device program and source binding."""

    artifact: _UpstreamFeedbackDeviceArtifact
    replay: _UpstreamFeedbackCompilation
    source_hash: str
    snapshot_id: str
    topology_identity: str
    classical_width: int
    evaluated_at: datetime | None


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
        identity = hashlib.sha256(_canonical_bytes(self._fields())).hexdigest()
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


# The existing artifact import path remains valid for Python deserialization.
FeedbackCompilationArtifact.__module__ = (
    "flagquantum.compiler.artifacts.projected_feedback_handoff"
)
