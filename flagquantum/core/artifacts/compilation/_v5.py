"""Draft source-replay evidence for projected executable artifacts."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

from ._shared import (
    _MAX_BUNDLE_BYTES,
    _SCHEMA,
    CouplingEvidence,
    _bounded_string,
    _canonical_bytes,
    _closed,
    _sha256,
)
from ._v2 import DirectedCouplingEvidence

_FIELDS = {
    "schema",
    "version",
    "producer",
    "coupling",
    "receipt",
    "executable",
    "bundle_identity",
}


@dataclass(frozen=True)
class CompilationEvidenceBundleV5:
    producer: str
    coupling: CouplingEvidence | DirectedCouplingEvidence
    receipt: str
    executable: str
    bundle_identity: str = ""
    version: str = "5.0"

    def __post_init__(self) -> None:
        if self.version != "5.0":
            raise ValueError("unsupported projected compilation evidence version")
        _bounded_string(self.producer, "compilation evidence producer")
        if not isinstance(self.coupling, (CouplingEvidence, DirectedCouplingEvidence)):
            raise TypeError("projected evidence requires a typed coupling")
        if type(self.receipt) is not str or not self.receipt:
            raise ValueError("projected evidence requires a receipt")
        _sha256(self.executable, "projected executable")
        identity = hashlib.sha256(
            _canonical_bytes(self._identity_payload())
        ).hexdigest()
        if self.bundle_identity and self.bundle_identity != identity:
            raise ValueError("bundle_identity does not match projected evidence")
        object.__setattr__(self, "bundle_identity", identity)
        if len(_canonical_bytes(self.to_dict())) > _MAX_BUNDLE_BYTES:
            raise ValueError("compilation evidence exceeds maximum UTF-8 bytes")

    def _identity_payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "version": self.version,
            "producer": self.producer,
            "coupling": self.coupling.to_dict(),
            "receipt": self.receipt,
            "executable": self.executable,
        }

    def to_dict(self) -> dict[str, object]:
        return self._identity_payload() | {"bundle_identity": self.bundle_identity}

    def to_json(self) -> str:
        return _canonical_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: object) -> CompilationEvidenceBundleV5:
        fields = _closed(payload, _FIELDS, "projected compilation evidence")
        if fields.pop("schema") != _SCHEMA:
            raise ValueError("invalid compilation evidence schema")
        coupling = fields["coupling"]
        if not isinstance(coupling, Mapping):
            raise TypeError("projected evidence coupling must be an object")
        fields["coupling"] = (
            DirectedCouplingEvidence.from_dict(coupling)
            if coupling.get("direction_semantics") == "directed_cx"
            else CouplingEvidence.from_dict(coupling)
        )
        return cls(**fields)
