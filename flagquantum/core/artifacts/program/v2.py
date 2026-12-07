"""Version 2 program artifact envelope."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._shared import (
    _V2_FIELDS,
    _V2_MAX_CIRCUIT_PAYLOAD_ENTRIES,
    _V2_MAX_ENVELOPE_BYTES,
    _V2_MAX_PAYLOAD_BYTES,
    _V2_MAX_STRING_BYTES,
    _V2_PROFILES,
    PROGRAM_ARTIFACT_V2_VERSION,
    ArtifactKind,
    _canonical_json_bytes,
    _parameter_names,
    _profile,
    _reject_sensitive_v2,
    _require_sha256,
    _strict_fields,
    _strict_v2_value,
    _thaw_v2,
)


@dataclass(frozen=True)
class ProgramArtifactV2:
    """Approved v2 artifact envelope for circuits and static target text."""

    kind: ArtifactKind
    producer: str
    profile: Mapping[str, Any]
    payload: Mapping[str, Any] | str
    circuit_content_hash: str
    requirements: Any | None
    target: Mapping[str, Any] | None
    compilation: Mapping[str, Any] | None
    parameter_schema: Mapping[str, Any]
    result_schema: Mapping[str, Any] | None
    payload_sha256: str = ""
    artifact_identity: str = ""
    version: str = PROGRAM_ARTIFACT_V2_VERSION

    def __post_init__(self) -> None:
        from flagquantum.core.target_capabilities import RequirementSet

        from flagquantum.core.ir.circuit import (
            CircuitIR,
            _canonical_plain_sampling_payload,
        )

        if self.version != PROGRAM_ARTIFACT_V2_VERSION:
            raise ValueError(f"unsupported artifact envelope version {self.version!r}")
        if not isinstance(self.kind, ArtifactKind):
            raise TypeError("v2 artifact kind must be an ArtifactKind")
        if type(self.producer) is not str or not self.producer.strip():
            raise ValueError("v2 artifact producer must be a non-empty string")
        if len(self.producer.encode("utf-8")) > _V2_MAX_STRING_BYTES:
            raise ValueError("v2 artifact producer exceeds maximum string bytes")

        profile = _profile(self.profile)
        profile_name = str(profile["name"])
        is_circuit = profile_name == "circuit-ir-1.0"
        expected_kind = ArtifactKind.CIRCUIT if is_circuit else ArtifactKind.EXECUTABLE
        if self.kind is not expected_kind:
            raise ValueError(
                f"profile {profile_name!r} requires kind {expected_kind.value!r}"
            )

        circuit = None
        circuit_values = None
        if is_circuit:
            if not isinstance(self.payload, Mapping):
                raise TypeError("circuit-ir-1.0 payload must be a mapping")
            payload = _strict_v2_value(
                self.payload,
                owner="circuit payload",
                limit_strings=False,
                maximum_entries=_V2_MAX_CIRCUIT_PAYLOAD_ENTRIES,
            )
            circuit_values = _thaw_v2(payload)
            payload_bytes = _canonical_json_bytes(
                circuit_values, maximum_bytes=_V2_MAX_PAYLOAD_BYTES
            )
            if not _canonical_plain_sampling_payload(circuit_values):
                circuit = CircuitIR.from_dict(circuit_values)
                if circuit.to_dict() != circuit_values:
                    raise ValueError(
                        "circuit-ir-1.0 payload is not canonical CircuitIR"
                    )
        else:
            if type(self.payload) is not str or not self.payload:
                raise TypeError("executable artifact payload must be non-empty text")
            payload_bytes = self.payload.encode("utf-8")
            payload = self.payload
        if len(payload_bytes) > _V2_MAX_PAYLOAD_BYTES:
            raise ValueError("artifact payload exceeds maximum UTF-8 bytes")
        payload_digest = hashlib.sha256(payload_bytes).hexdigest()
        if self.payload_sha256 and self.payload_sha256 != payload_digest:
            raise ValueError("payload_sha256 does not match artifact payload")

        circuit_hash = _require_sha256(
            self.circuit_content_hash,
            owner="circuit_content_hash",
        )
        if is_circuit and circuit_hash != payload_digest:
            raise ValueError("circuit_content_hash does not match CircuitIR payload")

        parameter_schema = _strict_v2_value(
            self.parameter_schema,
            owner="parameter schema",
        )
        parameter_values = _strict_fields(
            _thaw_v2(parameter_schema),
            expected={"binding", "parameters"},
            owner="parameter schema",
        )
        binding = parameter_values["binding"]
        parameters = parameter_values["parameters"]
        if binding not in {"fully_bound", "symbolic"}:
            raise ValueError("parameter binding must be fully_bound or symbolic")
        if not isinstance(parameters, list) or any(
            type(name) is not str or not name for name in parameters
        ):
            raise TypeError("parameter schema parameters must be non-empty strings")
        if parameters != sorted(set(parameters)):
            raise ValueError("parameter schema parameters must be sorted and unique")

        if is_circuit:
            # The strictly checked plain sampling representation is fully bound.
            names = [] if circuit is None else list(_parameter_names(circuit))
            expected_binding = "symbolic" if names else "fully_bound"
            if parameters != names or binding != expected_binding:
                raise ValueError("parameter schema does not match CircuitIR payload")
            if any(
                item is not None
                for item in (
                    self.requirements,
                    self.target,
                    self.compilation,
                    self.result_schema,
                )
            ):
                raise ValueError(
                    "circuit-ir-1.0 requires null requirements, target, compilation, "
                    "and result_schema"
                )
            requirements = target = compilation = result_schema = None
        else:
            if binding != "fully_bound" or parameters:
                raise ValueError("executable artifacts must be fully bound")
            if not isinstance(self.requirements, RequirementSet):
                raise TypeError("executable artifacts require a Core RequirementSet")
            requirements = self.requirements
            target_values = _strict_fields(
                self.target,
                expected={"snapshot_id"},
                owner="artifact target",
            )
            _require_sha256(target_values["snapshot_id"], owner="target.snapshot_id")
            target = _strict_v2_value(target_values, owner="artifact target")
            compilation_values = _strict_fields(
                self.compilation,
                expected={
                    "target_legalization_identity",
                    "schedule_identity",
                    "emission_identity",
                    "conformance_identity",
                },
                owner="compilation identity",
            )
            for name, value in compilation_values.items():
                _require_sha256(value, owner=f"compilation.{name}")
            compilation = _strict_v2_value(
                compilation_values,
                owner="compilation identity",
            )
            result_values = _strict_fields(
                self.result_schema,
                expected={"kind", "wires", "shots_source"},
                owner="result schema",
            )
            wires = result_values["wires"]
            if (
                result_values["kind"] != "samples"
                or result_values["shots_source"] != "execution_request"
                or not isinstance(wires, list)
                or not wires
                or any(type(wire) is not int for wire in wires)
                or wires != list(range(len(wires)))
            ):
                raise ValueError(
                    "executable result schema requires dense full-register samples"
                )
            result_schema = _strict_v2_value(result_values, owner="result schema")

        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "payload", payload)
        object.__setattr__(self, "payload_sha256", payload_digest)
        object.__setattr__(self, "circuit_content_hash", circuit_hash)
        object.__setattr__(self, "requirements", requirements)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "compilation", compilation)
        object.__setattr__(self, "parameter_schema", parameter_schema)
        object.__setattr__(self, "result_schema", result_schema)

        body = (
            self._identity_payload(circuit_values=circuit_values)
            if type(self) is ProgramArtifactV2
            else self._identity_payload()
        )
        structured = {key: value for key, value in body.items() if key != "payload"}
        entry_counter = [1]
        _strict_v2_value(
            structured,
            owner="v2 artifact",
            counter=entry_counter,
        )
        _reject_sensitive_v2(structured, owner="v2 artifact")
        body_bytes = _canonical_json_bytes(body)
        expected_identity = hashlib.sha256(body_bytes).hexdigest()
        if self.artifact_identity and self.artifact_identity != expected_identity:
            raise ValueError("artifact_identity does not match canonical envelope")
        object.__setattr__(self, "artifact_identity", expected_identity)
        # The canonical envelope adds exactly one field to this nonempty
        # object. Reuse the bytes that supplied the identity digest.
        envelope_bytes = (
            len(body_bytes) + len(b',"artifact_identity":""') + len(expected_identity)
            if type(self) is ProgramArtifactV2
            else len(_canonical_json_bytes(self.to_dict()))
        )
        if envelope_bytes > _V2_MAX_ENVELOPE_BYTES:
            raise ValueError("artifact envelope exceeds maximum UTF-8 bytes")

    def _identity_payload(
        self,
        *,
        circuit_values: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        requirements = self.requirements
        return {
            "schema": "flagquantum.program_artifact",
            "version": self.version,
            "kind": self.kind.value,
            "producer": self.producer,
            "profile": _thaw_v2(self.profile),
            "payload": (
                _thaw_v2(self.payload) if circuit_values is None else circuit_values
            ),
            "payload_sha256": self.payload_sha256,
            "circuit_content_hash": self.circuit_content_hash,
            "requirements": (None if requirements is None else requirements.to_dict()),
            "target": _thaw_v2(self.target),
            "compilation": _thaw_v2(self.compilation),
            "parameter_schema": _thaw_v2(self.parameter_schema),
            "result_schema": _thaw_v2(self.result_schema),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._identity_payload(), "artifact_identity": self.artifact_identity}

    def to_json(self) -> str:
        return _canonical_json_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProgramArtifactV2":
        from flagquantum.core.target_capabilities import RequirementSet

        values = _strict_fields(
            payload,
            expected=_V2_FIELDS,
            owner="v2 program artifact",
        )
        if values["schema"] != "flagquantum.program_artifact":
            raise ValueError("invalid program artifact schema")
        if type(values["version"]) is not str:
            raise TypeError("v2 artifact version must be a string")
        if type(values["producer"]) is not str:
            raise TypeError("v2 artifact producer must be a string")
        requirements = values["requirements"]
        if requirements is not None:
            requirements = RequirementSet.from_dict(requirements)
        return cls(
            version=values["version"],
            kind=ArtifactKind(values["kind"]),
            producer=values["producer"],
            profile=values["profile"],
            payload=values["payload"],
            payload_sha256=values["payload_sha256"],
            circuit_content_hash=values["circuit_content_hash"],
            requirements=requirements,
            target=values["target"],
            compilation=values["compilation"],
            parameter_schema=values["parameter_schema"],
            result_schema=values["result_schema"],
            artifact_identity=values["artifact_identity"],
        )

    @classmethod
    def from_circuit_ir(cls, circuit_ir: Any, *, producer: str) -> "ProgramArtifactV2":
        from flagquantum.core.ir.circuit import CircuitIR

        if not isinstance(circuit_ir, CircuitIR):
            raise TypeError("circuit_ir must be a CircuitIR")
        names = _parameter_names(circuit_ir)
        payload = circuit_ir.to_dict()
        payload_bytes = _canonical_json_bytes(
            payload, maximum_bytes=_V2_MAX_PAYLOAD_BYTES
        )
        return cls(
            kind=ArtifactKind.CIRCUIT,
            producer=producer,
            profile=_V2_PROFILES["circuit-ir-1.0"],
            payload=payload,
            circuit_content_hash=hashlib.sha256(payload_bytes).hexdigest(),
            requirements=None,
            target=None,
            compilation=None,
            parameter_schema={
                "binding": "symbolic" if names else "fully_bound",
                "parameters": list(names),
            },
            result_schema=None,
        )


ProgramArtifactV2.__module__ = "flagquantum.core._artifacts"
