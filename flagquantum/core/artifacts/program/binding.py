"""Circuit artifact scalar binding and lineage."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from ._shared import (
    ArtifactKind,
    _canonical_json_bytes,
    _parameter_names,
    _require_sha256,
)
from .v2 import (
    ProgramArtifactV2,
)


@dataclass(frozen=True)
class CircuitArtifactBindingResult:
    """In-process lineage evidence for one explicit circuit-artifact binding."""

    source_artifact_identity: str
    bound_artifact: ProgramArtifactV2
    parameter_names: tuple[str, ...]
    parameter_values: Mapping[str, int | float]
    binding_identity: str = ""

    def __post_init__(self) -> None:
        source_identity = _require_sha256(
            self.source_artifact_identity,
            owner="source_artifact_identity",
        )
        if not isinstance(self.bound_artifact, ProgramArtifactV2):
            raise TypeError("bound_artifact must be a ProgramArtifactV2")
        if (
            self.bound_artifact.kind is not ArtifactKind.CIRCUIT
            or self.bound_artifact.profile["name"] != "circuit-ir-1.0"
            or self.bound_artifact.parameter_schema["binding"] != "fully_bound"
            or self.bound_artifact.parameter_schema["parameters"]
        ):
            raise ValueError("bound_artifact must be a fully bound circuit-ir-1.0")
        names = tuple(self.parameter_names)
        if any(type(name) is not str or not name for name in names):
            raise ValueError("binding parameter_names must be sorted and unique")
        if names != tuple(sorted(set(names))):
            raise ValueError("binding parameter_names must be sorted and unique")
        if not isinstance(self.parameter_values, Mapping):
            raise TypeError("binding parameter_values must be a mapping")
        values = dict(self.parameter_values)
        if tuple(sorted(values)) != names:
            raise ValueError("binding parameter_values must match parameter_names")
        for name, value in values.items():
            if type(value) not in {int, float}:
                raise TypeError(
                    "binding parameter values must be Python int or float values"
                )
            if type(value) is float and not math.isfinite(value):
                raise ValueError(f"binding parameter value {name!r} must be finite")
        expected = _circuit_artifact_binding_identity(
            source_identity,
            self.bound_artifact.artifact_identity,
            values,
        )
        if self.binding_identity and self.binding_identity != expected:
            raise ValueError("binding_identity does not match binding lineage")
        object.__setattr__(self, "source_artifact_identity", source_identity)
        object.__setattr__(self, "parameter_names", names)
        object.__setattr__(
            self,
            "parameter_values",
            MappingProxyType({name: values[name] for name in names}),
        )
        object.__setattr__(self, "binding_identity", expected)


def _circuit_artifact_binding_identity(
    source_artifact_identity: str,
    bound_artifact_identity: str,
    parameter_values: Mapping[str, int | float],
) -> str:
    identity_payload = {
        "schema": "flagquantum.circuit_artifact_binding",
        "version": "1.0",
        "source_artifact_identity": source_artifact_identity,
        "bound_artifact_identity": bound_artifact_identity,
        "parameter_values": dict(parameter_values),
    }
    return hashlib.sha256(_canonical_json_bytes(identity_payload)).hexdigest()


def bind_circuit_artifact(
    artifact: ProgramArtifactV2,
    values: Mapping[str, int | float],
    *,
    producer: str,
) -> CircuitArtifactBindingResult:
    """Bind a symbolic circuit artifact using finite Python real scalars only."""

    from flagquantum.core.ir.circuit import CircuitIR
    from flagquantum.core.parameters import bind_parameter_value

    if not isinstance(artifact, ProgramArtifactV2):
        raise TypeError("circuit artifact binding requires a ProgramArtifactV2")
    if (
        artifact.kind is not ArtifactKind.CIRCUIT
        or artifact.profile["name"] != "circuit-ir-1.0"
    ):
        raise ValueError("circuit artifact binding requires profile circuit-ir-1.0")
    if artifact.parameter_schema["binding"] != "symbolic":
        raise ValueError("circuit artifact binding requires a symbolic artifact")
    if not isinstance(values, Mapping):
        raise TypeError("circuit artifact binding values must be a mapping")

    expected_names = tuple(artifact.parameter_schema["parameters"])
    if any(type(name) is not str or not name for name in values):
        raise TypeError("circuit artifact binding keys must be non-empty strings")
    provided_names = tuple(sorted(values))
    missing = tuple(name for name in expected_names if name not in values)
    extra = tuple(name for name in provided_names if name not in expected_names)
    if missing or extra:
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if extra:
            details.append("extra=" + ",".join(extra))
        raise ValueError("circuit artifact binding mismatch: " + "; ".join(details))

    normalized: dict[str, int | float] = {}
    for name in expected_names:
        value = values[name]
        if type(value) not in {int, float}:
            raise TypeError(
                "serialized circuit artifact bindings require Python int or float "
                f"values; {name!r} received {type(value).__name__}"
            )
        if type(value) is float and not math.isfinite(value):
            raise ValueError(f"circuit artifact binding {name!r} must be finite")
        normalized[name] = value

    if not isinstance(artifact.payload, Mapping):
        raise TypeError("circuit artifact payload must be a mapping")
    circuit = CircuitIR.from_dict(artifact.payload)
    bound_circuit = replace(
        circuit,
        instructions=tuple(
            replace(
                instruction,
                params=bind_parameter_value(instruction.params, normalized),
                matrix=bind_parameter_value(instruction.matrix, normalized),
            )
            for instruction in circuit.instructions
        ),
        observables=tuple(
            replace(
                observable,
                coefficient=bind_parameter_value(
                    observable.coefficient,
                    normalized,
                ),
            )
            for observable in circuit.observables
        ),
    )
    remaining = _parameter_names(bound_circuit)
    if remaining:
        raise ValueError(
            "circuit artifact binding left unbound parameter(s): "
            + ", ".join(remaining)
        )
    bound_artifact = ProgramArtifactV2.from_circuit_ir(
        bound_circuit,
        producer=producer,
    )
    return CircuitArtifactBindingResult(
        source_artifact_identity=artifact.artifact_identity,
        bound_artifact=bound_artifact,
        parameter_names=expected_names,
        parameter_values=normalized,
    )


CircuitArtifactBindingResult.__module__ = "flagquantum.core._artifacts"
bind_circuit_artifact.__module__ = "flagquantum.core._artifacts"
