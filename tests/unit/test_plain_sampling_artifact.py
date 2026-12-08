"""Differential checks for canonical circuit payload verification."""

import hashlib
import json
from dataclasses import replace
from typing import Any

import pytest

from flagquantum.compiler.artifacts.upstream_sample_artifact import (
    ArtifactCompilationError,
    _sample_replay_source,
)
from flagquantum.core._artifacts import ProgramArtifactV2
from flagquantum.core.ir import CircuitIR, Instruction, MeasurementNode
from flagquantum.core.ir import circuit as codec
from flagquantum.core.parameters import Parameter

pytestmark = pytest.mark.unit


def _source() -> CircuitIR:
    return CircuitIR(
        2,
        (Instruction("ry", (0,), {"theta": -0.0}), Instruction("cx", (0, 1))),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1)),),
        metadata={"batch": {"name": "phase", "sequence": (1, 2)}},
    )


def test_plain_sampling_artifact_matches_full_codec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    candidate = ProgramArtifactV2.from_circuit_ir(source, producer="codec-proof")
    header, digest = _sample_replay_source(candidate)
    assert header == replace(source, instructions=())
    assert digest == source.content_hash
    monkeypatch.setattr(
        codec, "_canonical_plain_sampling_payload", lambda payload: False
    )
    full = ProgramArtifactV2.from_circuit_ir(source, producer="codec-proof")
    assert candidate.to_json() == full.to_json()


def test_plain_sampling_construction_and_replay_only_decode_the_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = CircuitIR.from_dict
    decoded_instruction_counts: list[int] = []

    def decode(cls: type[CircuitIR], payload: dict[str, Any]) -> CircuitIR:
        decoded_instruction_counts.append(len(payload["instructions"]))
        return original(payload)

    monkeypatch.setattr(CircuitIR, "from_dict", classmethod(decode))
    artifact = ProgramArtifactV2.from_circuit_ir(_source(), producer="codec-proof")
    _sample_replay_source(artifact)
    assert decoded_instruction_counts == [0]


def test_plain_sampling_rejects_forged_wire_digest_and_uses_symbolic_fallback() -> None:
    source = _source()
    artifact = ProgramArtifactV2.from_circuit_ir(source, producer="codec-proof")
    body = artifact.to_dict()
    body["payload"]["instructions"][1]["opcode"] = "cnot"
    digest = hashlib.sha256(
        json.dumps(
            body["payload"],
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    body.update(
        payload_sha256=digest, circuit_content_hash=digest, artifact_identity=""
    )
    with pytest.raises(ValueError, match="not canonical CircuitIR"):
        ProgramArtifactV2.from_dict(body)
    object.__setattr__(artifact, "circuit_content_hash", "0" * 64)
    with pytest.raises(ArtifactCompilationError, match="content does not match"):
        _sample_replay_source(artifact)

    symbolic = replace(
        source, instructions=(Instruction("ry", (0,), {"theta": Parameter("t")}),)
    )
    bound_schema = ProgramArtifactV2.from_circuit_ir(
        symbolic, producer="codec-proof"
    ).parameter_schema
    assert bound_schema["binding"] == "symbolic" and bound_schema["parameters"] == (
        "t",
    )
