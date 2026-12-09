"""Private source and layout evidence for the upstream terminal-sampling preset."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite

from ...core._artifacts import CircuitArtifactBindingResult, ProgramArtifactV2
from ...core.artifacts.program._shared import _canonical_json_bytes, _thaw_v2
from ...core.ir.circuit import CircuitIR, _canonical_plain_sampling_payload
from ...core.target_capabilities import TargetCapabilitySnapshot
from ...errors import CompilationError
from ..formats.target_emission import TargetEmissionResult
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from .artifact_compilation import (
    ArtifactCompilationError,
    _read_bound_circuit_artifact,
    _resolve_circuit_artifact_lineage,
    _validate_bound_circuit_artifact,
)
from .target_conformance import TargetConformanceResult, _parse_openqasm
from .upstream_static_compilation import (
    _legalize_upstream_output,
    _PreparedUpstreamCompiler,
    _upstream_sample_program,
    _upstream_target_basis,
    _UpstreamSampleCompilation,
    _validate_upstream_sample_source,
)

_SCHEMA = "flagquantum.experimental.upstream_sample_device.v1"
_BOUND_SCHEMA = "flagquantum.experimental.upstream_sample_device.v2"
_EVIDENCE_SCHEMA = "flagquantum.experimental.upstream_sample_device.v3"


@dataclass(frozen=True)
class _UpstreamSampleDeviceArtifact:
    openqasm: str
    receipt: str

    @property
    def identity(self) -> str:
        return _digest(self.receipt)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _layout(slots: object, logical_width: int, physical_width: int) -> tuple[int, ...]:
    if (
        not isinstance(slots, list)
        or len(slots) != logical_width
        or any(
            type(slot) is not int or not 0 <= slot < physical_width for slot in slots
        )
        or len(set(slots)) != logical_width
    ):
        raise ValueError("invalid sample placement")
    return tuple(slots)


def _sample_replay_source(artifact: ProgramArtifactV2) -> tuple[CircuitIR, str]:
    """Read the source header and verify its binding to the full canonical word."""
    canonical = _canonical_sample_source(artifact)
    if canonical is not None:
        header, source_hash, _ = canonical
        return header, source_hash
    logical = _read_bound_circuit_artifact(artifact)
    return logical, logical.content_hash


def _canonical_sample_source(
    artifact: ProgramArtifactV2,
) -> tuple[CircuitIR, str, Sequence[Mapping[str, object]]] | None:
    """Snapshot and verify canonical source bytes before native ingestion."""
    if type(artifact) is ProgramArtifactV2:
        payload = _thaw_v2(_validate_bound_circuit_artifact(artifact))
        if _canonical_plain_sampling_payload(payload):
            source_hash = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
            if source_hash != artifact.circuit_content_hash:
                raise ArtifactCompilationError(
                    "circuit artifact content does not match circuit_content_hash"
                )
            return (
                CircuitIR.from_dict({**payload, "instructions": []}),
                source_hash,
                payload["instructions"],
            )
    return None


def _encode_sample_receipt(
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    compiled: _UpstreamSampleCompilation,
    coupling: CouplingMap | DirectedCouplingMap,
    seed: int,
    requested_initial_layout: tuple[int, ...] | None,
    *,
    evidence: tuple[TargetEmissionResult, TargetConformanceResult] | None = None,
) -> str:
    legal = compiled.legalization
    physical_hash = legal.program.content_hash
    payload_hash = _digest(compiled.openqasm)
    circuit_artifact, source_identity, binding_identity = (
        _resolve_circuit_artifact_lineage(source)
    )
    binding_fields = {}
    if binding_identity is not None:
        binding_fields = {
            "circuit_artifact": circuit_artifact.artifact_identity,
            "binding_identity": binding_identity,
        }
    schema = _SCHEMA if binding_identity is None else _BOUND_SCHEMA
    evidence_fields = {}
    if evidence is not None:
        schema = _EVIDENCE_SCHEMA
        emission, conformance = evidence
        if (
            emission.source_circuit_hash != physical_hash
            or emission.payload_sha256 != payload_hash
            or emission.target_snapshot_id != legal.target_snapshot_id
            or emission.target_legalization_identity != legal.legalization_identity
            or emission.schedule_identity != legal.schedule.schedule_identity
            or conformance.emission_identity != emission.emission_identity
        ):
            raise ArtifactCompilationError(
                "upstream sample emission chain does not match legalization"
            )
        evidence_fields = {
            "emission": emission.emission_identity,
            "conformance": conformance.conformance_identity,
            "reconstructed_circuit": conformance.reconstructed_circuit_hash,
        }
    return json.dumps(
        {
            "schema": schema,
            "preset": "qiskit-2.6.2-level-2",
            "source_artifact": source_identity,
            **binding_fields,
            "source_circuit": compiled.source_content_hash,
            "target": legal.target_snapshot_id,
            "topology": coupling.topology_identity,
            "initial_state": "zero",
            "seed": seed,
            "requested_initial_layout": requested_initial_layout,
            "initial_layout": compiled.initial_layout,
            "final_layout": compiled.final_layout,
            "logical_width": len(compiled.initial_layout),
            "physical_width": legal.program.n_wires,
            "phase": compiled.upstream_global_phase,
            "physical_program": physical_hash,
            "legalization": legal.legalization_identity,
            "schedule": legal.schedule.schedule_identity,
            "openqasm_sha256": payload_hash,
            **evidence_fields,
        },
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _compile_upstream_sample_device(
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    compiler: _PreparedUpstreamCompiler,
    *,
    seed: int = 19,
    initial_layout: tuple[int, ...] | None = None,
) -> _UpstreamSampleDeviceArtifact:
    """Compile a bound source artifact and seal the device word and result order."""
    circuit_artifact, _, _ = _resolve_circuit_artifact_lineage(source)
    program = _read_bound_circuit_artifact(circuit_artifact)
    compiled = compiler.compile_samples(
        program, seed=seed, initial_layout=initial_layout
    )
    return _seal_upstream_sample_device(
        source,
        compiled,
        compiler.coupling,
        seed=seed,
        initial_layout=initial_layout,
    )


def _seal_upstream_sample_device(
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    compiled: _UpstreamSampleCompilation,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    seed: int,
    initial_layout: tuple[int, ...] | None = None,
) -> _UpstreamSampleDeviceArtifact:
    circuit_artifact, _, _ = _resolve_circuit_artifact_lineage(source)
    if circuit_artifact.circuit_content_hash != compiled.source_content_hash:
        raise ArtifactCompilationError(
            "upstream sample compilation source does not match artifact"
        )
    receipt = _encode_sample_receipt(
        source,
        compiled,
        coupling,
        seed,
        initial_layout,
        evidence=compiled.device_evidence,
    )
    return _UpstreamSampleDeviceArtifact(compiled.openqasm, receipt)


def _verify_upstream_sample_recompilation(
    artifact: _UpstreamSampleDeviceArtifact,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    compiler: _PreparedUpstreamCompiler,
    *,
    seed: int = 19,
    initial_layout: tuple[int, ...] | None = None,
) -> _UpstreamSampleCompilation:
    """Verify a receipt by rerunning the pinned native preset on trusted inputs."""
    circuit_artifact, _, _ = _resolve_circuit_artifact_lineage(source)
    program = _read_bound_circuit_artifact(circuit_artifact)
    # Reproduce the earlier ranking only for cold verification of a receipt
    # that did not match the final-resource comparison on the same pipeline.
    rankings = (
        ((True, True), (True, False), (False, True))
        if initial_layout is None and set(compiler.basis) == {"rx", "rz", "cz"}
        else ((True, True),)
    )
    for prefer_entangling_depth, verify_entangling_depth in rankings:
        compiled = compiler.compile_samples(
            program,
            seed=seed,
            initial_layout=initial_layout,
            prefer_entangling_depth=prefer_entangling_depth,
            verify_entangling_depth=verify_entangling_depth,
        )
        if artifact.openqasm != compiled.openqasm:
            continue
        if artifact.receipt == _encode_sample_receipt(
            source,
            compiled,
            compiler.coupling,
            seed,
            initial_layout,
            evidence=compiled.device_evidence,
        ) or artifact.receipt == _encode_sample_receipt(
            source, compiled, compiler.coupling, seed, initial_layout
        ):
            return compiled
    raise ArtifactCompilationError(
        "upstream sample receipt does not match native recompilation"
    )


def _replay_upstream_sample_device(
    artifact: _UpstreamSampleDeviceArtifact,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    expected_identity: str,
    evaluated_at: datetime | None = None,
) -> _UpstreamSampleCompilation:
    """Replay an already trusted receipt without requiring the native compiler.

    The trusted identity binds the compiler output to its source and target.
    Operator equivalence to the source requires an independent check.
    """
    if artifact.identity != expected_identity:
        raise ArtifactCompilationError("upstream sample receipt identity mismatch")
    try:
        fields = json.loads(artifact.receipt)
        if not isinstance(fields, dict) or fields.get("schema") not in (
            _SCHEMA,
            _BOUND_SCHEMA,
            _EVIDENCE_SCHEMA,
        ):
            raise ValueError("unsupported upstream sample receipt")
        circuit_artifact, source_identity, binding_identity = (
            _resolve_circuit_artifact_lineage(source)
        )
        if (
            fields.get("source_artifact") != source_identity
            or fields.get("binding_identity") != binding_identity
            or (
                binding_identity is not None
                and fields.get("circuit_artifact") != circuit_artifact.artifact_identity
            )
            or fields.get("target") != snapshot.snapshot_id
            or fields.get("topology") != coupling.topology_identity
            or fields.get("openqasm_sha256") != _digest(artifact.openqasm)
        ):
            raise ValueError("upstream sample receipt binding mismatch")
        seed, phase = fields["seed"], fields["phase"]
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("invalid upstream sample seed")
        if type(phase) is not float or not isfinite(phase):
            raise ValueError("invalid upstream sample phase")

        logical, source_hash = _sample_replay_source(circuit_artifact)
        _validate_upstream_sample_source(logical)
        basis = _upstream_target_basis(snapshot, coupling, evaluated_at)
        width = coupling.n_qubits
        initial = _layout(fields["initial_layout"], logical.n_wires, width)
        final = _layout(fields["final_layout"], logical.n_wires, width)
        raw_requested = fields["requested_initial_layout"]
        requested = (
            None
            if raw_requested is None
            else _layout(raw_requested, logical.n_wires, width)
        )
        if requested is not None and requested != initial:
            raise ValueError("upstream sample did not retain the requested layout")
        template = _upstream_sample_program(logical, width, final, ())
        parsed = _parse_openqasm(
            artifact.openqasm,
            profile="openqasm-3.0",
            template=template,
            result_wires=final,
        )
        if any(
            op.name not in basis
            or len(op.wires) != (2 if op.name in ("cx", "cz") else 1)
            or (len(op.wires) == 2 and not coupling.has_edge(*op.wires))
            for op in parsed.instructions
        ):
            raise ValueError("upstream sample gate violates target topology or basis")
        physical = replace(template, instructions=parsed.instructions)
        legalization = _legalize_upstream_output(physical, snapshot, evaluated_at)
        compiled = _UpstreamSampleCompilation(
            source_hash,
            initial,
            final,
            phase,
            legalization,
            artifact.openqasm,
        )
        evidence = (
            compiled._evidence_from_replay(parsed)
            if fields["schema"] == _EVIDENCE_SCHEMA
            else None
        )
        if artifact.receipt != _encode_sample_receipt(
            source,
            compiled,
            coupling,
            seed,
            requested,
            evidence=evidence,
        ):
            raise ValueError("upstream sample receipt binding mismatch")
        if evidence is not None:
            # The strict parse just derived the same checked emission and
            # conformance records as the lazily evaluated property.
            object.__setattr__(compiled, "device_evidence", evidence)
    except (CompilationError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise ArtifactCompilationError(
            f"invalid upstream sample artifact: {error}"
        ) from error
    return compiled
