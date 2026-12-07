"""Offline remote admission for native feedback artifacts with projected readout."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from os import getpid
from threading import local
from typing import TYPE_CHECKING

from ...compiler.artifacts.routing_evidence import stable_payload_sha256
from ...compiler.artifacts.upstream_feedback_artifact import (
    _UpstreamFeedbackDeviceArtifact,
    _validate_replayed_feedback_device,
    _ValidatedUpstreamFeedbackDevice,
)
from ...compiler.topology.coupling import CouplingMap
from ...compiler.topology.directed_topology import DirectedCouplingMap
from ...compute.remote.package import CloudBackendProfile
from ...core.ir.circuit import CircuitIR
from ...core.target_capabilities import RequirementSet, TargetCapabilitySnapshot
from ...dynamic import DynamicCircuit
from ...errors import CapabilityError
from .remote_capabilities import _dynamic_remote_requirements_from_ir
from .remote_preflight import _evaluate_dynamic_remote_preflight

if TYPE_CHECKING:
    from ..results import ExecutionResult

_PACKAGE_SCHEMA = "flagquantum.experimental.projected_dynamic_package.v1"
_ATTESTED_PACKAGE_SCHEMA = "flagquantum.experimental.projected_dynamic_package.v2"
_projected_requirements_state = local()


def _projected_requirements(
    program: CircuitIR,
    *,
    role: str,
    requires_classical_readout: bool,
    admit_straight_line: bool = False,
) -> RequirementSet:
    circuit = DynamicCircuit.from_ir(program).to_ir()
    key = (
        getpid(),
        circuit.content_hash,
        requires_classical_readout,
        admit_straight_line,
    )
    previous: tuple[tuple[int, str, bool, bool], RequirementSet] | None = getattr(
        _projected_requirements_state, role, None
    )
    if previous is not None and previous[0] == key:
        return previous[1]
    requirements = _dynamic_remote_requirements_from_ir(
        circuit,
        require_mid_circuit_measurements=requires_classical_readout,
        admit_straight_line=admit_straight_line,
    )
    # Reuse only the result of the exact Program IR round trip. The target
    # decision and the receipt are still independently checked on each handoff.
    setattr(_projected_requirements_state, role, (key, requirements))
    return requirements


@dataclass(frozen=True)
class _ProjectedProgramRequirements:
    circuit_sha256: str
    requirements: RequirementSet

    def to_dict(self) -> dict[str, object]:
        return {
            "circuit_sha256": self.circuit_sha256,
            "requirements": self.requirements.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: object) -> _ProjectedProgramRequirements:
        if not isinstance(payload, dict) or set(payload) != {
            "circuit_sha256",
            "requirements",
        }:
            raise ValueError("invalid projected requirements proof")
        digest = payload["circuit_sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or set(digest) - set("0123456789abcdef")
        ):
            raise ValueError("invalid projected requirements circuit digest")
        return cls(digest, RequirementSet.from_dict(payload["requirements"]))


_RequirementProof = tuple[_ProjectedProgramRequirements, _ProjectedProgramRequirements]


@dataclass(frozen=True)
class _ProjectedDynamicAdmission:
    program: CircuitIR
    target_snapshot_id: str
    identity: str
    out_width: int
    classical_width: int
    defined_classical_bits: frozenset[int]
    requirement_proof: _RequirementProof | None = None

    def decode_row(
        self, out: str, classical: str
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Decode results already normalized by the provider to register-index order."""
        if (
            not isinstance(out, str)
            or not isinstance(classical, str)
            or len(out) != self.out_width
            or len(classical) != self.classical_width
            or set(out + classical) - {"0", "1"}
        ):
            raise ValueError("invalid projected dynamic result registers")
        return tuple(map(int, out)), tuple(
            int(value) if index in self.defined_classical_bits else -1
            for index, value in enumerate(classical)
        )


@dataclass(frozen=True)
class _ProjectedDynamicPackage:
    name: str
    shots: int
    artifact: _UpstreamFeedbackDeviceArtifact
    admission: _ProjectedDynamicAdmission

    @property
    def schema(self) -> str:
        return (
            _PACKAGE_SCHEMA
            if self.admission.requirement_proof is None
            else _ATTESTED_PACKAGE_SCHEMA
        )

    def _payload(self) -> dict[str, object]:
        proof = self.admission.requirement_proof
        payload: dict[str, object] = {
            "schema": self.schema,
            "name": self.name,
            "shots": self.shots,
            "admission_identity": self.admission.identity,
            "artifact": {
                "openqasm": self.artifact.openqasm,
                "receipt": self.artifact.receipt,
                "identity": self.artifact.identity,
            },
        }
        if proof is not None:
            payload["requirement_proof"] = {
                "source": proof[0].to_dict(),
                "physical": proof[1].to_dict(),
            }
        return payload

    @cached_property
    def identity(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @cached_property
    def _encoded(self) -> str:
        return json.dumps(
            self._payload(), allow_nan=False, separators=(",", ":"), sort_keys=True
        )

    def to_json(self) -> str:
        return self._encoded

    def decode_row(
        self,
        package_identity: str,
        out: str,
        classical: str,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Associate a normalized provider row with the admitted job."""
        if package_identity != self.identity:
            raise ValueError("projected dynamic result belongs to a different package")
        return self.admission.decode_row(out, classical)

    def decode_result(
        self,
        payload: Mapping[str, object],
        *,
        expected_job_id: str,
    ) -> ExecutionResult:
        """Read paired registers from a submission adapter's normalized shot rows."""
        import torch

        from ..results import ExecutionResult, MeasurementResult

        if (
            not isinstance(expected_job_id, str)
            or not expected_job_id.strip()
            or payload.get("job_id") != expected_job_id
            or payload.get("package_identity") != self.identity
        ):
            raise ValueError(
                "projected dynamic result belongs to a different submission"
            )
        rows = payload.get("rows")
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise ValueError("projected dynamic result requires paired shot rows")
        if len(rows) != self.shots:
            raise ValueError(
                "projected dynamic result shot count does not match its package"
            )
        samples, classical_bits = [], []
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != {"out", "c"}:
                raise ValueError("projected dynamic shot requires out and c registers")
            sample, classical = self.admission.decode_row(row["out"], row["c"])
            samples.append(sample)
            classical_bits.append(classical)

        sample_tensor = torch.tensor(samples, dtype=torch.int64)
        measurements = [
            MeasurementResult(
                "sample",
                tuple(range(self.admission.out_width)),
                sample_tensor,
                shots=self.shots,
                metadata={"stage": "final"},
            )
        ]
        if self.admission.classical_width:
            measurements.append(
                MeasurementResult(
                    "mid_circuit_measurement",
                    tuple(range(self.admission.classical_width)),
                    torch.tensor(classical_bits, dtype=torch.int64),
                    shots=self.shots,
                )
            )
        return ExecutionResult(
            samples=sample_tensor,
            measurements=tuple(measurements),
            runtime={"mode": "provider_mid_circuit_measurement", "shots": self.shots},
            provenance={
                "provider_job_id": expected_job_id,
                "projected_package_identity": self.identity,
                "target_snapshot_id": self.admission.target_snapshot_id,
            },
        )


def _seal_projected_dynamic_package(
    artifact: _UpstreamFeedbackDeviceArtifact,
    source: CircuitIR,
    backend: CloudBackendProfile,
    snapshot: TargetCapabilitySnapshot,
    *,
    name: str,
    provider_legality: Mapping[str, object],
    shots: int,
    evaluated_at: datetime | None = None,
    attest_requirements: bool = False,
    local_conformance: _ValidatedUpstreamFeedbackDevice | None = None,
    local_source_requirements: _ProjectedProgramRequirements | None = None,
) -> _ProjectedDynamicPackage:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("projected dynamic package requires a name")
    admission = _admit_projected_dynamic_device(
        artifact,
        source,
        backend,
        snapshot,
        provider_legality=provider_legality,
        shots=shots,
        evaluated_at=evaluated_at,
        capture_requirement_proof=attest_requirements,
        local_conformance=local_conformance,
        local_source_requirements=local_source_requirements,
    )
    return _ProjectedDynamicPackage(name, shots, artifact, admission)


def _read_projected_dynamic_package(
    encoded: str,
    expected_identity: str,
    source: CircuitIR,
    backend: CloudBackendProfile,
    snapshot: TargetCapabilitySnapshot,
    *,
    provider_legality: Mapping[str, object],
    evaluated_at: datetime | None = None,
    trust_producer_requirement_proof: bool = False,
) -> _ProjectedDynamicPackage:
    """Re-admit a package against a separately trusted identity and provider decision.

    Only a caller that authenticated the package identity as coming from the
    admitting producer may reuse its requirements proof. A digest calculated
    from the submitted transport bytes is not that authentication.
    """
    if hashlib.sha256(encoded.encode("utf-8")).hexdigest() != expected_identity:
        raise ValueError("projected dynamic package identity mismatch")
    fields = json.loads(encoded)
    if not isinstance(fields, dict) or fields.get("schema") not in (
        _PACKAGE_SCHEMA,
        _ATTESTED_PACKAGE_SCHEMA,
    ):
        raise ValueError("unsupported projected dynamic package")
    attested = fields["schema"] == _ATTESTED_PACKAGE_SCHEMA
    expected_fields = {"schema", "name", "shots", "admission_identity", "artifact"}
    if attested:
        expected_fields.add("requirement_proof")
    if set(fields) != expected_fields:
        raise ValueError("invalid projected dynamic package fields")
    name = fields["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("projected dynamic package requires a name")
    artifact = fields["artifact"]
    if (
        not isinstance(artifact, dict)
        or set(artifact) != {"openqasm", "receipt", "identity"}
        or any(not isinstance(value, str) for value in artifact.values())
    ):
        raise ValueError("invalid projected dynamic package artifact")
    proof = None
    if attested and trust_producer_requirement_proof:
        wire_proof = fields["requirement_proof"]
        if not isinstance(wire_proof, dict) or set(wire_proof) != {
            "source",
            "physical",
        }:
            raise ValueError("invalid projected requirements proof")
        proof = (
            _ProjectedProgramRequirements.from_dict(wire_proof["source"]),
            _ProjectedProgramRequirements.from_dict(wire_proof["physical"]),
        )
    device = _UpstreamFeedbackDeviceArtifact(**artifact)
    admission = _admit_projected_dynamic_device(
        device,
        source,
        backend,
        snapshot,
        provider_legality=provider_legality,
        shots=fields["shots"],
        evaluated_at=evaluated_at,
        capture_requirement_proof=attested,
        trusted_requirement_proof=proof,
    )
    package = _ProjectedDynamicPackage(name, fields["shots"], device, admission)
    if package.to_json() != encoded:
        raise ValueError("projected dynamic package admission mismatch")
    return package


def _admit_projected_dynamic_device(
    artifact: _UpstreamFeedbackDeviceArtifact,
    source: CircuitIR,
    backend: CloudBackendProfile,
    snapshot: TargetCapabilitySnapshot,
    *,
    provider_legality: Mapping[str, object],
    shots: int,
    evaluated_at: datetime | None = None,
    capture_requirement_proof: bool = False,
    trusted_requirement_proof: _RequirementProof | None = None,
    local_conformance: _ValidatedUpstreamFeedbackDevice | None = None,
    local_source_requirements: _ProjectedProgramRequirements | None = None,
) -> _ProjectedDynamicAdmission:
    """Bind a provider adapter's verified decision to one replayed device payload."""
    target = f"{backend.provider.lower()}:{backend.name}"
    coupling = backend.coupling_map
    if (
        not isinstance(coupling, (CouplingMap, DirectedCouplingMap))
        or coupling.n_qubits != backend.n_qubits
        or not backend.supports_openqasm
        or not backend.supports_dynamic_circuits
        or (backend.dynamic_dialect or "openqasm3") != "openqasm3"
        or snapshot.target_identity.target_id != target
        or type(shots) is not int
        or shots <= 0
    ):
        raise CapabilityError("projected_dynamic_target_incompatible")
    if (
        provider_legality.get("provider_legality") != "accepted"
        or provider_legality.get("blockers") not in ([], ())
        or provider_legality.get("physical_mapping_binding")
        != "provider_precompiled_program"
        or provider_legality.get("target") != target
        or provider_legality.get("snapshot_id") != snapshot.snapshot_id
        or provider_legality.get("receipt_identity") != artifact.identity
        or provider_legality.get("program_sha256")
        != hashlib.sha256(artifact.openqasm.encode("utf-8")).hexdigest()
        or type(provider_legality.get("shots")) is not int
        or provider_legality["shots"] != shots
    ):
        raise CapabilityError("projected_dynamic_provider_binding_mismatch")

    if local_conformance is None:
        validated = _validate_replayed_feedback_device(
            artifact,
            source,
            snapshot,
            coupling,
            evaluated_at=evaluated_at,
        )
    else:
        # The sender just parsed and checked the exact text it is now sealing.
        # Wire readers always take the independent parsing path above.
        local_conformance.bind(
            artifact, source, snapshot, coupling, evaluated_at=evaluated_at
        )
        validated = local_conformance
    replay = validated.replay
    classical_width = validated.classical_width
    if replay.branch_traces is None:
        raise CapabilityError("projected_dynamic_branch_evidence_required")
    if backend.basis_gates:
        basis = {*backend.basis_gates, "measure", "reset", "classical_xor"}
        if any(op.name not in basis for op in replay.program.instructions):
            raise CapabilityError("projected_dynamic_backend_basis_mismatch")
    if (
        backend.max_classical_bits is not None
        and classical_width + source.n_wires > backend.max_classical_bits
    ):
        raise CapabilityError("projected_dynamic_classical_capacity_exceeded")
    result_layout = provider_legality.get("result_layout")
    if (
        not isinstance(result_layout, Mapping)
        or type(result_layout.get("out_width")) is not int
        or type(result_layout.get("c_width")) is not int
        or result_layout
        != {
            "bit_order": "ascending_register_index",
            "out_width": source.n_wires,
            "c_width": classical_width,
        }
    ):
        raise CapabilityError("projected_dynamic_result_layout_unqualified")

    # Routing can change the gate names under a condition. Check the actual
    # physical program against the same snapshot as the source.
    captured = []
    decisions = []
    for index, (role, program) in enumerate(
        (("source", source), ("physical", replay.program))
    ):
        proof = local_source_requirements if role == "source" else None
        if trusted_requirement_proof is not None:
            proof = trusted_requirement_proof[index]
        if proof is None:
            requirements = _projected_requirements(
                program,
                role=role,
                requires_classical_readout=classical_width > 0,
                admit_straight_line=local_conformance is not None,
            )
        else:
            circuit_hash = (
                validated.source_hash if role == "source" else program.content_hash
            )
            if proof.circuit_sha256 != circuit_hash:
                raise CapabilityError(
                    "projected_dynamic_requirement_proof_circuit_mismatch"
                )
            requirements = proof.requirements
        if capture_requirement_proof and trusted_requirement_proof is None:
            if proof is None:
                circuit_hash = (
                    validated.source_hash if role == "source" else program.content_hash
                )
                proof = _ProjectedProgramRequirements(circuit_hash, requirements)
            captured.append(proof)

        def derive_requirements(value: RequirementSet = requirements) -> RequirementSet:
            return value

        decisions.append(
            _evaluate_dynamic_remote_preflight(
                target=target,
                snapshot=snapshot,
                evaluated_at=evaluated_at,
                derive_requirements=derive_requirements,
            )
        )
    for decision in decisions:
        if not decision.compatible:
            if any(
                code.endswith(":dynamic.classical_assignments")
                for code in decision.blocker_codes
            ):
                raise CapabilityError(
                    "projected_dynamic_provider_classical_assignments_unqualified: "
                    + ", ".join(decision.blocker_codes)
                )
            raise CapabilityError(
                "projected_dynamic_capability_mismatch: "
                + ", ".join(decision.blocker_codes)
            )
    identity = stable_payload_sha256(
        {
            "target": target,
            "snapshot": snapshot.snapshot_id,
            "receipt": artifact.identity,
            "requirements": [decision.requirement_set_id for decision in decisions],
            "provider": stable_payload_sha256(dict(provider_legality)),
        }
    )
    written = frozenset(
        op.metadata["classical_bit"]
        for op in replay.program.instructions
        if op.name in {"measure", "classical_xor"}
    )
    requirement_proof = trusted_requirement_proof
    if capture_requirement_proof and requirement_proof is None:
        requirement_proof = (captured[0], captured[1])
    return _ProjectedDynamicAdmission(
        replay.program,
        snapshot.snapshot_id,
        identity,
        source.n_wires,
        classical_width,
        written,
        requirement_proof,
    )
