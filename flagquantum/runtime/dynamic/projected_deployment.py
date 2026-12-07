"""Provider-bound projected programs at the dynamic deployment entry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from os import getpid
from threading import local
from typing import TYPE_CHECKING, Any, Protocol

from ...compiler.artifacts.upstream_feedback_artifact import (
    _compile_validated_upstream_feedback_device,
    _ValidatedUpstreamFeedbackDevice,
)
from ...compiler.artifacts.upstream_static_compilation import (
    _prepare_upstream_compiler,
    _PreparedUpstreamCompiler,
)
from ...compiler.construction.circuit import instruction_parameter_names
from ...compiler.topology.coupling import CouplingMap
from ...compiler.topology.directed_topology import DirectedCouplingMap
from ...compute.remote.package import CloudBackendProfile, DeploymentPackage
from ...core.classical.control import validate_classical_control
from ...core.ir.circuit import CircuitIR
from ...core.target_capabilities import TargetCapabilitySnapshot
from ...errors import CapabilityError
from .projected_remote import (
    _projected_requirements,
    _ProjectedDynamicPackage,
    _ProjectedProgramRequirements,
    _read_projected_dynamic_package,
    _seal_projected_dynamic_package,
)
from .remote_preflight import _evaluate_dynamic_remote_preflight

if TYPE_CHECKING:
    from ..results import ExecutionResult

_prepared_feedback_state = local()
_FEEDBACK_VIEW = "org.flagquantum.target-feedback-compilation-v1"


def _prepare_projected_feedback(
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    evaluated_at: datetime | None,
) -> _PreparedUpstreamCompiler:
    # Compilation resources are mutable and confined to the calling thread.
    key = (getpid(), snapshot.snapshot_id, coupling.topology_identity, evaluated_at)
    previous: (
        tuple[tuple[int, str, str, datetime | None], _PreparedUpstreamCompiler] | None
    ) = getattr(_prepared_feedback_state, "compiler", None)
    if previous is not None and previous[0] == key:
        return previous[1]
    compiler = _prepare_upstream_compiler(
        snapshot, coupling, evaluated_at=evaluated_at, feedback=True
    )
    _prepared_feedback_state.compiler = key, compiler
    return compiler


class _ProjectedDynamicAdapter(Protocol):
    def preview(
        self,
        program: str,
        *,
        profile: CloudBackendProfile,
        snapshot: TargetCapabilitySnapshot,
        receipt_identity: str,
        logical_width: int,
        shots: int,
    ) -> Mapping[str, object]:
        """Check provider legality without creating a job."""
        ...

    def run_attested(
        self,
        package: _ProjectedDeploymentPackage,
        *,
        expected_producer_identity: str,
    ) -> ExecutionResult: ...


@dataclass(frozen=True)
class _ProjectedDynamicTarget:
    """A target qualified by the adapter that will handle its paired registers."""

    profile: CloudBackendProfile
    snapshot: TargetCapabilitySnapshot
    adapter: _ProjectedDynamicAdapter
    evaluated_at: datetime | None = None


@dataclass(frozen=True)
class _ProjectedDeploymentPackage(DeploymentPackage):
    """The projected ABI uses its own sealed wire and trusted readback context."""

    _encoded: str = field(repr=False, kw_only=True)
    _identity: str = field(repr=False, kw_only=True)
    _source: CircuitIR = field(repr=False, kw_only=True)
    _target: _ProjectedDynamicTarget = field(repr=False, kw_only=True)
    _provider_legality: Mapping[str, object] = field(repr=False, kw_only=True)

    def _read_for_adapter(
        self,
        adapter: _ProjectedDynamicAdapter,
        *,
        expected_producer_identity: str | None = None,
    ) -> _ProjectedDynamicPackage:
        if adapter is not self._target.adapter:
            raise CapabilityError("projected_dynamic_deployment_adapter_mismatch")
        # The ordinary artifact view is not an authority on who issued its hash.
        expected_identity = (
            self._identity
            if expected_producer_identity is None
            else expected_producer_identity
        )
        verified = _read_projected_dynamic_package(
            self._encoded,
            expected_identity,
            self._source,
            self._target.profile,
            self._target.snapshot,
            provider_legality=self._provider_legality,
            evaluated_at=self._target.evaluated_at,
            trust_producer_requirement_proof=expected_producer_identity is not None,
        )
        if (
            self.backend != self._target.profile
            or self.name != verified.name
            or self.shots != verified.shots
            or self.qasm_version != 3.0
            or self.qasm != verified.artifact.openqasm
            or self.ir != verified.admission.program
            or self._identity != verified.identity
        ):
            raise CapabilityError("projected_dynamic_deployment_view_mismatch")
        return verified


def _projected_feedback_source(
    circuit: CircuitIR, target: _ProjectedDynamicTarget
) -> CircuitIR:
    if _FEEDBACK_VIEW not in circuit.metadata:
        return circuit
    envelope = circuit.metadata[_FEEDBACK_VIEW]
    if (
        not isinstance(envelope, Mapping)
        or envelope.get("snapshot_id") != target.snapshot.snapshot_id
    ):
        raise CapabilityError(
            "compiled feedback circuit does not match the qualified target snapshot"
        )
    try:
        source = CircuitIR.from_dict(envelope["source"])
    except (KeyError, ValueError, TypeError) as exc:
        raise CapabilityError(
            "compiled feedback circuit has invalid source evidence"
        ) from exc
    if _FEEDBACK_VIEW in source.metadata:
        raise CapabilityError("compiled feedback circuit has nested source evidence")
    return source


def _projected_feedback_view(
    source: CircuitIR,
    target: _ProjectedDynamicTarget,
    conformance: _ValidatedUpstreamFeedbackDevice,
    submitted: CircuitIR,
) -> CircuitIR:
    replay = conformance.replay
    result = replace(
        replay.program,
        metadata={
            **replay.program.metadata,
            _FEEDBACK_VIEW: {
                "snapshot_id": target.snapshot.snapshot_id,
                "source": source.to_dict(),
                "source_content_hash": conformance.source_hash,
                "device_receipt_identity": conformance.artifact.identity,
                "initial_layout": replay.initial_layout,
                "final_layout": replay.final_layout,
                "branch_traces": replay.branch_traces,
            },
        },
    )
    if (
        _FEEDBACK_VIEW in submitted.metadata
        and submitted.content_hash != result.content_hash
    ):
        raise CapabilityError(
            "compiled feedback circuit does not match native source replay"
        )
    return result


def _compile_projected_feedback(
    source: CircuitIR,
    target: _ProjectedDynamicTarget,
) -> tuple[_ValidatedUpstreamFeedbackDevice, _ProjectedProgramRequirements]:
    profile, snapshot = target.profile, target.snapshot
    coupling = profile.coupling_map
    target_id = f"{profile.provider.lower()}:{profile.name}"
    if (
        not isinstance(coupling, (CouplingMap, DirectedCouplingMap))
        or not profile.supports_openqasm
        or not profile.supports_dynamic_circuits
        or (profile.dynamic_dialect or "openqasm3") != "openqasm3"
        or coupling.n_qubits != profile.n_qubits
        or snapshot.target_identity.target_id != target_id
        or source.n_wires > profile.n_qubits
    ):
        raise CapabilityError("projected_dynamic_target_incompatible")

    state_dimension = 2**source.n_wires
    if (
        source.shape not in ((state_dimension,), (1, state_dimension))
        or source.metadata.get("batch_size", 1) != 1
    ):
        raise ValueError("dynamic hardware deployment requires one circuit")
    if source.observables or source.measurements:
        raise CapabilityError("dynamic hardware output must be requested at execution")
    if instruction_parameter_names(source.instructions):
        raise ValueError("dynamic deployment requires all parameters to be bound")

    classical_width = validate_classical_control(
        source.instructions, n_qubits=source.n_wires
    )
    if (
        profile.max_classical_bits is not None
        and classical_width + source.n_wires > profile.max_classical_bits
    ):
        raise CapabilityError("projected_dynamic_classical_capacity_exceeded")
    source_proof = _ProjectedProgramRequirements(
        source.content_hash,
        _projected_requirements(
            source,
            role="source",
            requires_classical_readout=classical_width > 0,
            admit_straight_line=True,
        ),
    )
    preflight = _evaluate_dynamic_remote_preflight(
        target=target_id,
        snapshot=snapshot,
        evaluated_at=target.evaluated_at,
        derive_requirements=lambda: source_proof.requirements,
    )
    if not preflight.compatible:
        raise CapabilityError(
            "projected_dynamic_source_preflight: " + ", ".join(preflight.blocker_codes)
        )

    compiler = _prepare_projected_feedback(snapshot, coupling, target.evaluated_at)
    conformance = _compile_validated_upstream_feedback_device(source, compiler)
    return conformance, source_proof


def _create_projected_dynamic_deployment_package(
    source: CircuitIR,
    target: _ProjectedDynamicTarget,
    *,
    name: str,
    shots: int,
    metadata: Mapping[str, Any] | None,
) -> _ProjectedDeploymentPackage:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("projected dynamic package requires a name")
    submitted = source
    source = _projected_feedback_source(submitted, target)
    conformance, source_proof = _compile_projected_feedback(source, target)
    if _FEEDBACK_VIEW in submitted.metadata:
        _projected_feedback_view(source, target, conformance, submitted)
    profile, snapshot = target.profile, target.snapshot
    artifact = conformance.artifact
    legality = dict(
        target.adapter.preview(
            artifact.openqasm,
            profile=profile,
            snapshot=snapshot,
            receipt_identity=artifact.identity,
            logical_width=source.n_wires,
            shots=shots,
        )
    )
    sealed = _seal_projected_dynamic_package(
        artifact,
        source,
        profile,
        snapshot,
        name=name,
        shots=shots,
        provider_legality=legality,
        evaluated_at=target.evaluated_at,
        attest_requirements=True,
        local_conformance=conformance,
        local_source_requirements=source_proof,
    )
    return _ProjectedDeploymentPackage(
        name=sealed.name,
        ir=sealed.admission.program,
        qasm=sealed.artifact.openqasm,
        shots=sealed.shots,
        qasm_version=3.0,
        backend=profile,
        metadata={
            **dict(metadata or {}),
            "source": "flagquantum",
            "compiled": True,
            "dynamic_circuit": True,
            "dynamic_execution_semantics": "provider_mid_circuit_measurement",
            "dynamic_dialect": "openqasm3",
            "mid_circuit_measurements_returned": True,
            "target_provider": profile.provider,
            "target_backend": profile.name,
            "deployment_package_schema": sealed.schema,
        },
        _encoded=sealed.to_json(),
        _identity=sealed.identity,
        _source=source,
        _target=target,
        _provider_legality=legality,
    )
