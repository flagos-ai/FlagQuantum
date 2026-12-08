"""Provider-bound projected programs at the dynamic deployment entry."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime
from os import getpid
from threading import local
from typing import TYPE_CHECKING, Any, Protocol

from ...compiler.artifacts.artifact_compilation import (
    _read_bound_circuit_artifact,
    _resolve_circuit_artifact_lineage,
)
from ...compiler.artifacts.projected_feedback_handoff import (
    FeedbackCompilationArtifact,
    verify_feedback_compilation_artifact,
)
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
from ...core._artifacts import CircuitArtifactBindingResult, ProgramArtifactV2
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
    from ...dynamic import DynamicCircuit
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
class _CachedFeedbackView:
    view_hash: str
    conformance: _ValidatedUpstreamFeedbackDevice
    program_json: str
    source_proof: _ProjectedProgramRequirements


@dataclass
class _FeedbackViewScope:
    target: _ProjectedDynamicTarget
    pid: int | None
    entry: _CachedFeedbackView | None = None


_feedback_view_scope: ContextVar[_FeedbackViewScope | None] = ContextVar(
    "qualified_feedback_view_scope", default=None
)


@contextmanager
def _bind_feedback_view_scope(target: _ProjectedDynamicTarget | None) -> Iterator[None]:
    scope = None if target is None else _FeedbackViewScope(target, getpid())
    token = _feedback_view_scope.set(scope)
    try:
        yield
    finally:
        if scope is not None:
            scope.pid = None
            scope.entry = None
        _feedback_view_scope.reset(token)


def _active_feedback_view_scope(
    target: _ProjectedDynamicTarget,
) -> _FeedbackViewScope | None:
    scope = _feedback_view_scope.get()
    return (
        scope
        if scope is not None and scope.target is target and scope.pid == getpid()
        else None
    )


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
) -> CircuitIR:
    replay = conformance.replay
    return replace(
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
                **(
                    {"requested_initial_layout": replay.requested_initial_layout}
                    if replay.requested_initial_layout is not None
                    else {}
                ),
            },
        },
    )


def _validate_projected_feedback_source(
    source: CircuitIR,
    target: _ProjectedDynamicTarget,
) -> tuple[CouplingMap | DirectedCouplingMap, _ProjectedProgramRequirements]:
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
    _preflight_projected_feedback(target, source_proof)

    return coupling, source_proof


def _compile_projected_feedback(
    source: CircuitIR,
    target: _ProjectedDynamicTarget,
    initial_layout: tuple[int, ...] | None,
) -> tuple[_ValidatedUpstreamFeedbackDevice, _ProjectedProgramRequirements]:
    coupling, source_proof = _validate_projected_feedback_source(source, target)
    compiler = _prepare_projected_feedback(
        target.snapshot, coupling, target.evaluated_at
    )
    conformance = _compile_validated_upstream_feedback_device(
        source, compiler, initial_layout=initial_layout
    )
    return conformance, source_proof


def _preflight_projected_feedback(
    target: _ProjectedDynamicTarget, source_proof: _ProjectedProgramRequirements
) -> None:
    preflight = _evaluate_dynamic_remote_preflight(
        target=target.snapshot.target_identity.target_id,
        snapshot=target.snapshot,
        evaluated_at=target.evaluated_at,
        derive_requirements=lambda: source_proof.requirements,
    )
    if not preflight.compatible:
        raise CapabilityError(
            "projected_dynamic_source_preflight: " + ", ".join(preflight.blocker_codes)
        )


def _remember_projected_feedback_view(
    view: CircuitIR,
    target: _ProjectedDynamicTarget,
    conformance: _ValidatedUpstreamFeedbackDevice,
    source_proof: _ProjectedProgramRequirements,
) -> None:
    scope = _active_feedback_view_scope(target)
    if scope is not None:
        view_hash = view.content_hash
        if scope.entry is None or scope.entry.view_hash != view_hash:
            scope.entry = _CachedFeedbackView(
                view_hash,
                conformance,
                conformance.replay.program.to_json(),
                source_proof,
            )


def _resolve_projected_feedback(
    submitted: CircuitIR,
    target: _ProjectedDynamicTarget,
    target_qubits: Sequence[int] | None = None,
) -> tuple[CircuitIR, _ValidatedUpstreamFeedbackDevice, _ProjectedProgramRequirements]:
    source = _projected_feedback_source(submitted, target)
    requested = None if target_qubits is None else tuple(target_qubits)
    if requested is not None and any(type(slot) is not int for slot in requested):
        raise TypeError("target_qubits must contain integer physical slots")
    if source is submitted:
        conformance, source_proof = _compile_projected_feedback(
            source, target, requested
        )
        return source, conformance, source_proof

    envelope = submitted.metadata[_FEEDBACK_VIEW]
    stored = envelope.get("requested_initial_layout")
    if stored is not None and (
        not isinstance(stored, (tuple, list))
        or any(type(slot) is not int for slot in stored)
    ):
        raise CapabilityError("compiled feedback circuit has invalid layout evidence")
    layout = None if stored is None else tuple(stored)
    if requested is not None and requested != layout:
        raise CapabilityError(
            "target_qubits conflicts with the compiled feedback circuit"
        )

    scope = _active_feedback_view_scope(target)
    cached = None if scope is None else scope.entry
    view_hash = submitted.content_hash
    if cached is not None and cached.view_hash == view_hash:
        _preflight_projected_feedback(target, cached.source_proof)
        # CircuitIR exposes mutable instruction metadata. A caller can hold
        # the returned view or a package from a previous run, so reconstruct
        # the validated program from a private immutable copy of its bytes.
        replay = replace(
            cached.conformance.replay,
            program=CircuitIR.from_json(cached.program_json),
        )
        return source, replace(cached.conformance, replay=replay), cached.source_proof

    conformance, source_proof = _compile_projected_feedback(source, target, layout)
    verified = _projected_feedback_view(source, target, conformance)
    if verified.content_hash != view_hash:
        raise CapabilityError(
            "compiled feedback circuit does not match native source replay"
        )
    _remember_projected_feedback_view(verified, target, conformance, source_proof)
    return source, conformance, source_proof


def _create_projected_dynamic_deployment_package(
    circuit: (
        DynamicCircuit | CircuitIR | ProgramArtifactV2 | CircuitArtifactBindingResult
    ),
    target: _ProjectedDynamicTarget,
    *,
    name: str,
    shots: int,
    metadata: Mapping[str, Any] | None,
    target_qubits: Sequence[int] | None = None,
    compiled_artifact: FeedbackCompilationArtifact | None = None,
) -> _ProjectedDeploymentPackage:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("projected dynamic package requires a name")
    if compiled_artifact is not None:
        if not isinstance(circuit, (ProgramArtifactV2, CircuitArtifactBindingResult)):
            raise TypeError("compiled feedback deployment requires its source artifact")
        bound, _, _ = _resolve_circuit_artifact_lineage(circuit)
        source = _read_bound_circuit_artifact(bound)
        coupling, source_proof = _validate_projected_feedback_source(source, target)
        conformance = verify_feedback_compilation_artifact(
            compiled_artifact,
            circuit,
            target.snapshot,
            coupling,
            evaluated_at=target.evaluated_at,
            expected_initial_layout=(
                None if target_qubits is None else tuple(target_qubits)
            ),
        )
    else:
        if isinstance(circuit, (ProgramArtifactV2, CircuitArtifactBindingResult)):
            raise TypeError("feedback source artifact requires its compiled artifact")
        if isinstance(circuit, CircuitIR):
            ir = circuit.validate()
        else:
            from .deployment import _validate_deployment_builder

            _validate_deployment_builder(circuit)
            ir = circuit.to_ir()
        source, conformance, source_proof = _resolve_projected_feedback(
            ir, target, target_qubits
        )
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


def _run_projected_dynamic_deployment(
    circuit: (
        DynamicCircuit | CircuitIR | ProgramArtifactV2 | CircuitArtifactBindingResult
    ),
    target: _ProjectedDynamicTarget,
    *,
    name: str,
    shots: int,
    metadata: Mapping[str, Any] | None = None,
    target_qubits: Sequence[int] | None = None,
    compiled_artifact: FeedbackCompilationArtifact | None = None,
) -> ExecutionResult:
    if shots <= 0:
        raise ValueError("shots must be a positive integer")
    package = _create_projected_dynamic_deployment_package(
        circuit,
        target,
        name=name,
        shots=shots,
        metadata=metadata,
        target_qubits=target_qubits,
        compiled_artifact=compiled_artifact,
    )
    return target.adapter.run_attested(
        package, expected_producer_identity=package._identity
    )
