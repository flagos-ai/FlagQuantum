"""Target-scoped static compilation and execution through the stable facade."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from math import remainder, tau
from os import getpid
from typing import TYPE_CHECKING, Protocol

from ..compiler.artifacts.projected_handoff import (
    PROJECTED_TOPOLOGY,
    _check_freshness,
    _check_topology,
    _compile_projected_handoff,
    _prepared_target,
    _projected_handoff_identity,
    _record_projected_handoff_proof,
)
from ..compiler.artifacts.upstream_static_compilation import (
    _validate_upstream_sample_source,
)
from ..compiler.registers.primitives.global_phase import scalar_phase_ir
from ..core._artifacts import ProgramArtifactV2
from ..core.ir import CircuitIR, MeasurementNode
from ..core.measurement import OutputRequest
from ..errors import CapabilityError, ValidationError
from .projected_outputs import _project_execution_result, _projected_output

if TYPE_CHECKING:
    from ..compiler.artifacts.upstream_static_compilation import (
        _UpstreamSampleCompilation,
    )
    from ..compiler.topology.coupling import CouplingMap
    from ..compiler.topology.directed_topology import DirectedCouplingMap
    from ..compute.remote.validation import ArtifactDeploymentDryRun
    from ..core._artifacts import CircuitArtifactBindingResult, ProgramArtifactV3
    from ..core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
    from ..core.target_capabilities import TargetCapabilitySnapshot
    from .results import ExecutionResult


class _ProjectedStaticAdapter(Protocol):
    def run_admitted(
        self,
        request: ArtifactDeploymentDryRun,
        *,
        source: ProgramArtifactV2 | CircuitArtifactBindingResult,
        evidence: CompilationEvidenceBundleV5,
        name: str | None,
        expected_producer_identity: str,
    ) -> ExecutionResult: ...


@dataclass(frozen=True)
class _ProjectedStaticTarget:
    snapshot: TargetCapabilitySnapshot
    coupling: CouplingMap | DirectedCouplingMap
    adapter: _ProjectedStaticAdapter
    evaluated_at: datetime | None = None


@dataclass(frozen=True)
class _StaticSamplingProof:
    view_hash: str
    source: ProgramArtifactV2
    artifact: ProgramArtifactV3
    evidence: CompilationEvidenceBundleV5
    producer_identity: str


@dataclass
class _StaticTargetBinding:
    target: _ProjectedStaticTarget
    pid: int | None
    sampling_proof: _StaticSamplingProof | None = None
    unitary_view_hash: str | None = None


_bound_static_target: ContextVar[_StaticTargetBinding | None] = ContextVar(
    "qualified_projected_static_target",
    default=None,
)


@contextmanager
def _bind_qualified_projected_static_target(
    target: _ProjectedStaticTarget | None,
) -> Iterator[None]:
    if (
        target is not None
        and target.snapshot.extensions.get(PROJECTED_TOPOLOGY)
        != target.coupling.topology_identity
    ):
        raise CapabilityError(
            "projected static target topology does not match its snapshot"
        )
    binding = None if target is None else _StaticTargetBinding(target, getpid())
    token = _bound_static_target.set(binding)
    try:
        yield
    finally:
        if binding is not None:
            binding.pid = None
            binding.sampling_proof = None
            binding.unitary_view_hash = None
        _bound_static_target.reset(token)


def _resolve_qualified_projected_static_target(
    target: object,
) -> _ProjectedStaticTarget | None:
    binding = _bound_static_target.get()
    if binding is None or not isinstance(target, str):
        return None
    provider, delimiter, device = target.partition(":")
    identity = binding.target.snapshot.target_identity
    if (
        delimiter
        and f"{provider.lower()}:{device}" == identity.target_id
        and provider.lower() == identity.provider
    ):
        return binding.target
    return None


def _sampling_source(program: CircuitIR) -> CircuitIR:
    if program.measurements:
        return program
    return replace(
        program,
        measurements=(MeasurementNode("samples", tuple(range(program.n_wires))),),
    )


def _build_projected_static(
    program: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
) -> tuple[
    ProgramArtifactV2,
    _UpstreamSampleCompilation,
    ProgramArtifactV3,
    CompilationEvidenceBundleV5,
]:
    program = _sampling_source(program)
    source = ProgramArtifactV2.from_circuit_ir(program, producer="flagquantum")
    compiled, executable, evidence = _compile_projected_handoff(
        source,
        target.snapshot,
        target.coupling,
        producer="flagquantum",
        evaluated_at=target.evaluated_at,
        initial_layout=None if target_qubits is None else tuple(target_qubits),
        local_program=program,
    )
    return source, compiled, executable, evidence


_STATIC_SAMPLE_VIEW = "org.flagquantum.target-sampling-compilation-v1"
_STATIC_UNITARY_VIEW = "org.flagquantum.target-unitary-compilation-v1"


def _is_projected_sampling_view(program: object) -> bool:
    return isinstance(program, CircuitIR) and _STATIC_SAMPLE_VIEW in program.metadata


def _is_projected_unitary_view(program: object) -> bool:
    return isinstance(program, CircuitIR) and _STATIC_UNITARY_VIEW in program.metadata


def _projected_static_source(
    submitted: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
) -> tuple[CircuitIR, Sequence[int] | None]:
    sampling = _is_projected_sampling_view(submitted)
    unitary = _is_projected_unitary_view(submitted)
    if not sampling and not unitary:
        return submitted, target_qubits
    if sampling and unitary:
        raise CapabilityError("compiled static circuit has conflicting source evidence")
    view = "sampling" if sampling else "unitary"
    evidence = submitted.metadata[
        _STATIC_SAMPLE_VIEW if sampling else _STATIC_UNITARY_VIEW
    ]
    if (
        not isinstance(evidence, Mapping)
        or evidence.get("snapshot_id") != target.snapshot.snapshot_id
    ):
        raise CapabilityError(
            f"compiled {view} circuit does not match the qualified target snapshot"
        )
    try:
        source = CircuitIR.from_dict(evidence["source"])
        stored = evidence["requested_layout"]
        if stored is not None and not isinstance(stored, (tuple, list)):
            raise ValueError("invalid requested physical layout")
        layout = None if stored is None else tuple(stored)
        if layout is not None and any(type(wire) is not int for wire in layout):
            raise ValueError("invalid requested physical layout")
    except (KeyError, TypeError, ValueError) as exc:
        raise CapabilityError(
            f"compiled {view} circuit has invalid source evidence"
        ) from exc
    if (
        bool(source.measurements) != sampling
        or _is_projected_sampling_view(source)
        or _is_projected_unitary_view(source)
    ):
        raise CapabilityError(f"compiled {view} circuit has invalid source evidence")
    if target_qubits is not None and tuple(target_qubits) != layout:
        raise CapabilityError(
            f"target_qubits conflicts with the compiled {view} circuit"
        )
    return source, layout


def _projected_sampling_view(
    source: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
    compiled: _UpstreamSampleCompilation,
    artifact: ProgramArtifactV3,
) -> CircuitIR:
    physical = compiled.legalization.program
    measurement = source.measurements[0]
    logical_readout = tuple(compiled.final_layout[wire] for wire in measurement.wires)
    return replace(
        physical,
        measurements=(replace(measurement, wires=logical_readout),),
        metadata={
            **physical.metadata,
            _STATIC_SAMPLE_VIEW: {
                "snapshot_id": target.snapshot.snapshot_id,
                "source": source.to_dict(),
                "requested_layout": (
                    None if target_qubits is None else tuple(target_qubits)
                ),
                "initial_layout": compiled.initial_layout,
                "final_layout": compiled.final_layout,
                "artifact_identity": artifact.artifact_identity,
            },
        },
    )


def _verify_projected_sampling_view(submitted: CircuitIR, verified: CircuitIR) -> None:
    if submitted.content_hash != verified.content_hash:
        raise CapabilityError(
            "compiled sampling circuit does not match native source replay"
        )


def _static_binding(target: _ProjectedStaticTarget) -> _StaticTargetBinding | None:
    binding = _bound_static_target.get()
    if binding is not None and binding.target is target and binding.pid == getpid():
        return binding
    return None


def _reuse_projected_sampling_proof(
    view: CircuitIR, target: _ProjectedStaticTarget
) -> _StaticSamplingProof | None:
    binding = _static_binding(target)
    proof = None if binding is None else binding.sampling_proof
    if proof is not None and view.content_hash == proof.view_hash:
        _check_freshness(target.snapshot, target.evaluated_at)
        _check_topology(target.snapshot, target.coupling)
        return proof
    return None


def _remember_projected_sampling_proof(
    view: CircuitIR,
    target: _ProjectedStaticTarget,
    source: ProgramArtifactV2,
    artifact: ProgramArtifactV3,
    evidence: CompilationEvidenceBundleV5,
) -> None:
    binding = _static_binding(target)
    if binding is not None:
        # Artifacts and the fingerprint are independent of the mutable CircuitIR view.
        binding.sampling_proof = _StaticSamplingProof(
            view.content_hash,
            source,
            artifact,
            evidence,
            _projected_handoff_identity(source, target.snapshot, artifact, evidence),
        )


def _compile_projected_static(
    program: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
) -> CircuitIR:
    """Compile either terminal sampling or a unitary with restored wire order."""
    submitted = program
    program, target_qubits = _projected_static_source(submitted, target, target_qubits)
    if program.measurements:
        if submitted is not program and _reuse_projected_sampling_proof(
            submitted, target
        ):
            return submitted
        source, compiled, artifact, evidence = _build_projected_static(
            program, target, target_qubits
        )
        view = _projected_sampling_view(
            program, target, target_qubits, compiled, artifact
        )
        if submitted is not program:
            _verify_projected_sampling_view(submitted, view)
        _remember_projected_sampling_proof(view, target, source, artifact, evidence)
        return view
    return _verified_projected_unitary(submitted, program, target, target_qubits)


def _verified_projected_unitary(
    submitted: CircuitIR,
    program: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
) -> CircuitIR:
    _check_freshness(target.snapshot, target.evaluated_at)
    _check_topology(target.snapshot, target.coupling)
    binding = _static_binding(target)
    submitted_hash = None if submitted is program else submitted.content_hash
    if (
        submitted_hash is not None
        and binding is not None
        and submitted_hash == binding.unitary_view_hash
    ):
        return submitted
    view = _projected_unitary_view(program, target, target_qubits)
    view_hash = view.content_hash
    if submitted_hash is not None and submitted_hash != view_hash:
        raise CapabilityError(
            "compiled unitary circuit does not match native source replay"
        )
    if binding is not None:
        binding.unitary_view_hash = view_hash
    return view


def _projected_unitary_view(
    program: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
) -> CircuitIR:
    compiler = _prepared_target(target.snapshot, target.coupling, target.evaluated_at)
    layout = None if target_qubits is None else tuple(target_qubits)
    legalized, initial, final, phase, restore_phase = (
        compiler._compile_restored_unitary(
            replace(program, observables=()),
            initial_layout=layout,
        )
    )
    physical = legalized.program
    correction = scalar_phase_ir(0, remainder(phase + restore_phase, tau))
    width = physical.n_wires
    return replace(
        physical,
        instructions=physical.instructions + correction,
        observables=program.observables,
        metadata={
            **physical.metadata,
            _STATIC_UNITARY_VIEW: {
                "snapshot_id": target.snapshot.snapshot_id,
                "source": program.to_dict(),
                "requested_layout": layout,
            },
            "target_unitary_compilation": {
                "logical_qubits": tuple(range(program.n_wires)),
                "workspace_qubits": tuple(range(program.n_wires, width)),
                "workspace_initial_state": "standard_zero",
                "routed_initial_layout": initial,
                "routed_final_layout": final,
                "native_operation_count": len(physical.instructions),
            },
        },
    )


def _execute_projected_static(
    program: CircuitIR,
    target: _ProjectedStaticTarget,
    *,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
    name: str | None,
    target_qubits: Sequence[int] | None,
) -> ExecutionResult:
    submitted = program
    program, target_qubits = _projected_static_source(submitted, target, target_qubits)
    sampling_view = submitted is not program and bool(program.measurements)
    if submitted is not program and not sampling_view:
        _verified_projected_unitary(submitted, program, target, target_qubits)
    if program.measurements:
        measurement = _validate_upstream_sample_source(program)
        transport_placeholder = (
            measurement.kind == "samples"
            and measurement.shots is None
            and not measurement.metadata
            and measurement.wires == tuple(range(program.n_wires))
        )
        if outputs is not None and not transport_placeholder:
            raise ValidationError(
                "outputs cannot be supplied when the program already contains measurement requests"
            )
        if outputs is None:
            metadata = measurement.metadata
            outputs = OutputRequest(
                "counts" if measurement.kind == "counts" else "samples",
                measurement.wires,
                name=metadata.get("name", metadata.get("fq_output_name")),
            )
        if measurement.shots is not None:
            if shots is not None and shots != measurement.shots:
                raise ValidationError(
                    "shots conflict with the circuit measurement request"
                )
            if shots is None:
                shots = measurement.shots
    if type(shots) is not int or shots <= 0:
        raise ValueError("remote execution shots must be a positive integer")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("remote execution name must be a non-empty string")
    output, wires = _projected_output(outputs, program.n_wires)
    proof = (
        _reuse_projected_sampling_proof(submitted, target) if sampling_view else None
    )
    if proof is None:
        source, compiled, artifact, evidence = _build_projected_static(
            program, target, target_qubits
        )
        if sampling_view:
            view = _projected_sampling_view(
                program, target, target_qubits, compiled, artifact
            )
            _verify_projected_sampling_view(submitted, view)
            _remember_projected_sampling_proof(view, target, source, artifact, evidence)
    else:
        source, artifact, evidence = proof.source, proof.artifact, proof.evidence
        # The cache is scoped to the target binding. Restore the sender's
        # local proof even if an unrelated compilation replaced its thread slot.
        _record_projected_handoff_proof(proof.producer_identity)
    result = _submit_projected_static_artifact(
        target, source, artifact, evidence, shots=shots, name=name
    )
    return _project_execution_result(result, output, wires, shots, program.n_wires)


def _submit_projected_static_artifact(
    target: _ProjectedStaticTarget,
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    artifact: ProgramArtifactV3,
    evidence: CompilationEvidenceBundleV5,
    *,
    shots: int,
    name: str | None,
) -> ExecutionResult:
    from ..compute.remote.validation import prepare_artifact_deployment

    identity = target.snapshot.target_identity
    request = prepare_artifact_deployment(
        artifact,
        snapshot=target.snapshot,
        source=source,
        compilation_evidence=evidence,
        provider=identity.provider,
        target_id=identity.target_id,
        shots=shots,
        evaluated_at=target.evaluated_at,
    )
    # Authorize the receiver's fast path only after the local source replay
    # has matched the executable (or reused an exact trusted producer proof).
    expected_producer_identity = _projected_handoff_identity(
        source, target.snapshot, artifact, evidence
    )
    return target.adapter.run_admitted(
        request,
        source=source,
        evidence=evidence,
        name=name,
        expected_producer_identity=expected_producer_identity,
    )
