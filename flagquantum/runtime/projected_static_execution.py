"""Target-scoped static compilation and execution through the stable facade."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from os import getpid
from typing import TYPE_CHECKING, Protocol

from ..core._artifacts import ProgramArtifactV2
from ..core.artifacts._topology import PROJECTED_TOPOLOGY
from ..core.ir import CircuitIR
from ..core.measurement import OutputRequest
from ..errors import CapabilityError
from .projected_outputs import _project_execution_result, _projected_output

if TYPE_CHECKING:
    from ..compute.remote.validation import ArtifactDeploymentDryRun
    from ..core._artifacts import CircuitArtifactBindingResult, ProgramArtifactV3
    from ..core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
    from ..core.target_capabilities import TargetCapabilitySnapshot
    from .planner.deployment import _ProjectedSamplePlan, _ProjectedStaticTopology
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
    coupling: _ProjectedStaticTopology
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
    plan: _ProjectedSamplePlan,
) -> CircuitIR:
    physical = plan.program
    measurement = source.measurements[0]
    logical_readout = tuple(plan.final_layout[wire] for wire in measurement.wires)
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
                "initial_layout": plan.initial_layout,
                "final_layout": plan.final_layout,
                "artifact_identity": plan.artifact.artifact_identity,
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
        from .planner.deployment import _check_projected_static_target

        _check_projected_static_target(
            target.snapshot, target.coupling, target.evaluated_at
        )
        return proof
    return None


def _remember_projected_sampling_proof(
    view: CircuitIR,
    target: _ProjectedStaticTarget,
    plan: _ProjectedSamplePlan,
) -> None:
    binding = _static_binding(target)
    if binding is not None:
        # Artifacts and the fingerprint are independent of the mutable CircuitIR view.
        binding.sampling_proof = _StaticSamplingProof(
            view.content_hash,
            plan.source,
            plan.artifact,
            plan.evidence,
            plan.producer_identity,
        )


def _compile_projected_static(
    program: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
) -> CircuitIR:
    """Compile either terminal sampling or a unitary with restored qubit order."""
    submitted = program
    program, target_qubits = _projected_static_source(submitted, target, target_qubits)
    if program.measurements:
        if submitted is not program and _reuse_projected_sampling_proof(
            submitted, target
        ):
            return submitted
        from .planner.deployment import _build_projected_sample_plan

        plan = _build_projected_sample_plan(
            program,
            target.snapshot,
            target.coupling,
            target.evaluated_at,
            target_qubits,
        )
        view = _projected_sampling_view(program, target, target_qubits, plan)
        if submitted is not program:
            _verify_projected_sampling_view(submitted, view)
        _remember_projected_sampling_proof(view, target, plan)
        return view
    return _verified_projected_unitary(submitted, program, target, target_qubits)


def _verified_projected_unitary(
    submitted: CircuitIR,
    program: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
) -> CircuitIR:
    from .planner.deployment import _check_projected_static_target

    _check_projected_static_target(
        target.snapshot, target.coupling, target.evaluated_at
    )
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
    from .planner.deployment import _compile_projected_unitary_program

    layout = None if target_qubits is None else tuple(target_qubits)
    physical, initial, final, native_count = _compile_projected_unitary_program(
        program, target.snapshot, target.coupling, target.evaluated_at, layout
    )
    width = physical.n_wires
    return replace(
        physical,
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
                "native_operation_count": native_count,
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
    from .planner.deployment import (
        _build_projected_sample_plan,
        _projected_sampling_request,
    )

    outputs, shots = _projected_sampling_request(program, outputs, shots)
    if type(shots) is not int or shots <= 0:
        raise ValueError("remote execution shots must be a positive integer")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("remote execution name must be a non-empty string")
    output, wires = _projected_output(outputs, program.n_wires)
    proof = (
        _reuse_projected_sampling_proof(submitted, target) if sampling_view else None
    )
    if proof is None:
        plan = _build_projected_sample_plan(
            program,
            target.snapshot,
            target.coupling,
            target.evaluated_at,
            target_qubits,
        )
        if sampling_view:
            view = _projected_sampling_view(program, target, target_qubits, plan)
            _verify_projected_sampling_view(submitted, view)
            _remember_projected_sampling_proof(view, target, plan)
        source, artifact, evidence = plan.source, plan.artifact, plan.evidence
    else:
        source, artifact, evidence = proof.source, proof.artifact, proof.evidence
    result = _submit_projected_static_artifact(
        target,
        source,
        artifact,
        evidence,
        shots=shots,
        name=name,
        trusted_producer_identity=None if proof is None else proof.producer_identity,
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
    trusted_producer_identity: str | None = None,
) -> ExecutionResult:
    from .planner.deployment import _prepare_projected_static_submission

    request, expected_producer_identity = _prepare_projected_static_submission(
        source,
        artifact,
        evidence,
        snapshot=target.snapshot,
        shots=shots,
        evaluated_at=target.evaluated_at,
        trusted_producer_identity=trusted_producer_identity,
    )
    return target.adapter.run_admitted(
        request,
        source=source,
        evidence=evidence,
        name=name,
        expected_producer_identity=expected_producer_identity,
    )
