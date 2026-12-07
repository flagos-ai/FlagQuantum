"""Target-scoped static compilation and execution through the stable facade."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from math import remainder, tau
from typing import TYPE_CHECKING, Protocol

from ..compiler.artifacts.projected_handoff import (
    PROJECTED_TOPOLOGY,
    _check_freshness,
    _check_topology,
    _compile_projected_handoff,
    _prepared_target,
    _projected_handoff_identity,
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
    from ..core._artifacts import ProgramArtifactV3
    from ..core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
    from ..core.target_capabilities import TargetCapabilitySnapshot
    from .results import ExecutionResult


class _ProjectedStaticAdapter(Protocol):
    def run_admitted(
        self,
        request: ArtifactDeploymentDryRun,
        *,
        source: ProgramArtifactV2,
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


_bound_static_target: ContextVar[_ProjectedStaticTarget | None] = ContextVar(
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
    token = _bound_static_target.set(target)
    try:
        yield
    finally:
        _bound_static_target.reset(token)


def _resolve_qualified_projected_static_target(
    target: object,
) -> _ProjectedStaticTarget | None:
    qualified = _bound_static_target.get()
    if qualified is None or not isinstance(target, str):
        return None
    provider, delimiter, device = target.partition(":")
    identity = qualified.snapshot.target_identity
    if (
        delimiter
        and f"{provider.lower()}:{device}" == identity.target_id
        and provider.lower() == identity.provider
    ):
        return qualified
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


def _compile_projected_static(
    program: CircuitIR,
    target: _ProjectedStaticTarget,
    target_qubits: Sequence[int] | None,
) -> CircuitIR:
    """Compile either terminal sampling or a unitary with restored wire order."""
    if program.measurements:
        _, compiled, _, _ = _build_projected_static(program, target, target_qubits)
        physical = compiled.legalization.program
        measurement = program.measurements[0]
        logical_readout = tuple(
            compiled.final_layout[wire] for wire in measurement.wires
        )
        return replace(
            physical, measurements=(replace(measurement, wires=logical_readout),)
        )
    _check_freshness(target.snapshot, target.evaluated_at)
    _check_topology(target.snapshot, target.coupling)
    compiler = _prepared_target(target.snapshot, target.coupling, target.evaluated_at)
    legalized, initial, final, phase, restore_phase = (
        compiler._compile_restored_unitary(
            replace(program, observables=()),
            initial_layout=None if target_qubits is None else tuple(target_qubits),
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
    from ..compute.remote.validation import prepare_artifact_deployment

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
    source, _, artifact, evidence = _build_projected_static(
        program, target, target_qubits
    )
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
    # The adapter must transfer this expected identity independently of the
    # executable and its evidence if it wants to use the fast receiver path.
    expected_producer_identity = _projected_handoff_identity(
        source, target.snapshot, artifact, evidence
    )
    result = target.adapter.run_admitted(
        request,
        source=source,
        evidence=evidence,
        name=name,
        expected_producer_identity=expected_producer_identity,
    )
    return _project_execution_result(result, output, wires, shots, program.n_wires)
