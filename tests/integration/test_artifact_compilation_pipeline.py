from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch

import flagquantum as fq
from examples.synthesis.synthesis_offline_deployment import bell
from flagquantum.compiler.artifacts.artifact_compilation import (
    ArtifactCompilationError,
    ArtifactCompilationResult,
    compile_circuit_artifact_for_target,
)
from flagquantum.compiler.artifacts.compilation_evidence import (
    CompilationEvidenceError,
    build_compilation_evidence_bundle,
    verify_compilation_evidence_bundle,
)
from flagquantum.compiler.artifacts.target_artifact import build_target_artifact
from flagquantum.compiler.lowering.native_block_optimization import (
    NativeBlockOptimizationError,
    verify_native_block_optimization,
)
from flagquantum.compiler.routing import CouplingMap
from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap
from flagquantum.compute.remote.validation import prepare_artifact_deployment
from flagquantum.core._artifacts import (
    ArtifactKind,
    ProgramArtifactV2,
    bind_circuit_artifact,
    read_program_artifact_json,
)
from flagquantum.core._compilation_evidence import (
    read_compilation_evidence_bundle_json,
)
from flagquantum.core._compilation_evidence_v2 import CompilationEvidenceBundleV2
from flagquantum.core.ir import CircuitIR, Instruction, MeasurementNode
from flagquantum.core.parameters import Parameter
from flagquantum.core.target_capabilities import (
    CapabilityFact,
    CapabilityScope,
    EvidenceLevel,
    EvidenceReference,
    FactExposure,
    FactSource,
    SupportStatus,
    TargetCapabilitySnapshot,
    TargetIdentity,
)
from flagquantum.errors import ExecutionError
from flagquantum.runtime.artifact_preflight import preflight_executable_artifact
from flagquantum.runtime.compilation_evidence import (
    verify_compilation_evidence_handoff,
)
from flagquantum.synth import CX, H, Output, QBit, allocate, qfunc, synthesize

pytestmark = pytest.mark.integration

_NOW = datetime(2026, 9, 10, 20, 0, tzinfo=timezone.utc)
_SCOPE = CapabilityScope(device_ids=("target:0",))


@qfunc
def _bell_at_line_ends(
    left: Output[QBit], middle: Output[QBit], right: Output[QBit]
) -> None:
    allocate(left)
    allocate(middle)
    allocate(right)
    H(left)
    CX(left, right)


def _snapshot(
    *,
    width: int = 3,
    maximum_program_operations: int = 128,
    native_gates: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("h", ()),
        ("cx", ()),
        ("swap", ()),
        ("rx", ("theta",)),
    ),
) -> TargetCapabilitySnapshot:
    source = FactSource(kind="artifact_compilation_test", ref="target-evidence")
    values = {
        "qubits.logical_capacity": width,
        "limits.maximum_program_operations": maximum_program_operations,
        "precision.effective_dtype": "complex128",
        "measurements.results": ("samples",),
        "limits.maximum_shots": 4096,
        "artifacts.profiles": ("openqasm-3.0",),
        "gates.native": tuple(
            {"name": name, "parameters": parameters}
            for name, parameters in native_gates
        ),
    }
    return TargetCapabilitySnapshot(
        target_identity=TargetIdentity(
            target_id="phase35-target",
            target_class="test",
            provider="flagquantum.test",
            provider_version="1",
            target_revision="1",
            environment_id="phase35-environment",
        ),
        scope=_SCOPE,
        captured_at=_NOW.isoformat(),
        valid_until=(_NOW + timedelta(hours=1)).isoformat(),
        facts=tuple(
            CapabilityFact(
                name=name,
                value=value,
                support_status=SupportStatus.VERIFIED,
                fact_exposure=(
                    FactExposure.OBSERVED
                    if name == "precision.effective_dtype"
                    else FactExposure.DECLARED
                ),
                source=source,
            )
            for name, value in values.items()
        ),
        evidence_refs=(
            EvidenceReference(
                evidence_id="target-evidence",
                sha256="a" * 64,
                level=EvidenceLevel.OBSERVABLE,
                scope=_SCOPE,
            ),
        ),
    )


def _artifact(*, shots: int | None = None) -> ProgramArtifactV2:
    return ProgramArtifactV2.from_circuit_ir(
        CircuitIR(
            3,
            (Instruction("h", (0,)), Instruction("cx", (0, 2))),
            dtype="complex128",
            measurements=(MeasurementNode("samples", (0, 1, 2), shots=shots),),
        ),
        producer="phase35-source",
    )


def _compile(artifact: object) -> ArtifactCompilationResult:
    return compile_circuit_artifact_for_target(  # type: ignore[arg-type]
        artifact,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=_snapshot(),
        producer="flagquantum.compiler",
        evaluated_at=_NOW,
        coupling_map=CouplingMap(3, ((0, 1), (1, 2))),
    )


def test_artifact_compilation_closes_verified_target_handoff() -> None:
    source = read_program_artifact_json(_artifact().to_json())
    assert isinstance(source, ProgramArtifactV2)

    first = _compile(source)
    second = _compile(source)
    executable = first.executable_artifact

    assert first == second
    assert first.source_artifact_identity == source.artifact_identity
    assert first.circuit_artifact_identity == source.artifact_identity
    assert first.binding_identity is None
    assert first.legalization.topology_legalization is not None
    assert first.legalization.topology_legalization.inserted_swap_count > 0
    assert first.physical_plan.legalization is first.legalization
    assert first.physical_plan.program is first.legalization.program
    assert first.physical_plan.plan_identity == second.physical_plan.plan_identity
    assert first.physical_plan.mapping_transitions
    assert first.emission.text == executable.payload
    assert first.conformance.conformance_identity == (
        executable.compilation["conformance_identity"]
    )
    replayed = build_target_artifact(
        first.legalization,
        first.emission,
        first.conformance,
        producer="flagquantum.compiler",
        physical_plan=first.physical_plan,
    )
    assert replayed == executable
    assert len(first.compilation_identity) == 64

    match = preflight_executable_artifact(
        executable,
        snapshot=_snapshot(),
        shots=128,
        evaluated_at=_NOW,
    )
    prepared = prepare_artifact_deployment(
        executable,
        snapshot=_snapshot(),
        provider="flagquantum.test",
        target_id="phase35-target",
        shots=128,
        evaluated_at=_NOW,
    )
    assert match.executable
    assert prepared.program == first.emission.text
    assert prepared.artifact_identity == executable.artifact_identity
    with pytest.raises(ValueError, match="input lineage"):
        replace(first, source_artifact_identity="0" * 64)
    with pytest.raises(ValueError, match="compilation_identity"):
        replace(first, compilation_identity="0" * 64)


def test_binding_lineage_is_preserved_through_target_compilation() -> None:
    symbolic = ProgramArtifactV2.from_circuit_ir(
        CircuitIR(
            1,
            (Instruction("rx", (0,), {"theta": Parameter("theta")}),),
            dtype="complex128",
            measurements=(MeasurementNode("samples", (0,)),),
        ),
        producer="phase35-symbolic",
    )
    snapshot = _snapshot()
    prepare = partial(
        prepare_artifact_deployment,
        snapshot=snapshot,
        provider=snapshot.target_identity.provider,
        target_id=snapshot.target_identity.target_id,
        shots=128,
        evaluated_at=_NOW,
    )
    options = fq.ExecutionOptions(
        backend="pytorch", device="cpu", method="statevector", precision="complex128"
    )
    handoffs = []
    for angle, expected in ((0.0, (1, 0)), (math.pi, (0, -1j))):
        binding = bind_circuit_artifact(
            symbolic, {"theta": angle}, producer="phase35-binding"
        )
        result = _compile(binding)
        bundle = build_compilation_evidence_bundle(
            result, snapshot=snapshot, producer="flagquantum.compiler"
        )
        evidence = read_compilation_evidence_bundle_json(bundle.to_json())
        artifact = result.executable_artifact
        assert result.source_artifact_identity == symbolic.artifact_identity
        assert (
            result.circuit_artifact_identity == binding.bound_artifact.artifact_identity
        )
        assert result.binding_identity == binding.binding_identity
        assert artifact.circuit_content_hash == result.legalization.program.content_hash
        assert evidence.source["binding_identity"] == binding.binding_identity

        prepared = prepare(artifact, source=binding, compilation_evidence=evidence)
        assert prepared.capability_match.executable
        assert prepared.compilation_evidence_identity == evidence.bundle_identity

        imported = fq.from_openqasm(prepared.program)
        assert imported.version == 3.0
        assert imported.measurement_qubits == (0,)
        state = fq.run(imported.to_circuit(), options=options).statevector()
        torch.testing.assert_close(
            state.reshape(-1),
            torch.tensor(expected, dtype=torch.complex128),
            atol=1e-12,
            rtol=0,
        )

        handoffs.append((binding, artifact, evidence))

    (_, _, zero_evidence), (pi_binding, pi_artifact, pi_evidence) = handoffs
    assert (
        zero_evidence.source["binding_identity"]
        != pi_evidence.source["binding_identity"]
    )
    with pytest.raises(ExecutionError, match="source lineage"):
        prepare(pi_artifact, source=pi_binding, compilation_evidence=zero_evidence)


def test_artifact_compilation_rejects_symbolic_and_embedded_shots() -> None:
    symbolic = ProgramArtifactV2.from_circuit_ir(
        CircuitIR(
            1,
            (Instruction("rx", (0,), {"theta": Parameter("theta")}),),
            dtype="complex128",
            measurements=(MeasurementNode("samples", (0,)),),
        ),
        producer="phase35-symbolic",
    )
    with pytest.raises(ArtifactCompilationError, match="fully bound"):
        _compile(symbolic)
    with pytest.raises(ArtifactCompilationError, match="execution request"):
        _compile(_artifact(shots=100))


def test_projected_artifact_entry_replays_bound_samples_and_layout() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.projected_handoff import (
        PROJECTED_TOPOLOGY,
        _handoff_state,
    )

    coupling = DirectedCouplingMap(3, ((2, 1), (1, 0)))
    snapshot = replace(
        _snapshot(
            width=3,
            native_gates=(("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ())),
        ),
        snapshot_id="",
        extensions={PROJECTED_TOPOLOGY: coupling.topology_identity},
    )
    circuit = CircuitIR(
        2,
        (
            Instruction("rx", (0,), {"theta": Parameter("theta")}),
            Instruction("cx", (0, 1)),
            Instruction("x", (1,)),
        ),
        measurements=(MeasurementNode("samples", (0, 1)),),
        dtype="complex128",
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="native-source")
    binding = bind_circuit_artifact(source, {"theta": math.pi}, producer="bind-test")
    compile_projected = partial(
        compile_circuit_artifact_for_target,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=snapshot,
        producer="flagquantum.compiler",
        evaluated_at=_NOW,
        coupling_map=coupling,
        initial_layout=(2, 0),
        evidence_version="5.0",
    )
    executable, evidence = compile_projected(binding)
    receipt = json.loads(evidence.receipt)
    assert receipt["binding_identity"] == binding.binding_identity
    assert receipt["initial_layout"] == [2, 0]
    _handoff_state.__dict__.clear()
    provider = snapshot.target_identity
    prepare = partial(
        prepare_artifact_deployment,
        read_program_artifact_json(executable.to_json()),
        snapshot=snapshot,
        compilation_evidence=read_compilation_evidence_bundle_json(evidence.to_json()),
        provider=provider.provider,
        target_id=provider.target_id,
        shots=256,
        evaluated_at=_NOW,
    )
    handoff = prepare(source=binding)
    with pytest.raises(ExecutionError):
        prepare(
            source=bind_circuit_artifact(source, {"theta": 0.0}, producer="bind-test")
        )
    parsed = fq.from_openqasm(handoff.program)
    assert handoff.physical_result_slots == parsed.measurement_qubits
    assert handoff.physical_result_slots == tuple(receipt["final_layout"])
    slots = parsed.measurement_qubits
    order = (*slots, *(wire for wire in range(3) if wire not in slots))
    state = fq.run(
        parsed.to_circuit(), options=fq.ExecutionOptions(precision="complex128")
    ).statevector()
    logical = state.abs().square().reshape(2, 2, 2).permute(order).reshape(4, 2).sum(-1)
    torch.testing.assert_close(
        logical, torch.tensor([0, 0, 1, 0], dtype=torch.float64), atol=1e-12, rtol=0
    )
    with pytest.raises(ArtifactCompilationError, match="logical schedule depth"):
        compile_projected(binding, max_schedule_depth=0)
    with pytest.raises(ArtifactCompilationError, match="target operation limits"):
        compile_projected(binding, max_native_added_operations=0)
    limited = replace(
        snapshot,
        snapshot_id="",
        facts=tuple(
            (
                replace(fact, value=1)
                if fact.name == "limits.maximum_program_operations"
                else fact
            )
            for fact in snapshot.facts
        ),
    )
    with pytest.raises(
        ArtifactCompilationError, match="limits.maximum_program_operations"
    ):
        compile_projected(binding, snapshot=limited)
    with pytest.raises(ArtifactCompilationError, match="full-width sample"):
        source = ProgramArtifactV2.from_circuit_ir(
            replace(circuit, measurements=(MeasurementNode("samples", (0,)),)),
            producer="native-source",
        )
        compile_projected(
            bind_circuit_artifact(source, {"theta": 0.0}, producer="bind-test")
        )


def test_artifact_compilation_rejects_executable_as_source() -> None:
    executable = _compile(_artifact()).executable_artifact

    with pytest.raises(ArtifactCompilationError, match="circuit-ir-1.0"):
        _compile(executable)


def test_compilation_evidence_survives_canonical_cross_process_handoff() -> None:
    result = _compile(_artifact())
    bundle = build_compilation_evidence_bundle(
        result,
        snapshot=_snapshot(),
        producer="flagquantum.compiler",
    )
    restored = read_compilation_evidence_bundle_json(bundle.to_json())

    verify_compilation_evidence_bundle(
        restored,
        result,
        snapshot=_snapshot(),
    )
    verify_compilation_evidence_handoff(
        restored,
        result.input_artifact,
        result.executable_artifact,
        snapshot=_snapshot(),
    )
    assert restored == bundle
    assert restored.physical_plan.plan_identity == result.physical_plan.plan_identity
    assert restored.output["executable_artifact_identity"] == (
        result.executable_artifact.artifact_identity
    )
    assert restored.output["artifact_compilation_identity"] == (
        result.compilation_identity
    )

    mismatched_snapshot = replace(
        _snapshot(),
        captured_at=(_NOW + timedelta(minutes=1)).isoformat(),
        snapshot_id="",
    )
    with pytest.raises(CompilationEvidenceError, match="snapshot"):
        verify_compilation_evidence_bundle(
            restored,
            result,
            snapshot=mismatched_snapshot,
        )


def test_synthesized_bell_reaches_verified_offline_preflight() -> None:
    circuit = replace(
        synthesize(bell).circuit, measurements=(MeasurementNode("samples", (0, 1)),)
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="bell-source")
    assert source.kind is ArtifactKind.CIRCUIT

    snapshot = _snapshot()
    result = compile_circuit_artifact_for_target(
        source,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=snapshot,
        producer="flagquantum.compiler",
        evaluated_at=_NOW,
        coupling_map=CouplingMap.line(2),
    )
    executable = result.executable_artifact
    assert isinstance(executable, ProgramArtifactV2)
    assert executable.kind is ArtifactKind.EXECUTABLE

    evidence = build_compilation_evidence_bundle(
        result, snapshot=snapshot, producer="flagquantum.compiler"
    )
    restored = read_compilation_evidence_bundle_json(evidence.to_json())
    assert restored.source["source_artifact_identity"] == source.artifact_identity
    assert restored.source["source_circuit_hash"] == circuit.content_hash
    assert restored.target["snapshot_id"] == snapshot.snapshot_id
    assert (
        restored.output["executable_artifact_identity"] == executable.artifact_identity
    )
    assert (
        restored.output["artifact_compilation_identity"] == result.compilation_identity
    )

    identity = snapshot.target_identity
    prepared = prepare_artifact_deployment(
        executable,
        snapshot=snapshot,
        source=source,
        compilation_evidence=restored,
        provider=identity.provider,
        target_id=identity.target_id,
        shots=256,
        evaluated_at=_NOW,
    )
    assert prepared.capability_match.executable
    assert prepared.compilation_evidence_identity == restored.bundle_identity
    assert prepared.artifact_identity == executable.artifact_identity
    assert prepared.snapshot_id == snapshot.snapshot_id
    assert prepared.profile == "openqasm-3.0"
    assert prepared.program == executable.payload == result.emission.text

    imported = fq.from_openqasm(prepared.program)
    assert imported.version == 3.0
    assert imported.measurement_qubits == (0, 1)
    options = fq.ExecutionOptions(
        backend="pytorch", device="cpu", method="statevector", precision="complex128"
    )
    state = fq.run(imported.to_circuit(), options=options).statevector()
    amplitude = 1 / math.sqrt(2)
    expected = torch.tensor([amplitude, 0, 0, amplitude], dtype=torch.complex128)
    torch.testing.assert_close(state.reshape(-1), expected, atol=1e-12, rtol=0)

    # A refresh for the same backend has a different snapshot identity.
    refreshed = replace(
        snapshot, captured_at=(_NOW - timedelta(minutes=1)).isoformat(), snapshot_id=""
    )
    assert refreshed.snapshot_id != snapshot.snapshot_id
    with pytest.raises(
        ExecutionError, match="does not match the supplied capability snapshot"
    ):
        prepare_artifact_deployment(
            executable,
            snapshot=refreshed,
            source=source,
            compilation_evidence=restored,
            provider=identity.provider,
            target_id=identity.target_id,
            shots=256,
            evaluated_at=_NOW,
        )


def test_synthesized_bell_routes_on_line_with_native_gates() -> None:
    circuit = replace(
        synthesize(_bell_at_line_ends).circuit,
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    assert any(
        instruction.name == "cx" and instruction.wires == (0, 2)
        for instruction in circuit.instructions
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="routed-bell-source")
    snapshot = _snapshot(native_gates=(("h", ()), ("cz", ()), ("swap", ())))
    coupling = CouplingMap.line(3)

    def compile_with_budget(budget: int) -> ArtifactCompilationResult:
        return compile_circuit_artifact_for_target(
            source,
            backend="qasm",
            profile="openqasm-3.0",
            snapshot=snapshot,
            producer="flagquantum.compiler",
            evaluated_at=_NOW,
            coupling_map=coupling,
            routing_strategy="restore_after_each_gate",
            max_routing_added_operations=budget,
        )

    result = compile_with_budget(2)
    bundle = build_compilation_evidence_bundle(
        result, snapshot=snapshot, producer="flagquantum.compiler"
    )
    restored = read_compilation_evidence_bundle_json(bundle.to_json())
    verify_compilation_evidence_bundle(restored, result, snapshot=snapshot)
    plan = restored.physical_plan
    swaps = tuple(
        instruction.physical_wires
        for instruction in plan.instructions
        if instruction.opcode == "swap"
    )
    assert len(swaps) == 2
    assert swaps == tuple(
        transition.physical_wires for transition in plan.mapping_transitions
    )

    payload = result.executable_artifact.payload
    assert isinstance(payload, str)
    imported = fq.from_openqasm(payload)
    assert imported.version == 3.0
    assert imported.measurement_qubits == (0, 1, 2)
    assert {instruction.name for instruction in imported.instructions} == {
        "h",
        "cz",
        "swap",
    }
    assert all(
        coupling.has_edge(*instruction.wires)
        for instruction in imported.instructions
        if len(instruction.wires) == 2
    )
    assert (
        tuple(
            instruction.wires
            for instruction in imported.instructions
            if instruction.name == "swap"
        )
        == swaps
    )

    options = fq.ExecutionOptions(
        backend="pytorch", device="cpu", method="statevector", precision="complex128"
    )
    state = fq.run(imported.to_circuit(), options=options).statevector()
    expected = torch.zeros(8, dtype=torch.complex128)
    expected[[0, 5]] = 1 / math.sqrt(2)  # |000> and |101>
    torch.testing.assert_close(state.reshape(-1), expected, atol=1e-12, rtol=0)

    with pytest.raises(
        ArtifactCompilationError, match="topology routing exceeds max_added_operations"
    ):
        compile_with_budget(0)


def test_synthesized_bell_legalizes_reverse_cx_for_offline_preflight() -> None:
    circuit = replace(
        synthesize(bell).circuit, measurements=(MeasurementNode("samples", (0, 1)),)
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="bell-source")
    snapshot = _snapshot(native_gates=(("h", ()), ("cx", ())))
    coupling = DirectedCouplingMap(2, ((1, 0),))

    def compile_with_direction_budget(budget: int) -> ArtifactCompilationResult:
        return compile_circuit_artifact_for_target(
            source,
            backend="qasm",
            profile="openqasm-3.0",
            snapshot=snapshot,
            producer="flagquantum.compiler",
            evaluated_at=_NOW,
            coupling_map=coupling,
            initial_layout=(0, 1),
            max_routing_added_operations=0,
            max_direction_added_operations=budget,
        )

    result = compile_with_direction_budget(4)
    bundle = build_compilation_evidence_bundle(
        result, snapshot=snapshot, producer="flagquantum.compiler"
    )
    restored = read_compilation_evidence_bundle_json(bundle.to_json())
    assert isinstance(restored, CompilationEvidenceBundleV2)
    assert restored.physical_plan.initial_logical_to_physical == (0, 1)
    assert restored.physical_plan.reversed_cx_count == 1

    identity = snapshot.target_identity
    prepared = prepare_artifact_deployment(
        result.executable_artifact,
        snapshot=snapshot,
        source=source,
        compilation_evidence=restored,
        provider=identity.provider,
        target_id=identity.target_id,
        shots=256,
        evaluated_at=_NOW,
    )
    assert prepared.capability_match.executable
    assert prepared.compilation_evidence_identity == restored.bundle_identity

    imported = fq.from_openqasm(prepared.program)
    assert imported.version == 3.0
    assert imported.measurement_qubits == (0, 1)
    assert {instruction.name for instruction in imported.instructions} == {"h", "cx"}
    emitted_cx_wires = tuple(
        instruction.wires
        for instruction in imported.instructions
        if instruction.name == "cx"
    )
    assert emitted_cx_wires == ((1, 0),)
    options = fq.ExecutionOptions(
        backend="pytorch", device="cpu", method="statevector", precision="complex128"
    )
    state = fq.run(imported.to_circuit(), options=options).statevector()
    amplitude = 1 / math.sqrt(2)
    expected = torch.tensor([amplitude, 0, 0, amplitude], dtype=torch.complex128)
    torch.testing.assert_close(state.reshape(-1), expected, atol=1e-12, rtol=0)

    with pytest.raises(
        ArtifactCompilationError,
        match="directed-CX legalization exceeds max_added_operations",
    ):
        compile_with_direction_budget(0)


@pytest.mark.parametrize(("rotation", "parameters"), [("sx", ()), ("rx", ("theta",))])
def test_reverse_cx_replays_without_native_h(
    rotation: str, parameters: tuple[str, ...]
) -> None:
    circuit = CircuitIR(
        2,
        (
            Instruction("rz", (0,), {"theta": 0.37}),
            Instruction("cx", (0, 1)),
            Instruction("rz", (1,), {"theta": -0.21}),
        ),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1)),),
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="direction-source")
    snapshot = _snapshot(
        width=2, native_gates=(("rz", ("theta",)), (rotation, parameters), ("cx", ()))
    )
    coupling = DirectedCouplingMap(2, ((1, 0),))
    compile_artifact = partial(
        compile_circuit_artifact_for_target,
        source,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=snapshot,
        producer="flagquantum.compiler",
        evaluated_at=_NOW,
        coupling_map=coupling,
        initial_layout=(0, 1),
        max_routing_added_operations=0,
    )
    with pytest.raises(
        ArtifactCompilationError,
        match="directed-CX legalization exceeds max_added_operations",
    ):
        compile_artifact(max_direction_added_operations=11)
    result = compile_artifact(max_direction_added_operations=12)
    evidence = read_compilation_evidence_bundle_json(
        build_compilation_evidence_bundle(
            result, snapshot=snapshot, producer="flagquantum.compiler"
        ).to_json()
    )
    assert isinstance(evidence, CompilationEvidenceBundleV2)
    assert evidence.physical_plan.reversed_cx_count == 1
    assert evidence.physical_plan.initial_logical_to_physical == (0, 1)
    assert evidence.physical_plan.final_logical_to_physical == (0, 1)
    identity = snapshot.target_identity
    prepared = prepare_artifact_deployment(
        result.executable_artifact,
        snapshot=snapshot,
        source=source,
        compilation_evidence=evidence,
        provider=identity.provider,
        target_id=identity.target_id,
        shots=256,
        evaluated_at=_NOW,
    )
    assert prepared.capability_match.executable
    imported = fq.from_openqasm(prepared.program)
    assert imported.measurement_qubits == (0, 1)
    assert {instruction.name for instruction in imported.instructions} == {
        "rz",
        rotation,
        "cx",
    }
    assert tuple(op.wires for op in imported.instructions if op.name == "cx") == (
        (1, 0),
    )
    state = torch.tensor([1, 2j, 3 + 4j, -2], dtype=torch.complex128)
    state /= torch.linalg.vector_norm(state)
    expected_source = fq.Circuit.from_ir(replace(circuit, measurements=()))
    restored = fq.Circuit.from_ir(
        replace(imported.to_circuit().to_ir(), measurements=())
    )
    options = fq.ExecutionOptions(precision="complex128")
    expected = fq.run(
        expected_source, options=options, initial_state=state
    ).statevector()
    actual = fq.run(restored, options=options, initial_state=state).statevector()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


def test_qmod_bell_reaches_verified_offline_preflight() -> None:
    qmod_path = (
        Path(__file__).resolve().parents[1]
        / "fixtures/classiq_qmod/prepare_bell_state.qmod"
    )
    circuit = replace(
        synthesize(qmod_path).circuit,
        measurements=(MeasurementNode("samples", (0, 1)),),
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="qmod-bell-source")
    snapshot = _snapshot(native_gates=(("h", ()), ("cx", ()), ("x", ())))

    result = compile_circuit_artifact_for_target(
        source,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=snapshot,
        producer="flagquantum.compiler",
        evaluated_at=_NOW,
        coupling_map=CouplingMap.line(2),
    )
    bundle = build_compilation_evidence_bundle(
        result, snapshot=snapshot, producer="flagquantum.compiler"
    )
    restored = read_compilation_evidence_bundle_json(bundle.to_json())
    assert restored.source["source_artifact_identity"] == source.artifact_identity

    executable = result.executable_artifact
    prepared = prepare_artifact_deployment(
        executable,
        snapshot=snapshot,
        source=source,
        compilation_evidence=restored,
        provider=snapshot.target_identity.provider,
        target_id=snapshot.target_identity.target_id,
        shots=256,
        evaluated_at=_NOW,
    )
    assert prepared.capability_match.executable
    assert prepared.compilation_evidence_identity == restored.bundle_identity
    assert prepared.program == executable.payload

    imported = fq.from_openqasm(prepared.program)
    assert imported.version == 3.0
    assert imported.measurement_qubits == (0, 1)
    options = fq.ExecutionOptions(
        backend="pytorch", device="cpu", method="statevector", precision="complex128"
    )
    state = fq.run(imported.to_circuit(), options=options).statevector()
    amplitude = 1 / math.sqrt(2)
    expected = torch.tensor([0, amplitude, amplitude, 0], dtype=torch.complex128)
    torch.testing.assert_close(state.reshape(-1), expected, atol=1e-12, rtol=0)


def test_rust_sabre_compiles_frozen_complex_unitary_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._rust")
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    # A phase-bearing controlled X with descending source operands.
    matrix = 1j * torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=torch.complex128,
    )
    circuit = CircuitIR(
        3,
        (Instruction("unitary", (2, 0), matrix=matrix),),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="unitary-source")
    decoded = CircuitIR.from_dict(source.payload)
    torch.testing.assert_close(decoded.instructions[0].matrix, matrix)
    result = compile_circuit_artifact_for_target(
        source,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=_snapshot(
            native_gates=(("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
        ),
        producer="flagquantum.compiler",
        evaluated_at=_NOW,
        coupling_map=CouplingMap(3, ((0, 1), (1, 2))),
    )
    topology = result.legalization.topology_legalization
    assert topology is not None and topology.strategy == "rust_static"
    assert topology.inserted_swap_count == 2
    assert topology.final_logical_to_physical == (0, 1, 2)
    assert topology.source_content_hash == source.circuit_content_hash
    assert sum(item.name == "cz" for item in result.legalization.program) == 7
    assert all(not item.metadata for item in result.legalization.program)
    assert {
        item.source_instruction_index for item in result.physical_plan.instructions
    } == {0}
    assert {item.logical_qubits for item in result.physical_plan.instructions} == {
        (2, 0)
    }
    assert [item.phase for item in result.physical_plan.mapping_transitions] == [
        "forward",
        "final_restore",
    ]
    artifact = read_program_artifact_json(result.executable_artifact.to_json())
    assert artifact.artifact_identity == result.executable_artifact.artifact_identity


def test_rust_sabre_routes_source_blocks_with_original_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._rust")
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    circuit = CircuitIR(
        3,
        (
            Instruction("h", (2,)),
            Instruction("cx", (2, 0)),
            Instruction("rx", (1,), {"theta": 0.2}),
            Instruction("rz", (2,), {"theta": -0.4}),
            Instruction("cx", (2, 0)),
        ),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="block-source")
    coupling = CouplingMap(3, ((0, 1), (1, 2)))
    snapshot = _snapshot(
        native_gates=(("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    )
    result = compile_circuit_artifact_for_target(
        source,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=snapshot,
        producer="flagquantum.compiler",
        evaluated_at=_NOW,
        coupling_map=coupling,
    )
    topology = result.legalization.topology_legalization
    assert topology is not None and topology.strategy == "rust_static"
    assert topology.source_content_hash == source.circuit_content_hash
    assert result.physical_plan.source_circuit_hash == source.circuit_content_hash
    assert topology.final_logical_to_physical == (0, 1, 2)
    mapped = [op for op in topology.program if "routing_phase" not in op.metadata]
    assert sorted(op.metadata["source_instruction_index"] for op in mapped) == list(
        range(5)
    )
    for wire in range(circuit.n_wires):
        source_order = [i for i, op in enumerate(circuit) if wire in op.wires]
        projected_order = [
            op.metadata["source_instruction_index"]
            for op in mapped
            if wire in op.metadata["logical_wires"]
        ]
        assert projected_order == source_order
    assert result.physical_plan.version == "4.0"
    assert result.physical_plan.block_rewrites
    assert sum(op.name == "cz" for op in result.legalization.program) < sum(
        op.name == "cz" for op in result.legalization.native_gate_legalization.program
    )
    monkeypatch.delenv("FQ_RUST_STATIC_PIPELINE")
    bundle = build_compilation_evidence_bundle(
        result, snapshot=snapshot, producer="block-source"
    )
    decoded = read_compilation_evidence_bundle_json(bundle.to_json())
    verify_compilation_evidence_bundle(decoded, result, snapshot=snapshot)
    stage = result.legalization.native_block_optimization
    assert stage is not None
    with pytest.raises(
        NativeBlockOptimizationError, match="Rust projection failed replay"
    ):
        verify_native_block_optimization(
            stage,
            result.legalization.native_gate_legalization,
            topology=replace(topology, legalization_identity="0" * 64),
            coupling_map=coupling,
            snapshot=snapshot,
            evaluated_at=_NOW,
        )


def test_direct_static_blocks_bind_raw_input_and_replay_whole_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._rust")
    from flagquantum.compiler.artifacts.static_block_compilation import (
        _compile_static_block_artifact,
        _verify_static_block_compilation,
    )

    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "0")
    circuit = CircuitIR(
        3,
        (
            Instruction("h", (2,)),
            Instruction("cx", (2, 0)),
            Instruction("rz", (2,), {"theta": -0.4}),
            Instruction("cx", (2, 0)),
        ),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    artifact = ProgramArtifactV2.from_circuit_ir(circuit, producer="block-source")
    coupling = CouplingMap(3, ((0, 1), (1, 2)))
    snapshot = _snapshot(
        native_gates=(("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    )
    built = _compile_static_block_artifact(
        artifact,
        snapshot=snapshot,
        coupling_map=coupling,
        evaluated_at=_NOW,
        producer="target",
    )
    assert built.source_artifact.artifact_identity == artifact.artifact_identity
    assert built.members == ((0, 1, 2, 3),)
    assert built.physical_plan.final_logical_to_physical == (0, 1, 2)
    assert sum(op.name == "cz" for op in built.program) == (
        3 * len(built.physical_plan.mapping_transitions)
    )
    decoded = read_program_artifact_json(built.executable_artifact.to_json())
    assert decoded == built.executable_artifact
    _verify_static_block_compilation(
        built, coupling_map=coupling, snapshot=snapshot, evaluated_at=_NOW
    )
    with pytest.raises(
        ArtifactCompilationError, match="source evidence does not replay"
    ):
        _verify_static_block_compilation(
            replace(built, members=((0, 2, 1, 3),)),
            coupling_map=coupling,
            snapshot=snapshot,
            evaluated_at=_NOW,
        )


def test_direct_static_physical_compaction_replays_before_emission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    from flagquantum.compiler.artifacts.static_block_compilation import (
        _compile_static_block_artifact,
        _DirectRoutingReceipt,
        _verify_static_block_compilation,
    )
    from flagquantum.compiler.artifacts.target_conformance import (
        TargetConformanceError,
        verify_target_emission,
    )
    from flagquantum.compiler.formats.target_emission import (
        EMISSION_PROFILES,
        _bind_emission,
    )
    from flagquantum.compiler.lowering.schedule_legalization import (
        schedule_circuit_dependencies,
    )

    circuit = CircuitIR(
        2,
        (
            Instruction("rx", (0,), {"theta": 0.1}),
            Instruction("rz", (1,), {"theta": 0.4}),
            Instruction("rx", (0,), {"theta": 0.2}),
        ),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1)),),
    )
    snapshot = _snapshot(
        native_gates=(("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    )
    coupling = CouplingMap(2, ((0, 1),))
    built = _compile_static_block_artifact(
        circuit,
        snapshot=snapshot,
        coupling_map=coupling,
        evaluated_at=_NOW,
        producer="target",
        compact_physical=True,
    )
    assert built.source is circuit
    assert built.source_content_hash == circuit.content_hash
    assert len(built.physical_plan.program.instructions) == 3
    assert len(built.program.instructions) == 2
    assert built.executable_artifact.circuit_content_hash == built.program.content_hash
    assert (
        verify_target_emission(built.emission, built.output_legalization)
        == built.conformance
    )
    assert built.output_legalization.schedule == schedule_circuit_dependencies(
        built.program, target_snapshot_id=snapshot.snapshot_id
    )

    def reject_search(*args, **kwargs):
        pytest.fail("verification should replay the selected route without searching")

    monkeypatch.setattr(rust, "compile_static_candidates", reject_search)
    _verify_static_block_compilation(
        built, coupling_map=coupling, snapshot=snapshot, evaluated_at=_NOW
    )
    first, *remaining = built.program.instructions
    for altered_output in (
        replace(
            built.program,
            instructions=(replace(first, params={"theta": 0.25}), *remaining),
        ),
        replace(
            built.program,
            instructions=(replace(first, metadata={"extra": True}), *remaining),
        ),
        replace(built.program, measurements=(MeasurementNode("samples", (1, 0)),)),
    ):
        with pytest.raises(
            ArtifactCompilationError, match="rotation compaction does not replay"
        ):
            _verify_static_block_compilation(
                replace(
                    built,
                    output_legalization=replace(
                        built.output_legalization, program=altered_output
                    ),
                ),
                coupling_map=coupling,
                snapshot=snapshot,
                evaluated_at=_NOW,
            )
    for damaged_text in (
        built.emission.text.replace("rz(0.4)", "rz(0.5)"),
        built.emission.text.replace("rz(0.4)", "rz(0.40)"),
        built.emission.text.replace("rz(0.4)", "pow(-1) @ rz(0.4)"),
    ):
        assert damaged_text != built.emission.text
        forged_emission = _bind_emission(
            built.output_legalization,
            EMISSION_PROFILES["openqasm-3.0"],
            damaged_text,
            built.program.content_hash,
        )
        with pytest.raises(TargetConformanceError, match="gate .* does not replay"):
            _verify_static_block_compilation(
                replace(built, emission=forged_emission),
                coupling_map=coupling,
                snapshot=snapshot,
                evaluated_at=_NOW,
            )
    assert isinstance(built.routing, _DirectRoutingReceipt)
    altered_grouped = replace(built.routing.grouped, metadata={"modified": True})
    with pytest.raises(ArtifactCompilationError, match="source binding does not match"):
        _verify_static_block_compilation(
            replace(built, routing=replace(built.routing, grouped=altered_grouped)),
            coupling_map=coupling,
            snapshot=snapshot,
            evaluated_at=_NOW,
        )
    records, pre_restore, layers = json.loads(built.routing.encoded)
    records[0][3][0][3] += 0.25
    forged = json.dumps((records, pre_restore, layers), separators=(",", ":")).encode()
    with pytest.raises(
        ArtifactCompilationError, match="lowering evidence does not replay"
    ):
        _verify_static_block_compilation(
            replace(
                built,
                routing=replace(
                    built.routing,
                    encoded=forged,
                    identity=hashlib.sha256(forged).hexdigest(),
                ),
            ),
            coupling_map=coupling,
            snapshot=snapshot,
            evaluated_at=_NOW,
        )
    with pytest.raises(
        ArtifactCompilationError, match="rotation compaction does not replay"
    ):
        _verify_static_block_compilation(
            replace(built, compact_physical=False),
            coupling_map=coupling,
            snapshot=snapshot,
            evaluated_at=_NOW,
        )


def test_direct_static_pulses_preserve_order_on_asymmetric_cx_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    from flagquantum.compiler.artifacts.static_block_compilation import (
        _compile_static_block_artifact,
        _verify_static_block_compilation,
    )
    from flagquantum.compiler.artifacts.static_route_receipt import (
        _serialize_static_route_receipt,
        _verify_serialized_static_route,
    )
    from flagquantum.compiler.artifacts.target_conformance import (
        TargetConformanceError,
        verify_target_emission,
    )
    from flagquantum.compiler.formats.target_emission import (
        EMISSION_PROFILES,
        _bind_emission,
    )
    from flagquantum.simulation.statevector.local import run_local_statevector

    source = CircuitIR(
        3,
        (
            Instruction("h", (2,)),
            Instruction("cx", (0, 2)),
            Instruction("rz", (0,), {"theta": 0.37}),
            Instruction("ry", (1,), {"theta": -0.23}),
            Instruction("cx", (2, 0)),
        ),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    snapshot = _snapshot(
        native_gates=(("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ())),
    )
    coupling = DirectedCouplingMap(3, ((1, 0), (1, 2)))
    source_artifact = ProgramArtifactV2.from_circuit_ir(source, producer="pulse-source")
    built = _compile_static_block_artifact(
        source_artifact,
        snapshot=snapshot,
        coupling_map=coupling,
        producer="pulse-target",
        evaluated_at=_NOW,
        compact_physical=True,
    )
    assert built.program.metadata["routing"]["mapping_restored"]
    assert built.program.metadata["routing"]["direction_semantics"] == "directed_cx"
    assert any(op.name == "cx" for op in built.program.instructions)
    assert all(
        op.name in {"rz", "sx", "x", "cx"}
        and (op.name != "cx" or coupling.has_edge(*op.wires))
        for op in built.program.instructions
    )
    assert (
        verify_target_emission(built.emission, built.output_legalization)
        == built.conformance
    )
    assert (
        read_program_artifact_json(built.executable_artifact.to_json())
        == built.executable_artifact
    )

    def full_operator(program: CircuitIR) -> torch.Tensor:
        states = []
        for basis in range(8):
            inputs = tuple(
                Instruction("x", (wire,))
                for wire in range(3)
                if basis & (1 << (2 - wire))
            )
            state = run_local_statevector(
                replace(program, instructions=inputs + program.instructions),
                batch_size=1,
                device=torch.device("cpu"),
                dtype=torch.complex128,
            )
            states.append(state.reshape(-1))
        return torch.stack(states)

    expected, actual = full_operator(source), full_operator(built.program)
    phase = torch.vdot(expected.flatten(), actual.flatten())
    torch.testing.assert_close(
        actual * (phase.conj() / phase.abs()), expected, atol=1e-12, rtol=0
    )

    def reject_search(*args, **kwargs):
        pytest.fail("directed pulse verification must replay the selected route")

    monkeypatch.setattr(rust, "compile_static_candidates", reject_search)
    _verify_static_block_compilation(
        built, coupling_map=coupling, snapshot=snapshot, evaluated_at=_NOW
    )
    serialized = _serialize_static_route_receipt(built)
    replay_receipt = partial(
        _verify_serialized_static_route,
        source_artifact=source_artifact,
        executable_artifact=built.executable_artifact,
        snapshot=snapshot,
        coupling_map=coupling,
        evaluated_at=_NOW,
    )
    assert replay_receipt(serialized).legalization_identity == (
        built.output_legalization.legalization_identity
    )
    control, target = next(op.wires for op in built.program if op.name == "cx")
    altered_text = built.emission.text.replace(
        f"cx q[{control}], q[{target}];", f"cx q[{target}], q[{control}];", 1
    )
    assert altered_text != built.emission.text
    altered_emission = _bind_emission(
        built.output_legalization,
        EMISSION_PROFILES["openqasm-3.0"],
        altered_text,
        built.program.content_hash,
    )
    with pytest.raises(TargetConformanceError, match="gate .* does not replay"):
        _verify_static_block_compilation(
            replace(built, emission=altered_emission),
            coupling_map=coupling,
            snapshot=snapshot,
            evaluated_at=_NOW,
        )
    altered = json.loads(serialized)
    altered["final_schedule"] = "0" * 64
    with pytest.raises(
        ArtifactCompilationError, match="executable binding does not replay"
    ):
        replay_receipt(json.dumps(altered))
    with pytest.raises(ArtifactCompilationError, match="routing target does not match"):
        _verify_static_block_compilation(
            built,
            coupling_map=DirectedCouplingMap(3, ((0, 1), (2, 1))),
            snapshot=snapshot,
            evaluated_at=_NOW,
        )


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("initial_layout", [None, (2, 1, 0)])
def test_native_pipeline_compiler_restores_both_placements(
    directed: bool,
    initial_layout: tuple[int, ...] | None,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.target_conformance import (
        TargetConformanceError,
        verify_target_emission,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.simulation.statevector.local import run_local_statevector

    if directed:
        coupling = DirectedCouplingMap(3, ((1, 0), (1, 2)))
        basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    else:
        coupling = CouplingMap.line(3)
        basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    snapshot = _snapshot(native_gates=basis, maximum_program_operations=512)
    source = CircuitIR(
        3,
        (
            Instruction("ry", (0,), {"theta": 0.37}),
            Instruction("cx", (0, 2)),
            Instruction("rz", (2,), {"theta": -0.26}),
            Instruction("cx", (2, 0)),
            Instruction("x", (1,)),
        ),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    artifact = ProgramArtifactV2.from_circuit_ir(source, producer="upstream-test")
    prepared = _prepare_upstream_compiler(snapshot, coupling, evaluated_at=_NOW)
    compiled = prepared.compile(
        artifact,
        producer="upstream-test",
        initial_layout=initial_layout,
    )
    assert compiled.source_content_hash == source.content_hash
    assert compiled.initial_layout != (0, 1, 2) or compiled.final_layout != (0, 1, 2)
    if initial_layout is not None:
        assert compiled.initial_layout == initial_layout
    assert (
        prepared.compile(
            source,
            producer="upstream-test",
            initial_layout=initial_layout,
        ).executable_artifact
        == compiled.executable_artifact
    )
    assert (
        verify_target_emission(compiled.emission, compiled.legalization)
        == compiled.conformance
    )
    assert read_program_artifact_json(compiled.executable_artifact.to_json()) == (
        compiled.executable_artifact
    )
    assert all(
        op.name in dict(basis) and (len(op.wires) != 2 or coupling.has_edge(*op.wires))
        for op in compiled.program
    )

    def full_operator(
        program: CircuitIR,
        initial: tuple[int, ...] = (0, 1, 2),
        final: tuple[int, ...] = (0, 1, 2),
    ) -> torch.Tensor:
        states = []
        for basis_index in range(8):
            inputs = tuple(
                Instruction("x", (physical,))
                for logical, physical in enumerate(initial)
                if basis_index & (1 << (2 - logical))
            )
            state = run_local_statevector(
                replace(program, instructions=inputs + program.instructions),
                batch_size=1,
                device=torch.device("cpu"),
                dtype=torch.complex128,
            )
            states.append(state.reshape(2, 2, 2).permute(final).reshape(-1))
        return torch.stack(states)

    expected, actual = full_operator(source), full_operator(compiled.program)
    phase = compiled.global_phase
    torch.testing.assert_close(
        actual * complex(math.cos(phase), math.sin(phase)),
        expected,
        atol=1e-12,
        rtol=0,
    )
    sampled = prepared.compile_samples(artifact, initial_layout=initial_layout)
    from_source = prepared.compile_samples(source, initial_layout=initial_layout)
    assert sampled == from_source
    object.__setattr__(artifact, "circuit_content_hash", "0" * 64)
    with pytest.raises(ArtifactCompilationError, match="content does not match"):
        prepared.compile_samples(artifact, initial_layout=initial_layout)
    replay = sampled.verify(sampled.openqasm)
    assert sampled.initial_layout == compiled.initial_layout
    assert sampled.final_layout == compiled.final_layout == replay.measurements[0].wires
    assert sum(len(op.wires) == 2 for op in replay) < sum(
        len(op.wires) == 2 for op in compiled.program
    )
    projected = full_operator(replay, sampled.initial_layout, sampled.final_layout)
    phase = torch.vdot(expected.flatten(), projected.flatten())
    torch.testing.assert_close(
        projected * (phase.conj() / phase.abs()),
        expected,
        atol=1e-12,
        rtol=0,
    )
    lines = sampled.openqasm.splitlines()
    lines[-1] = f"c[2] = measure q[{sampled.final_layout[0]}];"
    with pytest.raises(TargetConformanceError, match="measurement"):
        sampled.verify("\n".join(lines))


@pytest.mark.parametrize("requires_routing", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("initial_layout", [None, (3, 0, 4)])
def test_upstream_sample_layout_on_wider_device(
    requires_routing: bool,
    directed: bool,
    initial_layout: tuple[int, ...] | None,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.simulation.statevector.local import run_local_statevector

    width = 5
    if directed:
        coupling = DirectedCouplingMap(width, ((1, 0), (1, 2), (3, 2), (3, 4)))
        basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    else:
        coupling = CouplingMap.line(width)
        basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    instructions = (
        Instruction("ry", (0,), {"theta": 0.37}),
        Instruction("cx", (0, 2)),
        Instruction("cx", (1, 2)),
        Instruction("swap", (0, 2)),
    )
    if requires_routing:
        instructions += (Instruction("cx", (2, 1)),)
    source = CircuitIR(
        3,
        instructions,
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    compiler = _prepare_upstream_compiler(
        _snapshot(width=width, native_gates=basis),
        coupling,
        evaluated_at=_NOW,
    )
    with pytest.raises(ArtifactCompilationError, match="requires equal widths"):
        compiler.compile(source, producer="upstream-test")
    result = compiler.compile_samples(source, initial_layout=initial_layout)
    artifact = ProgramArtifactV2.from_circuit_ir(source, producer="upstream-test")
    assert compiler.compile_samples(artifact, initial_layout=initial_layout) == result
    if initial_layout is not None:
        assert result.initial_layout == initial_layout
    device = result.verify(result.openqasm)
    assert device.n_wires == width and device.shape == (2**width,)
    assert "qubit[5] q;\nbit[3] c;" in result.openqasm
    assert device.measurements[0].wires == result.final_layout
    assert all(len(op.wires) == 1 or coupling.has_edge(*op.wires) for op in device)
    if requires_routing:
        assert sum(len(op.wires) == 2 for op in device) > 3

    def simulate(
        program: CircuitIR, basis_index: int, placement: tuple[int, ...]
    ) -> torch.Tensor:
        inputs = tuple(
            Instruction("x", (physical,))
            for logical, physical in enumerate(placement)
            if basis_index & (1 << (2 - logical))
        )
        return run_local_statevector(
            replace(program, instructions=inputs + program.instructions),
            batch_size=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )

    workspace = tuple(slot for slot in range(width) if slot not in result.final_layout)
    output_order = result.final_layout + workspace
    phase = result.upstream_global_phase
    for index in range(8):
        expected = torch.zeros((8, 4), dtype=torch.complex128)
        expected[:, 0] = simulate(source, index, (0, 1, 2)).reshape(-1)
        state = simulate(device, index, result.initial_layout)
        actual = state.reshape((2,) * width).permute(output_order).reshape(8, 4)
        torch.testing.assert_close(
            actual * complex(math.cos(phase), math.sin(phase)),
            expected,
            atol=1e-12,
            rtol=0,
        )


def test_upstream_sample_receipt_replays_wider_projected_readout() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_sample_artifact import (
        _compile_upstream_sample_device,
        _replay_upstream_sample_device,
        _seal_upstream_sample_device,
        _verify_upstream_sample_recompilation,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.compiler.formats.openqasm import emit_openqasm
    from flagquantum.simulation.statevector.local import run_local_statevector

    coupling = DirectedCouplingMap(5, ((0, 1), (2, 1), (2, 3), (4, 3)))
    basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    snapshot = _snapshot(width=5, native_gates=basis)
    prepared = _prepare_upstream_compiler(snapshot, coupling, evaluated_at=_NOW)
    logical = CircuitIR(
        3,
        (
            Instruction("h", (2,)),
            Instruction("cx", (2, 0)),
            Instruction("ry", (1,), {"theta": 0.7}),
        ),
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
        dtype="complex128",
    )
    source = ProgramArtifactV2.from_circuit_ir(
        logical, producer="projected-sampling-test"
    )
    artifact = _compile_upstream_sample_device(
        source, prepared, initial_layout=(4, 0, 2)
    )
    replay = partial(
        _replay_upstream_sample_device,
        snapshot=snapshot,
        coupling=coupling,
        evaluated_at=_NOW,
    )
    compiled = replay(artifact, source, expected_identity=artifact.identity)
    physical = compiled.legalization.program
    assert compiled.initial_layout == (4, 0, 2)
    assert physical.n_wires == 5
    assert physical.measurements[0].wires == compiled.final_layout
    evidence = json.loads(artifact.receipt)
    emission, conformance = compiled.device_evidence
    assert evidence["emission"] == emission.emission_identity
    assert evidence["conformance"] == conformance.conformance_identity
    assert evidence["reconstructed_circuit"] == conformance.reconstructed_circuit_hash
    assert (
        emission.target_legalization_identity
        == compiled.legalization.legalization_identity
    )
    assert (
        emission.schedule_identity == compiled.legalization.schedule.schedule_identity
    )
    assert (
        conformance.reconstructed_program.measurements[0].wires == compiled.final_layout
    )

    for field in ("emission", "conformance", "reconstructed_circuit"):
        forged = replace(
            artifact,
            receipt=json.dumps(
                {**evidence, field: "0" * 64},
                separators=(",", ":"),
                sort_keys=True,
            ),
        )
        with pytest.raises(ArtifactCompilationError, match="receipt binding mismatch"):
            replay(forged, source, expected_identity=forged.identity)

    legacy = {
        key: value
        for key, value in evidence.items()
        if key not in {"emission", "conformance", "reconstructed_circuit"}
    }
    legacy["schema"] = "flagquantum.experimental.upstream_sample_device.v1"
    legacy_artifact = replace(
        artifact,
        receipt=json.dumps(
            legacy,
            separators=(",", ":"),
            sort_keys=True,
        ),
    )
    assert (
        replay(legacy_artifact, source, expected_identity=legacy_artifact.identity)
        == compiled
    )
    for accepted in (artifact, legacy_artifact):
        assert (
            _verify_upstream_sample_recompilation(
                accepted,
                source,
                prepared,
                initial_layout=(4, 0, 2),
            )
            == compiled
        )

    rewritten = replace(
        physical,
        instructions=(Instruction("x", (4,)), *physical.instructions),
    )
    forged = _seal_upstream_sample_device(
        source,
        replace(
            compiled,
            legalization=prepared._legalize(rewritten),
            openqasm=emit_openqasm(
                rewritten, version=3.0, result_qubits=compiled.final_layout
            ),
        ),
        coupling,
        seed=19,
        initial_layout=(4, 0, 2),
    )
    assert (
        replay(forged, source, expected_identity=forged.identity).legalization.program
        == rewritten
    )
    with pytest.raises(
        ArtifactCompilationError, match="does not match native recompilation"
    ):
        _verify_upstream_sample_recompilation(
            forged,
            source,
            prepared,
            initial_layout=(4, 0, 2),
        )

    def state(program: CircuitIR) -> torch.Tensor:
        return run_local_statevector(
            program,
            batch_size=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )

    unused = tuple(slot for slot in range(5) if slot not in compiled.final_layout)
    actual = (
        state(physical)
        .reshape((2,) * 5)
        .permute(*compiled.final_layout, *unused)
        .reshape(8, 4)
    )
    phase = compiled.upstream_global_phase
    torch.testing.assert_close(
        actual[:, 0] * complex(math.cos(phase), math.sin(phase)),
        state(logical).reshape(8),
        atol=1e-12,
        rtol=0,
    )
    assert torch.max(torch.abs(actual[:, 1:])) < 1e-12

    script = """
import importlib.abc
import json
import sys
from datetime import datetime

sys.path[:] = json.loads(sys.argv[1])
class BlockOptionalCompilers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"qiskit", "cirq"} or fullname.endswith("._native_compiler"):
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, BlockOptionalCompilers())
from flagquantum.compiler.artifacts.upstream_sample_artifact import (
    _UpstreamSampleDeviceArtifact,
    _replay_upstream_sample_device,
)
from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap
from flagquantum.core._artifacts import read_program_artifact_json
from flagquantum.core.target_capabilities import TargetCapabilitySnapshot

packet = json.load(sys.stdin)
result = _replay_upstream_sample_device(
    _UpstreamSampleDeviceArtifact(packet["openqasm"], packet["receipt"]),
    read_program_artifact_json(packet["source"]),
    TargetCapabilitySnapshot.from_dict(packet["snapshot"]),
    DirectedCouplingMap(packet["width"], tuple(map(tuple, packet["edges"]))),
    expected_identity=sys.argv[2],
    evaluated_at=datetime.fromisoformat(packet["evaluated_at"]),
)
print(result.legalization.schedule.schedule_identity)
"""
    packet = json.dumps(
        {
            "openqasm": artifact.openqasm,
            "receipt": artifact.receipt,
            "source": source.to_json(),
            "snapshot": snapshot.to_dict(),
            "width": coupling.n_qubits,
            "edges": coupling.edges,
            "evaluated_at": _NOW.isoformat(),
        }
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, json.dumps(sys.path), artifact.identity],
        input=packet,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == compiled.legalization.schedule.schedule_identity

    other_source = ProgramArtifactV2.from_circuit_ir(logical, producer="other-source")
    with pytest.raises(ArtifactCompilationError, match="receipt binding mismatch"):
        replay(artifact, other_source, expected_identity=artifact.identity)
    wrong_text = replace(artifact, openqasm=artifact.openqasm + "\n")
    with pytest.raises(ArtifactCompilationError, match="receipt binding mismatch"):
        replay(wrong_text, source, expected_identity=artifact.identity)
    fields = json.loads(artifact.receipt)
    fields["final_layout"] = list(reversed(compiled.final_layout))
    wrong_readout = replace(artifact, receipt=json.dumps(fields))
    with pytest.raises(ArtifactCompilationError, match="receipt identity mismatch"):
        replay(wrong_readout, source, expected_identity=artifact.identity)
    with pytest.raises(
        ArtifactCompilationError, match="projected terminal measurement"
    ):
        replay(wrong_readout, source, expected_identity=wrong_readout.identity)
    lines = artifact.openqasm.splitlines()
    lines.insert(4, "cx q[0], q[4];")
    illegal_text = "\n".join(lines) + "\n"
    fields = json.loads(artifact.receipt)
    fields["openqasm_sha256"] = hashlib.sha256(illegal_text.encode()).hexdigest()
    illegal_gate = replace(artifact, openqasm=illegal_text, receipt=json.dumps(fields))
    with pytest.raises(
        ArtifactCompilationError, match="violates target topology or basis"
    ):
        replay(illegal_gate, source, expected_identity=illegal_gate.identity)


@pytest.mark.parametrize("physical_width", [3, 5])
def test_upstream_sample_execution_retains_binding_and_logical_order(
    physical_width: int,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.target_conformance import (
        TargetConformanceError,
        verify_target_emission,
    )
    from flagquantum.compiler.artifacts.upstream_sample_artifact import (
        _compile_upstream_sample_device,
        _replay_upstream_sample_device,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.core._artifacts import ArtifactKind, ProgramArtifactV3
    from flagquantum.runtime.compilation_evidence import (
        validate_executable_result_samples,
    )
    from flagquantum.runtime.target_emulation import _emulate_upstream_sample_device

    coupling = DirectedCouplingMap(
        physical_width,
        ((physical_width - 1, 0), *((q, q + 1) for q in range(physical_width - 2))),
    )
    basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    snapshot = _snapshot(width=physical_width, native_gates=basis)
    prepared = _prepare_upstream_compiler(snapshot, coupling, evaluated_at=_NOW)
    symbolic = ProgramArtifactV2.from_circuit_ir(
        CircuitIR(
            3,
            (
                Instruction("rx", (0,), {"theta": Parameter("theta")}),
                Instruction("cx", (0, 1)),
            ),
            dtype="complex128",
            measurements=(MeasurementNode("samples", (0, 1, 2)),),
        ),
        producer="upstream-symbolic-test",
    )
    binding = bind_circuit_artifact(
        symbolic, {"theta": math.pi}, producer="upstream-binding-test"
    )
    initial = (physical_width - 1, 0, 1)
    artifact = _compile_upstream_sample_device(
        binding, prepared, initial_layout=initial
    )
    receipt = json.loads(artifact.receipt)
    assert receipt["source_artifact"] == symbolic.artifact_identity
    assert receipt["circuit_artifact"] == binding.bound_artifact.artifact_identity
    assert receipt["binding_identity"] == binding.binding_identity
    assert tuple(receipt["final_layout"]) == initial

    compiled = _replay_upstream_sample_device(
        artifact,
        binding,
        snapshot,
        coupling,
        expected_identity=artifact.identity,
        evaluated_at=_NOW,
    )
    emission, conformance = compiled.device_evidence
    # Check what the existing wire format can express. Allocation and physical
    # plan IDs are test placeholders, so this is only a codec round trip.
    envelope = ProgramArtifactV3(
        kind=ArtifactKind.EXECUTABLE,
        producer="upstream-projection-codec-test",
        profile={
            "name": emission.profile,
            "media_type": emission.media_type,
            "encoding": "utf-8",
        },
        payload=emission.text,
        circuit_content_hash=emission.source_circuit_hash,
        requirements=compiled.legalization.requirements,
        target={"snapshot_id": snapshot.snapshot_id},
        compilation={
            "target_legalization_identity": emission.target_legalization_identity,
            "physical_plan_identity": "a" * 64,
            "allocation_identity": "b" * 64,
            "schedule_identity": emission.schedule_identity,
            "emission_identity": emission.emission_identity,
            "conformance_identity": conformance.conformance_identity,
        },
        parameter_schema={"binding": "fully_bound", "parameters": []},
        result_schema={
            "kind": "samples",
            "logical_wires": [0, 1, 2],
            "physical_result_slots": list(compiled.final_layout),
            "ordering": "logical_wire_order",
            "shots_source": "execution_request",
        },
    )
    loaded = read_program_artifact_json(envelope.to_json())
    assert isinstance(loaded, ProgramArtifactV3)
    assert loaded == envelope
    assert loaded.payload == artifact.openqasm
    assert tuple(loaded.result_schema["physical_result_slots"]) == initial
    with pytest.raises(TargetConformanceError, match="terminal full-register samples"):
        verify_target_emission(emission, compiled.legalization)
    samples = torch.tensor([[1, 1, 0]])
    assert validate_executable_result_samples(loaded, samples) is samples
    with pytest.raises(ExecutionError, match="result sample width"):
        validate_executable_result_samples(loaded, torch.zeros((1, 4)))

    run = partial(
        _emulate_upstream_sample_device,
        artifact,
        snapshot=snapshot,
        coupling=coupling,
        expected_identity=artifact.identity,
        evaluated_at=_NOW,
        seed=19,
    )
    result = run(binding, shots=7)
    assert result.counts == {"110": 7}
    assert result.shots == 7
    legacy = {
        key: value
        for key, value in receipt.items()
        if key not in {"emission", "conformance", "reconstructed_circuit"}
    }
    legacy["schema"] = "flagquantum.experimental.upstream_sample_device.v2"
    legacy_artifact = replace(
        artifact,
        receipt=json.dumps(
            legacy,
            separators=(",", ":"),
            sort_keys=True,
        ),
    )
    assert (
        _emulate_upstream_sample_device(
            legacy_artifact,
            binding,
            snapshot,
            coupling,
            expected_identity=legacy_artifact.identity,
            shots=7,
            seed=19,
            evaluated_at=_NOW,
        ).counts
        == result.counts
    )
    with pytest.raises(ExecutionError, match="limits.maximum_shots"):
        run(binding, shots=4097)
    with pytest.raises(ArtifactCompilationError, match="receipt binding mismatch"):
        run(binding.bound_artifact, shots=7)
    other_binding = bind_circuit_artifact(
        symbolic, {"theta": 0.0}, producer="upstream-binding-test"
    )
    with pytest.raises(ArtifactCompilationError, match="receipt binding mismatch"):
        run(other_binding, shots=7)

    stochastic = bind_circuit_artifact(
        symbolic,
        {"theta": math.pi / 2},
        producer="upstream-binding-test",
    )
    stochastic_artifact = _compile_upstream_sample_device(
        stochastic, prepared, initial_layout=initial
    )
    sample = partial(
        _emulate_upstream_sample_device,
        stochastic_artifact,
        stochastic,
        snapshot,
        coupling,
        expected_identity=stochastic_artifact.identity,
        evaluated_at=_NOW,
        shots=128,
    )
    seeded = sample(seed=19)
    assert set(seeded.counts) == {"000", "110"}
    assert seeded.counts == sample(seed=19).counts


@pytest.mark.parametrize("target_basis", ["rotational_cz", "pulse_cz", "directed_cx"])
def test_upstream_standard_unitary_registry_preserves_full_operators(
    target_basis: str,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.core.operators.schema import OPERATOR_SCHEMAS
    from flagquantum.simulation.statevector.local import run_local_statevector

    if target_basis == "directed_cx":
        coupling = DirectedCouplingMap(4, ((1, 0), (1, 2), (3, 2)))
        basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    elif target_basis == "pulse_cz":
        coupling = CouplingMap.line(4)
        basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cz", ()))
    else:
        coupling = CouplingMap.line(4)
        basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    compiler = _prepare_upstream_compiler(
        _snapshot(width=4, native_gates=basis),
        coupling,
        evaluated_at=_NOW,
    )

    def state(
        program: CircuitIR, basis_index: int, placement: tuple[int, ...]
    ) -> torch.Tensor:
        inputs = tuple(
            Instruction("x", (wire,))
            for logical, wire in enumerate(placement)
            if basis_index & (1 << (2 - logical))
        )
        return run_local_statevector(
            replace(program, instructions=inputs + program.instructions),
            batch_size=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )

    angles = {"theta": 0.37, "phi": -0.21, "lbd": 0.58}
    for schema in OPERATOR_SCHEMAS.values():
        if not schema.unitary:
            continue
        source = CircuitIR(
            3,
            (
                Instruction(
                    schema.opcode,
                    (2, 0, 1)[: schema.arity],
                    {name: angles[name] for name in schema.parameters},
                ),
            ),
            dtype="complex128",
            measurements=(MeasurementNode("samples", (0, 1, 2)),),
        )
        result = compiler.compile_samples(source)
        device = result.verify(result.openqasm)
        idle = next(slot for slot in range(4) if slot not in result.final_layout)
        phase = complex(
            math.cos(result.upstream_global_phase),
            math.sin(result.upstream_global_phase),
        )
        for index in range(8):
            expected = torch.zeros((8, 2), dtype=torch.complex128)
            expected[:, 0] = state(source, index, (0, 1, 2)).reshape(-1)
            actual = state(device, index, result.initial_layout)
            actual = (
                actual.reshape(2, 2, 2, 2)
                .permute(*result.final_layout, idle)
                .reshape(8, 2)
            )
            torch.testing.assert_close(
                phase * actual,
                expected,
                atol=1e-12,
                rtol=0,
                msg=lambda error, opcode=schema.opcode, index=index: f"{opcode}, input {index}: {error}",
            )


def test_symmetric_pulse_restores_layout_with_absolute_phase() -> None:
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _restore_word_with_phase,
    )

    instructions, phase = _restore_word_with_phase(
        CouplingMap.line(2),
        ("rz", "sx", "x", "cz"),
        ((0, 1),),
    )
    assert sum(op.name == "cz" for op in instructions) == 3
    assert all(op.name in {"rz", "sx", "cz"} for op in instructions)
    states = torch.eye(4, dtype=torch.complex128)
    program = CircuitIR(2, tuple(instructions), dtype="complex128")
    actual = torch.stack(
        [
            fq.run(fq.Circuit.from_ir(program), initial_state=state)
            .statevector()
            .reshape(-1)
            for state in states
        ]
    )
    correction = complex(math.cos(phase), math.sin(phase))
    torch.testing.assert_close(
        correction * actual, states[[0, 2, 1, 3]], atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("directed", [False, True])
def test_upstream_custom_unitaries_preserve_operand_order_and_phase(
    directed: bool,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_sample_artifact import (
        _compile_upstream_sample_device,
        _verify_upstream_sample_recompilation,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.simulation.statevector.local import run_local_statevector

    if directed:
        coupling = DirectedCouplingMap(4, ((0, 1), (2, 1), (2, 3)))
        basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    else:
        coupling = CouplingMap.line(4)
        basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    snapshot = _snapshot(width=4, native_gates=basis)
    compiler = _prepare_upstream_compiler(snapshot, coupling, evaluated_at=_NOW)
    generator = torch.Generator().manual_seed(19)
    one = torch.linalg.qr(
        torch.randn((2, 2), generator=generator, dtype=torch.complex128)
    ).Q
    two = torch.linalg.qr(
        torch.randn((4, 4), generator=generator, dtype=torch.complex128)
    ).Q
    source = CircuitIR(
        3,
        (
            Instruction("local_matrix", (0,), matrix=one),
            Instruction("pair_matrix", (2, 0), matrix=two),
        ),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    bound = ProgramArtifactV2.from_circuit_ir(source, producer="matrix-synthesis-test")
    initial = (3, 0, 2)
    artifact = _compile_upstream_sample_device(bound, compiler, initial_layout=initial)
    verified = _verify_upstream_sample_recompilation(
        artifact, bound, compiler, initial_layout=initial
    )
    device = verified.verify(artifact.openqasm)
    assert verified.initial_layout == initial
    sequences = replace(
        source,
        instructions=tuple(
            replace(instruction, matrix=instruction.matrix.tolist())
            for instruction in source.instructions
        ),
    )
    assert (
        compiler.compile_samples(sequences, initial_layout=initial).openqasm
        == artifact.openqasm
    )
    idle = next(wire for wire in range(4) if wire not in verified.final_layout)
    phase = complex(
        math.cos(verified.upstream_global_phase),
        math.sin(verified.upstream_global_phase),
    )

    def state(
        program: CircuitIR, index: int, placement: tuple[int, ...]
    ) -> torch.Tensor:
        inputs = tuple(
            Instruction("x", (wire,))
            for bit, wire in enumerate(placement)
            if index & (4 >> bit)
        )
        return run_local_statevector(
            replace(program, instructions=inputs + program.instructions),
            batch_size=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )

    for index in range(8):
        expected = torch.zeros((8, 2), dtype=torch.complex128)
        expected[:, 0] = state(source, index, (0, 1, 2)).reshape(8)
        actual = state(device, index, initial).reshape(2, 2, 2, 2)
        actual = actual.permute(*verified.final_layout, idle).reshape(8, 2)
        torch.testing.assert_close(phase * actual, expected, atol=1e-10, rtol=0)

    invalid = replace(
        source, instructions=(Instruction("bad_matrix", (0,), matrix=2 * one),)
    )
    with pytest.raises(ArtifactCompilationError, match="must satisfy"):
        compiler.compile_samples(invalid)


@pytest.mark.parametrize(
    ("coupling", "declared", "basis"),
    (
        (CouplingMap.line(3), ("rz", "sx", "cx", "ecr"), ("rz", "sx", "cx")),
        (
            DirectedCouplingMap(3, ((0, 1), (2, 1))),
            ("rx", "rz", "cx"),
            ("rx", "rz", "cx"),
        ),
        (
            CouplingMap.line(3),
            ("cz", "x", "sx", "rz", "rx", "cx"),
            ("rz", "sx", "x", "cz"),
        ),
    ),
)
def test_native_target_basis_is_selected_from_snapshot(
    coupling: CouplingMap | DirectedCouplingMap,
    declared: tuple[str, ...],
    basis: tuple[str, ...],
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.compiler.registers.primitives.global_phase import scalar_phase_ir
    from flagquantum.simulation.statevector.local import run_local_statevector

    snapshot = _snapshot(
        width=3,
        maximum_program_operations=512,
        native_gates=tuple(
            (gate, ("theta",) if gate in ("rx", "rz") else ()) for gate in declared
        ),
    )
    compiler = _prepare_upstream_compiler(snapshot, coupling, evaluated_at=_NOW)
    assert compiler.basis == basis
    source = CircuitIR(
        3,
        (
            Instruction("h", (0,)),
            Instruction("cx", (0, 2)),
            Instruction("rz", (2,), {"theta": 0.3}),
        ),
        dtype="complex128",
    )
    layout = (2, 1, 0)
    legalized, initial, _, phase, restoration = compiler._compile_restored_unitary(
        source, initial_layout=layout
    )
    assert initial == layout
    native = legalized.program
    assert all(op.name in basis for op in native.instructions)
    assert all(
        coupling.has_edge(*op.wires) for op in native.instructions if len(op.wires) == 2
    )
    compiled = replace(
        native,
        instructions=native.instructions + scalar_phase_ir(0, phase + restoration),
    )

    def simulate(program: CircuitIR, inputs: tuple[Instruction, ...]) -> torch.Tensor:
        return run_local_statevector(
            replace(program, instructions=inputs + program.instructions),
            batch_size=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )

    for state in range(8):
        inputs = tuple(
            Instruction("x", (wire,)) for wire in range(3) if state & (4 >> wire)
        )
        torch.testing.assert_close(
            simulate(compiled, inputs), simulate(source, inputs), atol=1e-10, rtol=0
        )


@pytest.mark.parametrize(
    ("basis", "coupling"),
    (
        (
            (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ())),
            DirectedCouplingMap(4, ((0, 1), (2, 1), (2, 3))),
        ),
        (
            (("rx", ("theta",)), ("rz", ("theta",)), ("cx", ()), ("ecr", ())),
            CouplingMap.line(4),
        ),
    ),
)
@pytest.mark.parametrize("initial_layout", (None, (0, 3, 2)))
def test_upstream_feedback_synthesizes_a_conditional_matrix_on_native_target(
    basis: tuple[tuple[str, tuple[str, ...]], ...],
    coupling: CouplingMap | DirectedCouplingMap,
    initial_layout: tuple[int, ...] | None,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_feedback_artifact import (
        _compile_upstream_feedback_device,
        _replay_upstream_feedback_device,
        _verify_upstream_feedback_recompilation,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic

    snapshot = _snapshot(width=4, native_gates=basis)
    compiler = _prepare_upstream_compiler(
        snapshot, coupling, evaluated_at=_NOW, feedback=True
    )
    control = conditional_instruction("cx", (2, 0), classical_bit=0)
    matrix = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    source = CircuitIR(
        3,
        (
            Instruction("x", (2,)),
            Instruction("h", (1,)),
            measurement_instruction(1, classical_bit=0),
            replace(control, name="conditional_matrix", matrix=matrix),
            measurement_instruction(0, classical_bit=1),
        ),
        dtype="complex128",
    )
    artifact = _compile_upstream_feedback_device(
        source, compiler, initial_layout=initial_layout
    )
    _verify_upstream_feedback_recompilation(artifact, source, compiler)
    replay = _replay_upstream_feedback_device(
        artifact, source, snapshot, coupling, evaluated_at=_NOW
    )
    result = run_dynamic(DynamicCircuit.from_ir(replay.program), shots=32, seed=19)
    assert replay.branch_traces
    assert replay.requested_initial_layout == initial_layout
    if initial_layout is not None:
        assert replay.initial_layout == initial_layout
    assert {tuple(row) for row in result.classical_bits.tolist()} == {(0, 0), (1, 1)}
    samples = result.samples[:, replay.final_layout]
    assert torch.equal(samples[:, 0], result.classical_bits[:, 0])
    assert torch.equal(samples[:, 1], result.classical_bits[:, 0])
    assert torch.all(samples[:, 2] == 1)


def test_upstream_static_input_preserves_bound_scalar_rules() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )

    basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    compiler = _prepare_upstream_compiler(
        _snapshot(width=2, native_gates=basis),
        CouplingMap.line(2),
        evaluated_at=_NOW,
    )
    expected = CircuitIR(2, (Instruction("rx", (1,), {"theta": 0.375}),))
    tensor = replace(
        expected,
        instructions=(Instruction("rx", (1,), {"theta": torch.tensor(0.375)}),),
    )
    assert compiler._compile_word(tensor, 19, None) == compiler._compile_word(
        expected, 19, None
    )

    for value in (torch.tensor([0.375]), torch.tensor(0.375, requires_grad=True)):
        unsupported = replace(
            expected, instructions=(Instruction("rx", (1,), {"theta": value}),)
        )
        with pytest.raises(ArtifactCompilationError, match="finite bound angles"):
            compiler._compile_word(unsupported, 19, None)


def test_projected_executable_verification_uses_the_exact_expected_digest() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.projected_handoff import (
        _executable,
        _verify_executable,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )

    coupling = CouplingMap.line(2)
    basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    compiler = _prepare_upstream_compiler(
        _snapshot(width=2, native_gates=basis),
        coupling,
        evaluated_at=_NOW,
    )
    program = CircuitIR(
        2,
        (Instruction("rx", (0,), {"theta": 0.5}),),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1)),),
    )
    compiled = compiler.compile_samples(program)
    receipt_identity = "a" * 64
    executable = _executable(compiled, receipt_identity, coupling, "codec-proof")
    _verify_executable(executable, compiled, receipt_identity, coupling, "codec-proof")
    alternate = replace(
        executable,
        result_schema={
            **executable.to_dict()["result_schema"],
            "logical_wires": [0.0, 1.0],
        },
        artifact_identity="",
    )
    assert alternate.artifact_identity != executable.artifact_identity
    with pytest.raises(ArtifactCompilationError, match="artifact differs"):
        _verify_executable(
            alternate, compiled, receipt_identity, coupling, "codec-proof"
        )


@pytest.mark.parametrize("qiskit_first", [False, True])
def test_upstream_compiler_coexists_with_qiskit(qiskit_first: bool) -> None:
    if (
        find_spec("flagquantum.compiler._native_compiler") is None
        or find_spec("qiskit") is None
    ):
        pytest.skip("requires the upstream compiler extension and optional Qiskit")
    script = """
import json
import sys

sys.path[:] = json.loads(sys.argv[1])
if sys.argv[2] == "True":
    import qiskit
    from flagquantum.compiler import _native_compiler
else:
    from flagquantum.compiler import _native_compiler
    import qiskit
from qiskit.transpiler import CouplingMap, generate_preset_pass_manager

edges = [(0, 1), (1, 0), (1, 2), (2, 1)]
basis = ["rx", "rz", "cz"]
native = _native_compiler.PreparedTarget(3, edges, basis)
preset = generate_preset_pass_manager(
    2, basis_gates=basis, coupling_map=CouplingMap(edges), seed_transpiler=19,
)
for _ in range(4):
    circuit = qiskit.QuantumCircuit(3)
    circuit.u(0.25, 0.2, 0.3, 0)
    circuit.cx(0, 2)
    gates, *_ = native.compile([("u3", [0], [0.25, 0.2, 0.3]), ("cx", [0, 2], [])], 19)
    assert any(gate[0] == "cz" for gate in gates)
    assert preset.run(circuit).count_ops()["cz"] == 1
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "faulthandler",
            "-c",
            script,
            json.dumps(sys.path),
            str(qiskit_first),
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("opcode", ["ccx", "cswap"])
def test_upstream_feedback_unrolls_conditional_three_qubit_gate(opcode: str) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_feedback_compilation import (
        _compile_upstream_feedback,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic

    coupling = CouplingMap.line(4)
    basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    compiler = _prepare_upstream_compiler(
        _snapshot(width=4, native_gates=basis),
        coupling,
        evaluated_at=_NOW,
        feedback=True,
    )
    source = DynamicCircuit(4, dtype=torch.complex128)
    source.x(0)
    source.x(1)
    source.x(3)
    source.measure(0, classical_bit=0)
    source.conditional(opcode, (3, 1, 2), classical_bit=0)
    source.measure(2, classical_bit=1)
    result = _compile_upstream_feedback(source.to_ir(), compiler)
    actual = run_dynamic(DynamicCircuit.from_ir(result.program), shots=4, seed=19)
    expected = run_dynamic(source, shots=4, seed=19)
    assert torch.equal(actual.classical_bits, expected.classical_bits)
    assert torch.equal(actual.samples[:, result.final_layout], expected.samples)


def test_upstream_fixed_layout_rejects_invalid_physical_assignments() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )

    basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    compiler = _prepare_upstream_compiler(
        _snapshot(width=4, native_gates=basis),
        CouplingMap(4, ((0, 1), (2, 3))),
        evaluated_at=_NOW,
    )
    source = CircuitIR(
        2,
        (Instruction("cx", (0, 1)),),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1)),),
    )
    with pytest.raises(ArtifactCompilationError, match="distinct physical"):
        compiler.compile_samples(source, initial_layout=(0, 0))
    with pytest.raises(ArtifactCompilationError, match="distinct physical"):
        compiler.compile_samples(source, initial_layout=(0, 4))
    with pytest.raises(ArtifactCompilationError, match="disconnected"):
        compiler.compile_samples(source, initial_layout=(0, 2))
    result = compiler.compile_samples(source, initial_layout=(2, 3))
    assert result.initial_layout == result.final_layout == (2, 3)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("physical_width", [5, 7])
def test_native_pipeline_feedback_preserves_measurements_and_samples(
    directed: bool,
    physical_width: int,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_feedback_compilation import (
        _compile_upstream_feedback,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic
    from flagquantum.runtime.dynamic.dialects.openqasm3 import export_dynamic_qasm3

    if directed:
        edges = tuple(
            (q + 1, q) if q % 2 == 0 else (q, q + 1) for q in range(physical_width - 1)
        )
        coupling = DirectedCouplingMap(physical_width, edges)
        basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    else:
        coupling = CouplingMap.line(physical_width)
        basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    source = DynamicCircuit(5, dtype=torch.complex128)
    source.x(4)
    source.h(2)
    source.measure(2, classical_bit=3)
    source.conditional("cx", (4, 0), classical_bit=3)
    source.conditional("cx", (0, 1), classical_bit=3)
    source.conditional("x", 3, classical_bit=3, equals=0)
    source.reset(2)
    source.measure(0, classical_bit=0)
    compiler = _prepare_upstream_compiler(
        _snapshot(width=physical_width, native_gates=basis),
        coupling,
        evaluated_at=_NOW,
        feedback=True,
    )
    compiled = _compile_upstream_feedback(source.to_ir(), compiler)
    routed = DynamicCircuit.from_ir(compiled.program)
    operations = compiled.program.instructions
    assert all(len(op.wires) == 1 or coupling.has_edge(*op.wires) for op in operations)
    expected = run_dynamic(source, shots=64, seed=19)
    actual = run_dynamic(routed, shots=64, seed=19)
    assert set(int(bit) for bit in actual.classical_bits[:, 3]) == {0, 1}
    assert torch.equal(actual.classical_bits, expected.classical_bits)
    assert torch.equal(actual.samples[:, compiled.final_layout], expected.samples)
    qasm = export_dynamic_qasm3(routed)
    assert "bit[4] c;" in qasm
    assert "c[3] = measure " in qasm
    assert "if (c[3] == true) {" in qasm
    assert "if (c[3] == false) {" in qasm
    assert f"qubit[{physical_width}] q;" in qasm


@pytest.mark.parametrize("values", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_upstream_feedback_multiple_bits_and_measurement_overwrite(
    values: tuple[int, int],
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_feedback_compilation import (
        _compile_upstream_feedback,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic
    from flagquantum.runtime.dynamic.dialects.openqasm3 import export_dynamic_qasm3

    source = DynamicCircuit(5, dtype=torch.complex128)
    source.x(4)
    for qubit, value in enumerate(values, start=1):
        if value:
            source.x(qubit)
    source.measure(1, classical_bit=5)
    source.measure(2, classical_bit=7)
    source.conditional("x", 0, any_of=({5: 1}, {7: 1}))
    source.conditional("cx", (4, 3), conditions={5: 1, 7: 0})
    source.measure(0, classical_bit=0)
    source.measure(3, classical_bit=1)
    source.conditional("x", 3, any_of=({5: 1, 7: 1}, {5: 0, 7: 0}))
    source.measure(3, classical_bit=4)
    source.reset(1)
    source.measure(1, classical_bit=5)
    source.conditional("x", 2, any_of=({5: 1}, {7: 1}))
    source.measure(2, classical_bit=2)
    coupling = DirectedCouplingMap(7, ((1, 0), (1, 2), (3, 2), (3, 4), (5, 4), (5, 6)))
    basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    compiler = _prepare_upstream_compiler(
        _snapshot(width=7, native_gates=basis),
        coupling,
        evaluated_at=_NOW,
        feedback=True,
    )
    compiled = _compile_upstream_feedback(source.to_ir(), compiler)
    device = DynamicCircuit.from_ir(compiled.program)
    expected = run_dynamic(source, shots=8, seed=19)
    actual = run_dynamic(device, shots=8, seed=19)
    left, right = values
    assert actual.classical_bits[0].tolist() == [
        left | right,
        left & (1 - right),
        0,
        -1,
        left | (1 - right),
        0,
        -1,
        right,
    ]
    assert torch.equal(actual.classical_bits, expected.classical_bits)
    assert torch.equal(actual.samples[:, compiled.final_layout], expected.samples)
    qasm = export_dynamic_qasm3(device)
    assert "(c[5] == true) || (c[7] == true)" in qasm
    assert "c[5] == true && c[7] == false" in qasm
    assert "(c[5] == false && c[7] == false) || (c[5] == true && c[7] == true)" in qasm
    assert qasm.count("c[5] = measure") == 2


@pytest.mark.parametrize("values", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_upstream_feedback_classical_assignments_use_old_values(
    values: tuple[int, int],
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_feedback_compilation import (
        _compile_upstream_feedback,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.core.classical.dataflow import ClassicalXor
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic
    from flagquantum.runtime.dynamic.dialects.openqasm3 import export_dynamic_qasm3

    def guard(assignment: ClassicalXor, bit: int) -> Instruction:
        instruction = assignment.instruction()
        return replace(
            instruction, metadata=instruction.metadata | {"conditions": ((bit, 1),)}
        )

    left, right = values
    initial_gates = tuple(
        Instruction("x", (wire,))
        for wire, value in ((1, left), (2, right), (4, 1))
        if value
    )
    source = CircuitIR(
        5,
        initial_gates
        + (
            measurement_instruction(1, classical_bit=1),
            measurement_instruction(2, classical_bit=4),
            ClassicalXor((), 2, True).instruction(),
            ClassicalXor((1, 4), 1).instruction(),
            guard(ClassicalXor((1,), 1, True), 1),
            conditional_instruction("x", 0, classical_bit=1),
            guard(ClassicalXor((2, 4), 2), 4),
            conditional_instruction("cx", (4, 0), classical_bit=2),
            measurement_instruction(0, classical_bit=0),
        ),
        dtype="complex128",
    )
    coupling = DirectedCouplingMap(7, ((1, 0), (1, 2), (3, 2), (3, 4), (5, 4), (5, 6)))
    basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    compiler = _prepare_upstream_compiler(
        _snapshot(width=7, native_gates=basis),
        coupling,
        evaluated_at=_NOW,
        feedback=True,
    )
    compiled = _compile_upstream_feedback(source, compiler)
    device = DynamicCircuit.from_ir(compiled.program)
    expected = run_dynamic(DynamicCircuit.from_ir(source), shots=8, seed=19)
    actual = run_dynamic(device, shots=8, seed=19)
    assert actual.classical_bits[0].tolist() == [1 - right, 0, 1 - right, -1, right]
    assert torch.equal(actual.classical_bits, expected.classical_bits)
    assert torch.equal(actual.samples[:, compiled.final_layout], expected.samples)
    qasm = export_dynamic_qasm3(device)
    assert "c[1] = c[1] ^ c[4];" in qasm
    assert "if (c[1] == true) { c[1] = c[1] ^ true; }" in qasm
    assert "if (c[4] == true) { c[2] = c[2] ^ c[4]; }" in qasm


def test_upstream_feedback_drops_idle_quantum_operands_after_cancellation() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_feedback_compilation import (
        _compile_upstream_feedback,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )

    coupling = DirectedCouplingMap(5, ((1, 0), (1, 2), (3, 2), (3, 4)))
    basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    compiler = _prepare_upstream_compiler(
        _snapshot(width=5, native_gates=basis),
        coupling,
        evaluated_at=_NOW,
        feedback=True,
    )
    before = (Instruction("h", (0,)), measurement_instruction(0, classical_bit=3))
    branch = (
        conditional_instruction("cx", (2, 3), classical_bit=3),
        conditional_instruction("rz", 3, classical_bit=3, params={"theta": 0.25}),
    )
    after = (Instruction("h", (1,)), measurement_instruction(1, classical_bit=1))
    source = CircuitIR(
        5,
        before
        + (conditional_instruction("x", 1, classical_bit=3),) * 2
        + branch
        + after,
        dtype="complex128",
    )
    reduced = replace(source, instructions=before + branch + after)
    assert _compile_upstream_feedback(source, compiler) == _compile_upstream_feedback(
        reduced,
        compiler,
    )


def test_upstream_feedback_preserves_branch_operand_order_for_directed_synthesis() -> (
    None
):
    native = pytest.importorskip("flagquantum.compiler._native_compiler")
    compiler = native.PreparedTarget(2, [(0, 1)], ("rz", "sx", "x", "cx"), True)
    condition = [[(0, True)]]
    word = [
        (None, [(("h", [0], []), None), (("measure", [0], []), 0)]),
        (
            condition,
            [
                (("cx", [1, 0], []), None),
                (("rz", [0], [0.19]), None),
                (("cx", [1, 0], []), None),
            ],
        ),
    ]

    compiled, initial_layout, final_layout, _ = compiler.compile_feedback(
        word, 2, 1, 19
    )

    assert initial_layout == final_layout == [1, 0]
    [(guard, branch)] = [
        (predicate, ops) for predicate, ops in compiled if predicate is not None
    ]
    assert guard == condition
    assert branch == [
        (("cx", [0, 1], []), None),
        (("rz", [1], [pytest.approx(0.19)]), None),
        (("cx", [0, 1], []), None),
    ]


def test_upstream_feedback_keeps_algorithmic_swaps_inside_routed_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts import upstream_feedback_artifact as device
    from flagquantum.compiler.artifacts.upstream_feedback_compilation import (
        _compile_upstream_feedback,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic

    coupling = CouplingMap.line(5)
    basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    snapshot = _snapshot(width=5, native_gates=basis)
    compiler = _prepare_upstream_compiler(
        snapshot,
        coupling,
        evaluated_at=_NOW,
        feedback=True,
    )
    source = DynamicCircuit(5, dtype=torch.complex128)
    source.x(4)
    source.measure(4, classical_bit=0)
    source.conditional("swap", (4, 0), classical_bit=0)
    source.conditional("cx", (0, 2), classical_bit=0)
    source.conditional("cx", (2, 4), classical_bit=0)
    source.measure(0, classical_bit=1)
    source.measure(2, classical_bit=2)
    source.measure(4, classical_bit=3)

    result = _compile_upstream_feedback(source.to_ir(), compiler)
    expected = run_dynamic(source, shots=8, seed=19)
    actual = run_dynamic(DynamicCircuit.from_ir(result.program), shots=8, seed=19)
    assert actual.classical_bits[0].tolist() == [1, 1, 1, 1]
    assert torch.equal(expected.classical_bits, actual.classical_bits)
    assert torch.equal(expected.samples, actual.samples[:, result.final_layout])

    artifact = device._seal_upstream_feedback_device(
        source.to_ir(),
        result,
        snapshot,
        coupling,
        seed=19,
        evaluated_at=_NOW,
    )
    replay = device._replay_upstream_feedback_device(
        artifact,
        source.to_ir(),
        snapshot,
        coupling,
        evaluated_at=_NOW,
    )
    assert replay.branch_traces == result.branch_traces
    device._verify_upstream_feedback_recompilation(artifact, source.to_ir(), compiler)
    altered_program = replace(
        result.program,
        instructions=(
            Instruction("rx", (4,), {"theta": 0.125}),
            *result.program.instructions,
        ),
    )
    altered_artifact = device._seal_upstream_feedback_device(
        source.to_ir(),
        replace(result, program=altered_program),
        snapshot,
        coupling,
        seed=19,
        evaluated_at=_NOW,
    )
    assert (
        device._replay_upstream_feedback_device(
            altered_artifact,
            source.to_ir(),
            snapshot,
            coupling,
            evaluated_at=_NOW,
        ).program.instructions[0]
        == altered_program.instructions[0]
    )
    with pytest.raises(
        ArtifactCompilationError, match="does not match native recompilation"
    ):
        device._verify_upstream_feedback_recompilation(
            altered_artifact, source.to_ir(), compiler
        )
    from flagquantum.core.artifacts import _dynamic_openqasm3 as openqasm3

    render = openqasm3._dynamic_qasm3_lines

    def wrong_angle(*args: object, **kwargs: object) -> list[str]:
        lines = render(*args, **kwargs)
        index = next(
            index for index, line in enumerate(lines) if line.startswith("rx(")
        )
        _, suffix = lines[index].split(")", 1)
        lines[index] = "rx(0.125)" + suffix
        return lines

    with monkeypatch.context() as patch:
        patch.setattr(openqasm3, "_dynamic_qasm3_lines", wrong_angle)
        with pytest.raises(
            ArtifactCompilationError, match="changed the compiled instructions"
        ):
            device._seal_upstream_feedback_device(
                source.to_ir(),
                result,
                snapshot,
                coupling,
                seed=19,
                evaluated_at=_NOW,
            )
    fields = json.loads(artifact.receipt)
    assert fields["schema"] == "flagquantum.experimental.upstream_feedback_device.v2"
    branch_index = next(
        index for index, record in enumerate(fields["branch_routing"]) if record[2]
    )
    assert result.branch_traces is not None
    tampered_traces = list(result.branch_traces)
    path, slots, swaps = tampered_traces[branch_index]
    tampered_traces[branch_index] = (path, slots, swaps[:-1])
    with pytest.raises(ArtifactCompilationError, match="restore its caller"):
        device._seal_upstream_feedback_device(
            source.to_ir(),
            replace(result, branch_traces=tuple(tampered_traces)),
            snapshot,
            coupling,
            seed=19,
            evaluated_at=_NOW,
        )
    routed_branch = fields["branch_routing"][branch_index]
    routed_branch[2].pop()
    receipt = json.dumps(fields, allow_nan=False, separators=(",", ":"), sort_keys=True)
    with pytest.raises(ArtifactCompilationError, match="restore its caller"):
        device._replay_upstream_feedback_device(
            replace(
                artifact,
                receipt=receipt,
                identity=hashlib.sha256(receipt.encode()).hexdigest(),
            ),
            source.to_ir(),
            snapshot,
            coupling,
            evaluated_at=_NOW,
        )


def test_feedback_local_gate_reuse_agrees_with_independent_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.artifacts import upstream_feedback_artifact as device

    coupling = CouplingMap.line(2)
    angles = (-0.0, 5e-324, -0.375)
    known = tuple(Instruction("rz", (1,), {"theta": angle}) for angle in angles)
    body = "\n".join(f"rz({angle!r}) q[1];" for angle in angles)
    text = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] out;\n'
        f"{body}\nout[0] = measure q[0];\nout[1] = measure q[1];\n"
    )
    basis = frozenset({"rz"})
    independent = device._parse_device_text(text, coupling, basis, 0, (0, 1))
    assert tuple(op.params["theta"].hex() for op in independent) == tuple(
        angle.hex() for angle in angles
    )

    def unexpected_parse(*args: object, **kwargs: object) -> None:
        pytest.fail("the locally constructed canonical gate was parsed again")

    monkeypatch.setattr(device, "_parse_statement", unexpected_parse)
    assert (
        device._parse_device_text(text, coupling, basis, 0, (0, 1), expected=known)
        == independent
    )
    with pytest.raises(ValueError, match="outside the target basis"):
        device._parse_device_text(
            text, coupling, frozenset(), 0, (0, 1), expected=known
        )


def test_projected_sampling_local_gate_reuse_checks_output_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.artifacts import target_conformance as device

    gates = (Instruction("cx", (0, 1)), Instruction("rz", (1,), {"theta": -0.375}))
    template = CircuitIR(2, gates, measurements=(MeasurementNode("samples", (1, 0)),))
    text = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\n'
        "cx q[0], q[1];\nrz(-0.375) q[1];\n"
        "c[0] = measure q[1];\nc[1] = measure q[0];\n"
    )
    independent = device._parse_openqasm(
        text,
        profile="openqasm-3.0",
        template=template,
        result_wires=(1, 0),
    )

    def unexpected_parse(*args: object, **kwargs: object) -> None:
        pytest.fail("the locally constructed canonical word was parsed again")

    monkeypatch.setattr(device, "_parse_qasm_instruction", unexpected_parse)
    assert (
        device._parse_openqasm(
            text,
            profile="openqasm-3.0",
            template=template,
            result_wires=(1, 0),
            expected_native=gates,
        )
        == independent
    )
    with pytest.raises(device.TargetConformanceError, match="terminal measurement"):
        device._parse_openqasm(
            text.replace("c[0] = measure q[1];", "c[0] = measure q[0];"),
            profile="openqasm-3.0",
            template=template,
            result_wires=(1, 0),
            expected_native=gates,
        )


def test_upstream_feedback_device_replays_layout_and_classical_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts import upstream_feedback_artifact as device
    from flagquantum.compiler.artifacts.upstream_feedback_compilation import (
        _compile_upstream_feedback,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.core.classical.dataflow import ClassicalXor
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic

    coupling = DirectedCouplingMap(7, ((1, 0), (1, 2), (3, 2), (3, 4), (5, 4), (5, 6)))
    basis = (("rz", ("theta",)), ("sx", ()), ("x", ()), ("cx", ()))
    snapshot = _snapshot(width=7, native_gates=basis)
    compiler = _prepare_upstream_compiler(
        snapshot, coupling, evaluated_at=_NOW, feedback=True
    )
    source = CircuitIR(
        5,
        (
            Instruction("x", (4,)),
            measurement_instruction(4, classical_bit=4),
            measurement_instruction(1, classical_bit=1),
            ClassicalXor((1, 4), 2).instruction(),
            conditional_instruction("cx", (4, 0), any_of=({2: 1}, {4: 0})),
            conditional_instruction(
                "rz", 0, any_of=({2: 1}, {4: 0}), params={"theta": 0.25}
            ),
            replace(
                ClassicalXor((2,), 2, True).instruction(),
                metadata={
                    "is_dynamic": True,
                    "classical_bit": 2,
                    "conditions": ((2, 1),),
                },
            ),
            measurement_instruction(0, classical_bit=0),
        ),
        dtype="complex128",
    )
    compiled = _compile_upstream_feedback(source, compiler)
    artifact = device._compile_upstream_feedback_device(source, compiler)
    assert "bit[5] c;\nbit[5] out;" in artifact.openqasm
    assert json.loads(artifact.receipt)["classical_written_slots"] == [0, 1, 2, 4]
    assert "if (c[2] == true) { c[2] = c[2] ^ true; }" in artifact.openqasm

    def unexpected_compile(*args: object, **kwargs: object) -> None:
        pytest.fail("device sealing or replay invoked the compiler")

    monkeypatch.setattr(device, "_compile_upstream_feedback", unexpected_compile)
    assert (
        device._seal_upstream_feedback_device(
            source,
            compiled,
            snapshot,
            coupling,
            seed=19,
            evaluated_at=_NOW,
        )
        == artifact
    )
    replay = device._replay_upstream_feedback_device(
        artifact,
        source,
        snapshot,
        coupling,
        evaluated_at=_NOW,
    )
    assert replay.program.n_wires == 7
    assert replay.final_layout != tuple(range(5))
    assert artifact.openqasm.splitlines()[-5:] == [
        f"out[{index}] = measure q[{wire}];"
        for index, wire in enumerate(replay.final_layout)
    ]
    expected = run_dynamic(DynamicCircuit.from_ir(source), shots=8, seed=19)
    actual = run_dynamic(DynamicCircuit.from_ir(replay.program), shots=8, seed=19)
    assert actual.classical_bits[0].tolist() == [1, 0, 0, -1, 1]
    assert torch.equal(actual.classical_bits, expected.classical_bits)
    assert torch.equal(actual.samples[:, replay.final_layout], expected.samples)

    different_source = replace(source, instructions=source.instructions[1:])
    with pytest.raises(ArtifactCompilationError, match="binding mismatch"):
        device._replay_upstream_feedback_device(
            artifact,
            different_source,
            snapshot,
            coupling,
            evaluated_at=_NOW,
        )
    wrong_wire = replace(
        artifact,
        openqasm=artifact.openqasm.replace("out[0]", "out[1]"),
    )
    with pytest.raises(ArtifactCompilationError, match="binding mismatch"):
        device._replay_upstream_feedback_device(
            wrong_wire,
            source,
            snapshot,
            coupling,
            evaluated_at=_NOW,
        )
    fields = json.loads(artifact.receipt)
    fields["openqasm_sha256"] = hashlib.sha256(wrong_wire.openqasm.encode()).hexdigest()
    receipt = json.dumps(fields, allow_nan=False, separators=(",", ":"), sort_keys=True)
    with pytest.raises(ArtifactCompilationError, match="terminal measurements"):
        device._replay_upstream_feedback_device(
            replace(
                wrong_wire,
                receipt=receipt,
                identity=hashlib.sha256(receipt.encode()).hexdigest(),
            ),
            source,
            snapshot,
            coupling,
            evaluated_at=_NOW,
        )


def test_feedback_artifact_round_trip_to_dynamic_deployment() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.projected_feedback_handoff import (
        FeedbackCompilationArtifact,
    )
    from flagquantum.compiler.artifacts.projected_handoff import PROJECTED_TOPOLOGY
    from flagquantum.compute.remote.package import CloudBackendProfile
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic
    from flagquantum.runtime.dynamic.conformance import DynamicFeatureSet
    from flagquantum.runtime.dynamic.deployment import deploy_dynamic_circuit
    from flagquantum.runtime.dynamic.projected_deployment import _ProjectedDynamicTarget
    from flagquantum.runtime.dynamic.projected_execution import (
        _bind_qualified_projected_target,
    )
    from flagquantum.runtime.dynamic.remote_capabilities import dynamic_remote_snapshot

    coupling = CouplingMap.line(3)
    profile = CloudBackendProfile(
        "fixture-provider",
        "feedback-device",
        3,
        coupling_map=coupling,
        basis_gates=("rz", "rx", "cz", "x"),
        supports_dynamic_circuits=True,
        max_classical_bits=8,
    )
    remote = dynamic_remote_snapshot(
        profile,
        features=DynamicFeatureSet(
            "feedback-artifact", supported_conditional_gates=("rz", "rx", "cz", "x")
        ),
        captured_at=_NOW,
        ttl=timedelta(hours=1),
        provider_version="1",
        target_revision="1",
        environment_id="fixture",
        evidence_id="fixture-evidence",
        evidence_sha256="a" * 64,
    )
    native = next(
        fact
        for fact in _snapshot(
            native_gates=(
                ("rz", ("theta",)),
                ("rx", ("theta",)),
                ("cz", ()),
                ("x", ()),
            )
        ).facts
        if fact.name == "gates.native"
    )
    snapshot = replace(
        remote,
        snapshot_id="",
        facts=(*remote.facts, replace(native, source=remote.facts[0].source)),
        extensions={
            **remote.extensions,
            PROJECTED_TOPOLOGY: coupling.topology_identity,
        },
    )
    circuit = DynamicCircuit(2, dtype=torch.complex128)
    circuit.x(1).measure(1, classical_bit=2)
    circuit.conditional("x", 0, classical_bit=2)
    circuit.reset(1)
    source = ProgramArtifactV2.from_circuit_ir(
        circuit.to_ir(), producer="feedback-test"
    )
    artifact = compile_circuit_artifact_for_target(
        source,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=snapshot,
        producer="flagquantum.compiler",
        evaluated_at=_NOW,
        coupling_map=coupling,
        initial_layout=(2, 0),
        evidence_version="feedback-1.0",
    )
    portable = FeedbackCompilationArtifact.from_json(artifact.to_json())

    class OfflineAdapter:
        preview_calls = 0

        def preview(
            self, program, *, profile, snapshot, receipt_identity, logical_width, shots
        ):
            self.preview_calls += 1
            return {
                "target": snapshot.target_identity.target_id,
                "snapshot_id": snapshot.snapshot_id,
                "receipt_identity": receipt_identity,
                "provider_legality": "accepted",
                "blockers": [],
                "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
                "shots": shots,
                "physical_mapping_binding": "provider_precompiled_program",
                "result_layout": {
                    "bit_order": "ascending_register_index",
                    "out_width": logical_width,
                    "c_width": 3,
                },
            }

        def run_attested(self, package, *, expected_producer_identity):
            ready = package._read_for_adapter(
                self, expected_producer_identity=expected_producer_identity
            )
            receipt = json.loads(ready.artifact.receipt)
            assert receipt["initial_layout"] == [2, 0]
            simulation = run_dynamic(
                DynamicCircuit.from_ir(ready.admission.program),
                shots=8,
                seed=19,
            )
            rows = [
                {
                    "out": "".join(map(str, out)),
                    "c": "".join(str(max(0, bit)) for bit in c),
                }
                for out, c in zip(
                    simulation.samples[:, receipt["final_layout"]].tolist(),
                    simulation.classical_bits.tolist(),
                    strict=True,
                )
            ]
            return ready.decode_result(
                {"job_id": "offline", "package_identity": ready.identity, "rows": rows},
                expected_job_id="offline",
            )

    adapter = OfflineAdapter()
    target = _ProjectedDynamicTarget(profile, snapshot, adapter, _NOW)
    forged = replace(
        portable,
        device=replace(portable.device, openqasm=portable.device.openqasm + "\n"),
        artifact_identity="",
    )
    with pytest.raises(ArtifactCompilationError, match="failed native replay"):
        deploy_dynamic_circuit(
            source, adapter, backend=target, shots=8, compiled_artifact=forged
        )
    assert adapter.preview_calls == 0
    with _bind_qualified_projected_target(target):
        result = deploy_dynamic_circuit(
            source,
            None,
            backend=snapshot.target_identity.target_id,
            shots=8,
            compiled_artifact=portable,
        )
    assert adapter.preview_calls == 1
    assert result.samples.tolist() == [[1, 0]] * 8
    assert result.measurements[1].value.tolist() == [[-1, -1, 1]] * 8


def test_projected_dynamic_admission_rematches_compiled_branch_and_readout(
    tmp_path: Path,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.upstream_feedback_artifact import (
        _compile_upstream_feedback_device,
        _replay_upstream_feedback_device,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_upstream_compiler,
    )
    from flagquantum.compute.remote.package import CloudBackendProfile
    from flagquantum.core.classical.dataflow import ClassicalXor
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.errors import CapabilityError
    from flagquantum.experimental.dynamic import run_dynamic
    from flagquantum.runtime.dynamic.conformance import DynamicFeatureSet
    from flagquantum.runtime.dynamic.projected_remote import (
        _admit_projected_dynamic_device,
        _read_projected_dynamic_package,
        _seal_projected_dynamic_package,
    )
    from flagquantum.runtime.dynamic.remote_capabilities import dynamic_remote_snapshot

    coupling = CouplingMap.line(7)
    basis = (("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    backend = CloudBackendProfile(
        "test-provider",
        "wide-device",
        7,
        coupling_map=coupling,
        basis_gates=("rx", "rz", "cz"),
        supports_dynamic_circuits=True,
        max_classical_bits=8,
    )
    source = DynamicCircuit(5, dtype=torch.complex128)
    source.h(4)
    source.measure(4, classical_bit=2)
    source.conditional("cx", (4, 0), classical_bit=2)
    source.reset(4)
    program = source.to_ir()

    def prepare(supported: tuple[str, ...]):
        remote = dynamic_remote_snapshot(
            backend,
            features=DynamicFeatureSet(
                "test-dynamic", supported_conditional_gates=supported
            ),
            captured_at=_NOW,
            ttl=timedelta(hours=1),
            provider_version="test",
            target_revision="1",
            environment_id="test",
            evidence_id="test-evidence",
            evidence_sha256="a" * 64,
        )
        native = next(
            fact
            for fact in _snapshot(native_gates=basis).facts
            if fact.name == "gates.native"
        )
        snapshot = replace(
            remote,
            facts=(*remote.facts, replace(native, source=remote.facts[0].source)),
            snapshot_id="",
        )
        compiler = _prepare_upstream_compiler(
            snapshot, coupling, evaluated_at=_NOW, feedback=True
        )
        artifact = _compile_upstream_feedback_device(program, compiler)
        legality = {
            "target": snapshot.target_identity.target_id,
            "snapshot_id": snapshot.snapshot_id,
            "receipt_identity": artifact.identity,
            "provider_legality": "accepted",
            "blockers": (),
            "program_sha256": hashlib.sha256(artifact.openqasm.encode()).hexdigest(),
            "shots": 8,
            "physical_mapping_binding": "provider_precompiled_program",
            "result_layout": {
                "bit_order": "ascending_register_index",
                "out_width": 5,
                "c_width": 3,
            },
        }
        return snapshot, artifact, legality

    snapshot, artifact, legality = prepare(("cx", "cz", "rx", "rz"))
    admission = _admit_projected_dynamic_device(
        artifact,
        program,
        backend,
        snapshot,
        provider_legality=legality,
        shots=8,
        evaluated_at=_NOW,
    )
    assert admission.program.n_wires == 7
    assert admission.decode_row("10000", "011") == ((1, 0, 0, 0, 0), (-1, -1, 1))
    replay = _replay_upstream_feedback_device(
        artifact,
        program,
        snapshot,
        coupling,
        evaluated_at=_NOW,
    )
    actual = run_dynamic(DynamicCircuit.from_ir(admission.program), shots=1, seed=19)
    provider_out = "".join(
        str(bit) for bit in actual.samples[0, replay.final_layout].tolist()
    )
    provider_c = "".join(str(max(0, bit)) for bit in actual.classical_bits[0].tolist())
    expected_row = (
        tuple(actual.samples[0, replay.final_layout].tolist()),
        tuple(actual.classical_bits[0].tolist()),
    )
    assert admission.decode_row(provider_out, provider_c) == expected_row
    package = _seal_projected_dynamic_package(
        artifact,
        program,
        backend,
        snapshot,
        name="wide-feedback",
        provider_legality=legality,
        shots=8,
        evaluated_at=_NOW,
    )
    packaged = tmp_path / "feedback-package.json"
    packaged.write_text(package.to_json(), encoding="utf-8")
    loaded = _read_projected_dynamic_package(
        packaged.read_text(encoding="utf-8"),
        package.identity,
        program,
        backend,
        snapshot,
        provider_legality=legality,
        evaluated_at=_NOW,
    )
    assert loaded == package
    assert loaded.decode_row(package.identity, provider_out, provider_c) == expected_row
    with pytest.raises(ValueError, match="different package"):
        loaded.decode_row("other-job", provider_out, "001")
    physical = run_dynamic(
        DynamicCircuit.from_ir(loaded.admission.program), shots=8, seed=19
    )
    projected = physical.samples[:, replay.final_layout]
    rows = [
        {
            "out": "".join(map(str, sample)),
            "c": "".join(str(max(0, bit)) for bit in classical),
        }
        for sample, classical in zip(
            physical.samples[:, replay.final_layout].tolist(),
            physical.classical_bits.tolist(),
            strict=True,
        )
    ]
    assert len({row["out"] for row in rows}) == 2
    batch = {
        "package_identity": package.identity,
        "job_id": "fixture-job",
        "rows": rows,
    }
    decoded = loaded.decode_result(batch, expected_job_id="fixture-job")
    assert torch.equal(decoded.samples, projected)
    assert torch.equal(decoded.measurements[1].value, physical.classical_bits)
    assert torch.equal(decoded.samples[:, 0], decoded.measurements[1].value[:, 2])
    assert decoded.samples[:, 1:].count_nonzero() == 0
    assert decoded.state is None
    with pytest.raises(ValueError, match="different submission"):
        loaded.decode_result(batch, expected_job_id="other-job")
    with pytest.raises(ValueError, match="different submission"):
        loaded.decode_result(
            {**batch, "package_identity": "wrong"}, expected_job_id="fixture-job"
        )
    with pytest.raises(ValueError, match="shot count"):
        loaded.decode_result(
            {**batch, "rows": rows[:-1]}, expected_job_id="fixture-job"
        )
    with pytest.raises(ValueError, match="paired shot rows"):
        loaded.decode_result(
            {**batch, "rows": {"10000": 8}}, expected_job_id="fixture-job"
        )
    altered = loaded.to_json().replace(loaded.admission.identity, "0" * 64)
    with pytest.raises(ValueError, match="package identity mismatch"):
        _read_projected_dynamic_package(
            altered,
            package.identity,
            program,
            backend,
            snapshot,
            provider_legality=legality,
            evaluated_at=_NOW,
        )
    with pytest.raises(ValueError, match="package admission mismatch"):
        _read_projected_dynamic_package(
            altered,
            hashlib.sha256(altered.encode()).hexdigest(),
            program,
            backend,
            snapshot,
            provider_legality=legality,
            evaluated_at=_NOW,
        )
    with pytest.raises(ValueError, match="invalid projected dynamic result"):
        admission.decode_row("100010", "101")

    with pytest.raises(CapabilityError, match="result_layout_unqualified"):
        _admit_projected_dynamic_device(
            artifact,
            program,
            backend,
            snapshot,
            provider_legality={**legality, "result_layout": None},
            shots=8,
            evaluated_at=_NOW,
        )
    with pytest.raises(CapabilityError, match="classical_capacity_exceeded"):
        _admit_projected_dynamic_device(
            artifact,
            program,
            replace(backend, max_classical_bits=7),
            snapshot,
            provider_legality=legality,
            shots=8,
            evaluated_at=_NOW,
        )
    with pytest.raises(CapabilityError, match="backend_basis_mismatch"):
        _admit_projected_dynamic_device(
            artifact,
            program,
            replace(backend, basis_gates=("rx", "rz")),
            snapshot,
            provider_legality=legality,
            shots=8,
            evaluated_at=_NOW,
        )
    with_assignment = replace(
        program,
        instructions=(*program.instructions, ClassicalXor((2,), 2, True).instruction()),
    )
    compiler = _prepare_upstream_compiler(
        snapshot, coupling, evaluated_at=_NOW, feedback=True
    )
    assignment_artifact = _compile_upstream_feedback_device(with_assignment, compiler)
    with pytest.raises(CapabilityError, match="classical_assignments_unqualified"):
        _admit_projected_dynamic_device(
            assignment_artifact,
            with_assignment,
            backend,
            snapshot,
            provider_legality={
                **legality,
                "receipt_identity": assignment_artifact.identity,
                "program_sha256": hashlib.sha256(
                    assignment_artifact.openqasm.encode()
                ).hexdigest(),
            },
            shots=8,
            evaluated_at=_NOW,
        )
    fields = json.loads(artifact.receipt)
    fields["schema"] = "flagquantum.experimental.upstream_feedback_device.v1"
    del fields["branch_routing"]
    receipt = json.dumps(fields, allow_nan=False, separators=(",", ":"), sort_keys=True)
    legacy = replace(
        artifact, receipt=receipt, identity=hashlib.sha256(receipt.encode()).hexdigest()
    )
    with pytest.raises(CapabilityError, match="branch_evidence_required"):
        _admit_projected_dynamic_device(
            legacy,
            program,
            backend,
            snapshot,
            provider_legality={**legality, "receipt_identity": legacy.identity},
            shots=8,
            evaluated_at=_NOW,
        )
    restricted, artifact, legality = prepare(("cx",))
    with pytest.raises(CapabilityError, match="supported_conditional_gates"):
        _admit_projected_dynamic_device(
            artifact,
            program,
            backend,
            restricted,
            provider_legality=legality,
            shots=8,
            evaluated_at=_NOW,
        )


def test_serialized_static_route_replays_without_searching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    from flagquantum.compiler.artifacts.static_block_compilation import (
        _compile_static_block_artifact,
    )
    from flagquantum.compiler.artifacts.static_route_receipt import (
        _serialize_static_route_receipt,
        _verify_serialized_static_route,
    )

    circuit = CircuitIR(
        3,
        (
            Instruction("cx", (2, 0)),
            Instruction("rz", (2,), {"theta": -0.4}),
            Instruction("cx", (2, 0)),
        ),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (0, 1, 2)),),
    )
    source = ProgramArtifactV2.from_circuit_ir(circuit, producer="block-source")
    coupling = CouplingMap.line(3)
    snapshot = _snapshot(
        native_gates=(("rx", ("theta",)), ("rz", ("theta",)), ("cz", ()))
    )
    compiled = _compile_static_block_artifact(
        source,
        snapshot=snapshot,
        coupling_map=coupling,
        evaluated_at=_NOW,
        producer="target",
        compact_physical=True,
    )
    encoded = _serialize_static_route_receipt(compiled)
    received = {
        "source_artifact": read_program_artifact_json(source.to_json()),
        "executable_artifact": read_program_artifact_json(
            compiled.executable_artifact.to_json()
        ),
        "snapshot": snapshot,
        "coupling_map": coupling,
        "evaluated_at": _NOW,
    }

    def reject_search(*args, **kwargs):
        pytest.fail("serialized route replay must not search")

    monkeypatch.setattr(rust, "compile_static_candidates", reject_search)
    replayed = _verify_serialized_static_route(encoded, **received)
    assert replayed.program.content_hash == compiled.program.content_hash
    assert (
        replayed.schedule.schedule_identity
        == compiled.output_legalization.schedule.schedule_identity
    )

    wrong_members = json.loads(encoded)
    wrong_members["members"][0] = [1, 0, 2]
    with pytest.raises(
        ArtifactCompilationError, match="source evidence does not replay"
    ):
        _verify_serialized_static_route(json.dumps(wrong_members), **received)
    wrong_target = json.loads(encoded)
    wrong_target["topology"] = "0" * 64
    with pytest.raises(ArtifactCompilationError, match="artifact or target binding"):
        _verify_serialized_static_route(json.dumps(wrong_target), **received)


@pytest.mark.parametrize("kind", ("sample", "counts", "samples"))
@pytest.mark.parametrize("entangler", ("cz", "cx"))
def test_qualified_static_entry_preserves_terminal_measurement(
    kind: str, entangler: str
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    from flagquantum.compiler.artifacts.projected_handoff import PROJECTED_TOPOLOGY
    from flagquantum.compute.remote.validation import (
        _prepare_attested_projected_deployment,
    )
    from flagquantum.runtime.projected_static_execution import (
        _bind_qualified_projected_static_target,
        _ProjectedStaticTarget,
    )
    from flagquantum.runtime.results import ExecutionResult

    coupling = CouplingMap(3, ((0, 1), (1, 2)))
    base = _snapshot(
        native_gates=(
            ("rx", ("theta",)),
            ("rz", ("theta",)),
            (entangler, ()),
            ("ecr", ()),
        ),
    )
    backend = "flagquantum.test:line"
    snapshot = replace(
        base,
        snapshot_id="",
        target_identity=replace(base.target_identity, target_id=backend),
        extensions={PROJECTED_TOPOLOGY: coupling.topology_identity},
    )
    request_kind = "samples" if kind == "sample" else kind
    request = MeasurementNode(
        kind,
        (2, 0),
        shots=8,
        metadata={
            "name": "readback",
            "fq_output_name": "readback",
            "fq_output_kind": request_kind,
            "fq_output_index": 0,
        },
    )
    if kind == "samples":
        request = MeasurementNode("samples", (0, 1, 2))
    program = CircuitIR(
        3, (Instruction("x", (0,)),), dtype="complex128", measurements=(request,)
    )

    class Adapter:
        sent = 0

        def run_admitted(
            self, deployment, *, source, evidence, name, expected_producer_identity
        ):
            assert source.circuit_content_hash == program.content_hash
            verified, replay = _prepare_attested_projected_deployment(
                deployment.artifact,
                snapshot=snapshot,
                source=source,
                compilation_evidence=evidence,
                provider="flagquantum.test",
                target_id=backend,
                shots=deployment.shots,
                expected_producer_identity=expected_producer_identity,
                evaluated_at=_NOW,
            )
            assert verified.logical_result_width == 3
            assert replay.final_layout == (1, 2, 0)
            assert verified.shots == 8
            self.sent += 1
            circuit = replace(replay.legalization.program, measurements=())
            local = fq.run(
                circuit, outputs=fq.samples(replay.final_layout), shots=verified.shots
            )
            assert local.samples is not None
            return ExecutionResult(samples=local.samples.reshape(verified.shots, 3))

    adapter = Adapter()
    target = _ProjectedStaticTarget(snapshot, coupling, adapter, _NOW)
    with _bind_qualified_projected_static_target(target):
        compiled = fq.compile(program, target=backend, target_qubits=(1, 2, 0))
        portable = CircuitIR.from_json(compiled.to_json())
        if kind == "samples":
            assert compiled.measurements == (replace(request, wires=(1, 2, 0)),)
            result = fq.run(portable, target=backend, shots=8)
            assert result.samples.tolist() == [[1, 0, 0]] * 8
        else:
            assert compiled.measurements == (replace(request, wires=(0, 1)),)
            result = fq.run(portable, target=backend)
            assert result.measurements[0].metadata["name"] == "readback"
            assert result.measurements[0].qubits == (2, 0)
            if kind == "sample":
                assert result.samples.tolist() == [[0, 1]] * 8
            else:
                assert result.counts == [{"01": 8}]
            with pytest.raises(fq.errors.ValidationError, match="shots conflict"):
                fq.run(program, target=backend, shots=32)
            with pytest.raises(fq.errors.ValidationError, match="already contains"):
                fq.run(program, target=backend, outputs=fq.samples())
        wrong_basis = replace(
            program, measurements=(replace(request, kind="sample_ps"),)
        )
        with pytest.raises(ArtifactCompilationError, match="computational-basis"):
            fq.run(wrong_basis, target=backend)
    assert adapter.sent == 1
