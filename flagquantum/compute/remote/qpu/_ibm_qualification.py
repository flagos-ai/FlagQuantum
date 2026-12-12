"""Small physical probes for evaluating an IBM Executor device before qualification."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from typing import Literal

from flagquantum.compiler.artifacts.routing_evidence import stable_payload_sha256
from flagquantum.compiler.artifacts.target_conformance import _parse_openqasm
from flagquantum.compiler.artifacts.upstream_feedback_artifact import (
    _compile_validated_upstream_feedback_device,
)
from flagquantum.compiler.artifacts.upstream_static_compilation import (
    _prepare_upstream_compiler,
    _upstream_sample_program,
)
from flagquantum.compiler.construction.dynamic import (
    conditional_instruction,
    measurement_instruction,
    reset_instruction,
)
from flagquantum.compiler.formats._measurement_readback import _MeasurementReadback
from flagquantum.compiler.formats._provider_qpy import _physical_provider_qpy
from flagquantum.compiler.formats.openqasm import emit_openqasm
from flagquantum.compiler.topology.coupling import CouplingMap
from flagquantum.core.classical.dataflow import ClassicalXor
from flagquantum.core.ir import CircuitIR, Instruction, MeasurementNode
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
from flagquantum.errors import CapabilityError

from ._ibm_executor import (
    _HERON_BASIS,
    _PROVIDER,
    _IbmDeviceBinding,
    _IbmExecutorClient,
    _physical_feedback_request,
)

_SHOTS = 256
_SEED = 19


@dataclass(frozen=True)
class _IbmProbeEvidence:
    mode: Literal["static", "dynamic"]
    device: _IbmDeviceBinding
    job_id: str
    artifact_id: str
    circuit_sha256: str
    initial_layout: tuple[int, ...]
    readout: tuple[int, ...]
    shots: int
    branch_shots: tuple[int, ...]
    matching_shots: tuple[int, ...]
    reset_zero_shots: int | None
    passed: bool


@dataclass(frozen=True)
class _IbmPreparedProbe:
    qpy: bytes
    archive: _MeasurementReadback | None
    widths: dict[str, int]
    artifact_id: str
    initial_layout: tuple[int, ...]
    readout: tuple[int, ...]


def _compilation_snapshot(
    device: _IbmDeviceBinding, captured: datetime, *, calibrated_layout: bool = False
) -> TargetCapabilitySnapshot:
    """Import the declared ISA as compiler evidence. Execution qualification is separate."""
    target = f"{_PROVIDER}:{device.backend}"
    scope = CapabilityScope(device_ids=(target,))
    configuration = device.response_digests[0]
    declared = EvidenceReference(
        "ibm-calibrated-isa", configuration, EvidenceLevel.BASIC, scope
    )
    snapshot = TargetCapabilitySnapshot(
        target_identity=TargetIdentity(
            target,
            "remote_qpu",
            _PROVIDER,
            device.backend_version,
            device.calibration_id,
            "ibm-executor-probe",
        ),
        scope=scope,
        captured_at=captured.isoformat(),
        valid_until=(captured + timedelta(minutes=5)).isoformat(),
        facts=(
            CapabilityFact(
                "gates.native",
                _HERON_BASIS,
                SupportStatus.VERIFIED,
                FactExposure.DECLARED,
                FactSource("provider_configuration", declared.evidence_id),
            ),
        ),
        evidence_refs=(declared,),
    )
    return device.compile_snapshot(snapshot, calibrated_layout=calibrated_layout)


def _ibm_probe_source(mode: Literal["static", "dynamic"]) -> CircuitIR:
    if mode == "static":
        return CircuitIR(
            2,
            (Instruction("x", (0,)), Instruction("cx", (0, 1)), Instruction("x", (0,))),
            measurements=(MeasurementNode("samples", (0, 1)),),
        )
    if mode == "dynamic":
        toggle = ClassicalXor((2,), 2, True).instruction()
        return CircuitIR(
            2,
            (
                Instruction("h", (0,)),
                Instruction("cx", (0, 1)),
                measurement_instruction(0, classical_bit=0),
                reset_instruction(1),
                measurement_instruction(1, classical_bit=1),
                ClassicalXor((1,), 2, False).instruction(),
                replace(toggle, metadata={**toggle.metadata, "conditions": ((0, 0),)}),
                conditional_instruction("x", 1, classical_bit=2),
            ),
        )
    raise ValueError("invalid IBM qualification probe")


def _prepare_ibm_qualification_probe(
    device: _IbmDeviceBinding,
    *,
    mode: Literal["static", "dynamic"],
    captured: datetime | None = None,
    calibrated_layout: bool = False,
) -> _IbmPreparedProbe:
    if mode not in ("static", "dynamic"):
        raise ValueError("invalid IBM qualification probe")
    if device.max_shots < _SHOTS:
        raise CapabilityError(
            "IBM device does not support the qualification shot count"
        )
    if mode == "dynamic" and not {"if_else", "reset"} <= device.instructions:
        raise CapabilityError(
            "IBM device does not advertise the qualification feedback operations"
        )

    now = datetime.now(timezone.utc) if captured is None else captured
    snapshot = _compilation_snapshot(device, now, calibrated_layout=calibrated_layout)
    coupling = CouplingMap(device.qubit_count, sorted(device.cz_edges))
    compiler = _prepare_upstream_compiler(
        snapshot, coupling, evaluated_at=now, feedback=mode == "dynamic"
    )
    source = _ibm_probe_source(mode)
    archive = None
    if mode == "static":
        # Asymmetric result on a reversed physical edge exercises logical bit order.
        if calibrated_layout:
            left, right, _ = min(
                device.cz_link_errors, key=lambda link: (link[2], link[:2])
            )
        else:
            left, right = min(device.cz_edges)
        layout = (right, left)
        word, initial, readout, _ = compiler._compile_word(source, _SEED, layout)
        program = _upstream_sample_program(
            source, device.qubit_count, readout, tuple(word)
        )
        openqasm = emit_openqasm(program, version=3.0, result_qubits=readout)
        replay = _parse_openqasm(
            openqasm,
            profile="openqasm-3.0",
            template=program,
            result_wires=readout,
            expected_native=program.instructions,
        )
        device.check_program(replay, readout=readout, shots=_SHOTS)
        qpy = _physical_provider_qpy(replay, classical_width=0, result_slots=readout)
        artifact_id = stable_payload_sha256(
            {
                "source": source.content_hash,
                "snapshot": snapshot.snapshot_id,
                "topology": coupling.topology_identity,
                "initial_layout": initial,
                "final_layout": readout,
                "openqasm": openqasm,
            }
        )
        widths = {"out": 2}
    else:
        validated = _compile_validated_upstream_feedback_device(
            source, compiler, seed=_SEED
        )
        artifact_id = validated.artifact.identity
        compiled = validated.replay
        initial, readout = compiled.initial_layout, compiled.final_layout
        qpy, archive, widths = _physical_feedback_request(
            compiled.program, readout, device, _SHOTS
        )
    return _IbmPreparedProbe(qpy, archive, widths, artifact_id, initial, readout)


def _assess_ibm_probe_rows(
    archive: _MeasurementReadback | None,
    rows: dict[str, tuple[tuple[int, ...], ...]],
) -> tuple[tuple[int, ...], tuple[int, ...], int | None, bool]:
    totals: tuple[int, ...]
    matches: tuple[int, ...]
    if archive is None:
        totals = (_SHOTS,)
        matches = (sum(bits == (0, 1) for bits in rows["out"]),)
        reset_zeros = None
    else:
        branches = [0, 0]
        good = [0, 0]
        reset_zeros = 0
        for out, raw in zip(rows["out"], rows["c"], strict=True):
            measured, after_reset, assigned = archive.restore(raw)
            branches[measured] += 1
            good[measured] += out == (measured, assigned)
            reset_zeros += after_reset == 0
        totals, matches = tuple(branches), tuple(good)

    # Each exercised branch must account for at least a quarter of the run and
    # agree with its readout in at least 90% of shots. Reset has its own check.
    passed = all(
        total >= _SHOTS // 4 and good * 10 >= total * 9
        for total, good in zip(totals, matches, strict=True)
    )
    passed = passed and (reset_zeros is None or reset_zeros * 10 >= _SHOTS * 9)
    return totals, matches, reset_zeros, passed


def _run_ibm_qualification_probe(
    client: _IbmExecutorClient,
    *,
    backend: str,
    calibration_id: str,
    mode: Literal["static", "dynamic"],
) -> _IbmProbeEvidence:
    """Submit one probe and return measured evidence for independent qualification."""
    device = client.discover(backend=backend, calibration_id=calibration_id)
    prepared = _prepare_ibm_qualification_probe(device, mode=mode)
    client = replace(client, device=device)
    job, rows = client._execute_calibrated(
        prepared.qpy,
        backend=backend,
        calibration=calibration_id,
        shots=_SHOTS,
        handoff_identity=prepared.artifact_id,
        widths=prepared.widths,
    )
    return _IbmProbeEvidence(
        mode,
        device,
        job,
        prepared.artifact_id,
        sha256(prepared.qpy).hexdigest(),
        prepared.initial_layout,
        prepared.readout,
        _SHOTS,
        *_assess_ibm_probe_rows(prepared.archive, rows),
    )
