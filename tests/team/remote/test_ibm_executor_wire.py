"""Check the IBM Executor boundaries without contacting a provider."""

import json
from base64 import b64encode
from dataclasses import replace
from datetime import datetime, timezone
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from zlib import compress

import pytest

from flagquantum.compiler.artifacts.artifact_compilation import ArtifactCompilationError
from flagquantum.compiler.artifacts.upstream_feedback_artifact import (
    _compile_validated_upstream_feedback_device,
)
from flagquantum.compiler.artifacts.upstream_static_compilation import (
    _prepare_upstream_compiler,
    _PreparedUpstreamCompiler,
)
from flagquantum.compiler.construction.dynamic import (
    conditional_instruction,
    measurement_instruction,
)
from flagquantum.compiler.formats._provider_qpy import _physical_provider_qpy
from flagquantum.compiler.topology.coupling import CouplingMap
from flagquantum.compute.remote.qpu._ibm_executor import (
    _TARGET_EXTENSION,
    _classified_rows,
    _IbmExecutorClient,
)
from flagquantum.compute.remote.qpu._ibm_qualification import (
    _compilation_snapshot,
    _run_ibm_qualification_probe,
)
from flagquantum.core.classical.dataflow import ClassicalXor
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.errors import CapabilityError, ExecutionError

pytestmark = pytest.mark.unit

_requires_native_compiler = pytest.mark.skipif(
    find_spec("flagquantum.compiler._upstream_compiler") is None,
    reason="requires the native compiler extension",
)

_requires_native_compiler = pytest.mark.skipif(
    find_spec("flagquantum.compiler._upstream_compiler") is None,
    reason="requires the native compiler extension",
)


class _DeviceMetadata:
    def __init__(self) -> None:
        self.requests = []
        self.configuration = {
            "backend_name": "ibm_fez",
            "backend_version": "1.2.8",
            "simulator": False,
            "n_qubits": 3,
            "max_shots": 100,
            "basis_gates": ["x", "sx", "rz", "cz"],
            "supported_instructions": ["measure", "reset", "if_else"],
            "coupling_map": [[0, 1], [1, 0], [1, 2]],
        }
        self.properties = {
            "backend_version": "1.2.8",
            "last_update_date": "2026-12-08T01:00:00Z",
            "qubits": [[], [], [{"name": "operational", "value": 0}]],
            "gates": [
                {"gate": "cz", "qubits": edge, "parameters": []}
                for edge in [[0, 1], [1, 2]]
            ],
        }
        self.status = {"state": True, "backend_version": "1.2.8"}

    def get_json(self, url, headers, timeout):
        self.requests.append((url, headers, timeout))
        return getattr(self, url.split("/")[-1].partition("?")[0])

    def post_json(self, *args):
        pytest.fail("read-only discovery must not submit an IBM job")


def test_discovery_pins_calibration_and_checks_physical_program() -> None:
    transport = _DeviceMetadata()
    client = _IbmExecutorClient(
        transport, "fixture-token", "fixture-crn", region="eu-de"
    )
    device = client.discover(backend="ibm_fez", calibration_id="cal+ibm")
    base = "https://eu-de.quantum.cloud.ibm.com/api/v1/backends/ibm_fez"
    assert [url for url, _, _ in transport.requests] == [
        f"{base}/configuration?calibration_id=cal%2Bibm",
        f"{base}/properties?calibration_id=cal%2Bibm",
        f"{base}/status",
    ]
    assert all(
        headers["Authorization"] == "Bearer fixture-token"
        and headers["Service-CRN"] == "fixture-crn"
        and timeout == 30
        for _, headers, timeout in transport.requests
    )
    assert device.cz_edges == {(0, 1)}
    assert device.unavailable_qubits == {2}
    assert device.calibrated_at.isoformat() == "2026-12-08T01:00:00+00:00"
    assert len(set(device.response_digests)) == 3
    program = CircuitIR(3, (Instruction("cz", (1, 0)),))
    device.check_program(program, readout=(0, 1), shots=2)
    with pytest.raises(CapabilityError, match="unavailable physical qubit"):
        device.check_program(program, readout=(2,), shots=2)
    with pytest.raises(CapabilityError, match="shot count"):
        device.check_program(program, readout=(0, 1), shots=101)
    with pytest.raises(CapabilityError, match="does not advertise store"):
        device.check_program(
            CircuitIR(3, (ClassicalXor((0,), 1, False).instruction(),)),
            readout=(0, 1),
            shots=2,
        )
    with pytest.raises(
        CapabilityError, match="does not match the discovered device calibration"
    ):
        replace(client, device=device).execute(
            b"",
            snapshot=_snapshot(),
            backend="ibm_fez",
            shots=2,
            handoff_identity="unused",
            widths={"out": 1},
        )


@pytest.mark.parametrize(
    ("section", "fields"),
    [
        ("status", {"state": False}),
        ("status", {"state": "true"}),
        ("properties", {"calibration_id": "other"}),
        ("properties", {"backend_version": "other"}),
        ("properties", {"last_update_date": "2026-12-08T01:00:00"}),
        ("configuration", {"simulator": True}),
        ("configuration", {"basis_gates": ["cx", "id", "rz", "sx", "x"]}),
        ("configuration", {"coupling_map": [[0, 3]]}),
        ("properties", {"gates": []}),
    ],
)
def test_discovery_rejects_unusable_device_metadata(section, fields) -> None:
    transport = _DeviceMetadata()
    getattr(transport, section).update(fields)
    with pytest.raises(CapabilityError):
        _IbmExecutorClient(transport, "fixture-token", "fixture-crn").discover(
            backend="ibm_fez",
            calibration_id="cal-ibm",
        )


def test_discovery_excludes_a_faulty_cz_in_both_directions() -> None:
    transport = _DeviceMetadata()
    transport.properties["qubits"][2] = []
    transport.properties["gates"].append(
        {
            "gate": "cz",
            "qubits": [1, 0],
            "parameters": [{"name": "operational", "value": 0}],
        }
    )
    device = _IbmExecutorClient(transport, "fixture-token", "fixture-crn").discover(
        backend="ibm_fez",
        calibration_id="cal-ibm",
    )
    assert device.cz_edges == {(1, 2)}
    for wires in ((0, 1), (1, 0)):
        with pytest.raises(CapabilityError, match="unavailable calibrated CZ edge"):
            device.check_program(
                CircuitIR(3, (Instruction("cz", wires),)), readout=(0,), shots=1
            )


@_requires_native_compiler
@_requires_native_compiler
def test_ibm_layout_uses_reported_cz_errors_including_zero_fidelity() -> None:
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _CZ_LINK_ERRORS,
    )

    transport = _DeviceMetadata()
    transport.properties["qubits"][2] = []
    gates = transport.properties["gates"]
    gates[0]["parameters"] = [{"name": "gate_error", "value": 1.0}]
    gates[1]["parameters"] = [{"name": "gate_error", "value": 0.015}]
    client = _IbmExecutorClient(transport, "fixture-token", "fixture-crn")
    device = client.discover(backend="ibm_fez", calibration_id="cal-ibm")
    now = datetime(2026, 12, 8, tzinfo=timezone.utc)
    snapshot = _compilation_snapshot(device, now, calibrated_layout=True)
    assert snapshot.extensions[_CZ_LINK_ERRORS] == ((0, 1, 1.0), (1, 2, 0.015))
    compiler = _prepare_upstream_compiler(
        snapshot, CouplingMap(3, device.cz_edges), evaluated_at=now
    )
    source = CircuitIR(2, (Instruction("cx", (0, 1)),))
    _, initial, final, _ = compiler._compile_word(source, 19, None)
    assert set(initial) == {1, 2} and initial == final

    gates[0]["parameters"] = []
    incomplete = client.discover(backend="ibm_fez", calibration_id="cal-ibm")
    with pytest.raises(
        CapabilityError, match="no complete operational CZ link calibration"
    ):
        _compilation_snapshot(incomplete, now, calibrated_layout=True)


def test_store_inlining_limits_number_of_measurement_operands() -> None:
    measurements = tuple(
        Instruction(
            "measure", (0,), metadata={"is_dynamic": True, "classical_bit": index}
        )
        for index in range(33)
    )
    store = ClassicalXor(tuple(range(33)), 33, False).instruction()
    condition = Instruction(
        "x", (1,), metadata={"is_dynamic": True, "conditions": ((33, 1),)}
    )
    program = CircuitIR(2, (*measurements, store, condition))
    _physical_provider_qpy(program, classical_width=34, result_slots=(0, 1))
    with pytest.raises(ValueError, match="inlined provider condition exceeds"):
        _physical_provider_qpy(
            program, classical_width=34, result_slots=(0, 1), inline_stores=True
        )


@_requires_native_compiler
@_requires_native_compiler
def test_faulty_zero_is_excluded_from_layout_and_physical_branch_readback() -> None:
    transport = _DeviceMetadata()
    transport.properties["qubits"] = [[{"name": "operational", "value": 0}], [], []]
    device = _IbmExecutorClient(transport, "fixture-token", "fixture-crn").discover(
        backend="ibm_fez",
        calibration_id="cal-ibm",
    )
    now = datetime(2026, 12, 8, tzinfo=timezone.utc)
    snapshot = _compilation_snapshot(device, now)
    topology = CouplingMap(device.qubit_count, device.cz_edges)
    assert device.unavailable_qubits == {0}
    assert device.compile_snapshot(snapshot) is snapshot
    with pytest.raises(CapabilityError, match="differ from the qualified"):
        replace(device, unavailable_qubits=frozenset()).compile_snapshot(snapshot)

    static = _prepare_upstream_compiler(snapshot, topology, evaluated_at=now)
    source = CircuitIR(1, (Instruction("x", (0,)),))
    instructions, initial, final, _ = static._compile_word(source, 19, None)
    assert initial == final and initial in {(1,), (2,)}
    assert all(0 not in gate.wires for gate in instructions)
    assert static._compile_word(source, 19, (2,))[1:3] == ((2,), (2,))
    with pytest.raises(ArtifactCompilationError, match="unavailable physical slot"):
        static._compile_word(source, 19, (0,))
    with pytest.raises(
        ArtifactCompilationError, match="canonical unitary slot is unavailable"
    ):
        static._compile_restored_unitary(source)

    feedback = _prepare_upstream_compiler(
        snapshot, topology, evaluated_at=now, feedback=True
    )
    source = CircuitIR(
        2,
        (
            Instruction("x", (0,)),
            measurement_instruction(0, classical_bit=0),
            conditional_instruction("cx", (0, 1), classical_bit=0),
        ),
    )
    replay = _compile_validated_upstream_feedback_device(source, feedback).replay
    assert replay.program.n_wires == 3 and set(replay.final_layout) == {1, 2}
    assert all(0 not in gate.wires for gate in replay.program.instructions)
    assert replay.branch_traces
    assert all(set(wires) <= {1, 2} for _, wires, _ in replay.branch_traces)
    device.check_program(replay.program, readout=replay.final_layout, shots=2)


def _snapshot(*, qualified: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        target_identity=SimpleNamespace(
            provider="ibm-quantum", target_id="ibm-quantum:ibm_fez"
        ),
        extensions=(
            {
                _TARGET_EXTENSION: {
                    "version": "v2.0",
                    "physical_isa": True,
                    "ordered_classified_registers": True,
                    "calibration_id": "cal-ibm",
                },
            }
            if qualified
            else {}
        ),
    )


def _encoded(data: bytes) -> str:
    return b64encode(compress(data)).decode("ascii")


def _tensor(rows: list[list[int]]) -> dict[str, object]:
    width = len(rows[0])
    packed = bytearray((len(rows) * width + 7) // 8)
    for index, bit in enumerate(bit for row in rows for bit in row):
        packed[index // 8] |= bit << (index % 8)
    return {
        "data": _encoded(bytes(packed)),
        "dtype": "bool",
        "shape": [len(rows), width],
    }


class _ProbeBackend(_DeviceMetadata):
    def __init__(self, failure: str | None):
        super().__init__()
        self.configuration["max_shots"] = 256
        self.failure = failure
        self.request = None

    def post_json(self, url, payload, headers, timeout):
        assert self.request is None and url.endswith("/jobs")
        assert payload["params"]["quantum_program"]["shots"] == 256
        self.request = payload
        return {"id": "qualification-job"}

    def get_json(self, url, headers, timeout):
        if "/backends/" in url:
            return super().get_json(url, headers, timeout)
        if url.endswith("exclude_params=true"):
            return {
                "id": "qualification-job",
                "backend": "ibm_fez",
                "program": {"id": "executor"},
                "state": {"status": "Completed"},
                "calibration_id": "cal-ibm",
            }
        assert self.request is not None and url.endswith("/results")
        if self.failure in ("static", "swapped"):
            registers = {
                "out": _tensor([[1, 0] if self.failure == "swapped" else [0, 1]] * 256)
            }
        else:
            outcomes = (
                [False] * 256
                if self.failure == "missing_branch"
                else [i % 2 for i in range(256)]
            )
            reset = int(self.failure == "failed_reset")
            out = [[bit, reset ^ (1 - bit)] for bit in outcomes]
            if self.failure == "unpaired":
                out = list(reversed(out))
            registers = {
                "out": _tensor(out),
                "c": _tensor([[0, 0, 0, bit, reset] for bit in outcomes]),
            }
        return {
            "schema_version": "v2.0",
            "passthrough_data": self.request["params"]["quantum_program"][
                "passthrough_data"
            ],
            "data": [{"results": registers}],
        }


@pytest.mark.parametrize(
    ("mode", "fault", "passed"),
    [
        ("static", "static", True),
        ("static", "swapped", False),
        ("dynamic", None, True),
        ("dynamic", "missing_branch", False),
        ("dynamic", "failed_reset", False),
        ("dynamic", "unpaired", False),
    ],
)
@_requires_native_compiler
@_requires_native_compiler
def test_qualification_requires_ordered_readout_and_live_branches(
    mode, fault, passed
) -> None:
    provider = _ProbeBackend(fault)
    evidence = _run_ibm_qualification_probe(
        _IbmExecutorClient(provider, "fixture-token", "fixture-crn"),
        backend="ibm_fez",
        calibration_id="cal-ibm",
        mode=mode,
    )
    assert evidence.passed is passed and evidence.job_id == "qualification-job"
    assert len(provider.requests) == 3 and provider.request["backend"] == "ibm_fez"
    passthrough = provider.request["params"]["quantum_program"]["passthrough_data"]
    assert passthrough["flagquantum_qpy_sha256"] == evidence.circuit_sha256
    assert passthrough["flagquantum_handoff"] == evidence.artifact_id
    if mode == "static":
        assert evidence.initial_layout == (1, 0)
    elif passed:
        assert evidence.branch_shots == evidence.matching_shots == (128, 128)


@pytest.fixture
def probe_cli():
    script = (
        Path(__file__).resolve().parents[3] / "tools/validation/qualify_ibm_executor.py"
    )
    spec = spec_from_file_location("qualify_ibm_executor", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _QualifiedTransport(_ProbeBackend):
    def __init__(self, failure=None):
        super().__init__(failure)
        self.exchanges = 0
        self.submissions = 0
        self.job_reads = 0

    def post_form(self, url, payload, headers, timeout):
        assert url == "https://iam.cloud.ibm.com/identity/token"
        assert payload == {
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": "fixture-api-key",
        }
        self.exchanges += 1
        return {"access_token": "fixture-iam-token"}

    def post_json(self, url, payload, headers, timeout):
        self.submissions += 1
        if self.failure == "ambiguous":
            raise TimeoutError
        return super().post_json(url, payload, headers, timeout)

    def get_json(self, url, headers, timeout):
        if "/jobs/" in url:
            self.job_reads += 1
        if url.endswith("exclude_params=false"):
            details = super().get_json(
                url.replace("exclude_params=false", "exclude_params=true"),
                headers,
                timeout,
            )
            return {**details, "params": self.request["params"]}
        return super().get_json(url, headers, timeout)


@_requires_native_compiler
@_requires_native_compiler
def test_ibm_probe_cli_checks_then_submits_once_and_resumes(
    probe_cli, tmp_path, capsys
) -> None:
    transport = _QualifiedTransport()
    environment = {
        "IBM_QUANTUM_CRN": "fixture-instance",
        "IBM_QUANTUM_API_KEY": "fixture-api-key",
    }
    options = [
        "--backend",
        "ibm_fez",
        "--calibration-id",
        "cal-ibm",
        "--mode",
        "dynamic",
    ]
    assert (
        probe_cli.main(
            ["check", *options], environment=environment, transport=transport
        )
        == 0
    )
    preview = json.loads(capsys.readouterr().out)
    assert preview["phase"] == "prepared" and preview["widths"] == {"c": 5, "out": 2}
    assert (transport.exchanges, transport.submissions, transport.job_reads) == (
        1,
        0,
        0,
    )

    journal = tmp_path / "device-probe.json"
    file_args = ["--journal", str(journal)]
    assert (
        probe_cli.main(
            ["submit", *options, *file_args],
            environment=environment,
            transport=transport,
        )
        == 0
    )
    assert json.loads(journal.read_text())["phase"] == "submitted"
    assert (transport.exchanges, transport.submissions, transport.job_reads) == (
        2,
        1,
        0,
    )
    assert (
        probe_cli.main(
            ["submit", *options, *file_args],
            environment=environment,
            transport=transport,
        )
        == 1
    )
    assert (
        probe_cli.main(
            ["resume", *file_args], environment=environment, transport=transport
        )
        == 0
    )
    report = json.loads(journal.read_text())
    assert report["passed"] is True and report["phase"] == "complete"
    assert (
        report["matching_shots"] == [128, 128]
        and len(report["classified_rows"]["out"]) == 256
    )
    assert (transport.exchanges, transport.submissions, transport.job_reads) == (
        3,
        1,
        2,
    )
    assert (
        probe_cli.main(["resume", *file_args], environment={}, transport=transport) == 0
    )
    assert (transport.exchanges, transport.submissions, transport.job_reads) == (
        3,
        1,
        2,
    )
    assert (
        "fixture-api-key" not in journal.read_text()
        and "fixture-iam-token" not in journal.read_text()
    )
    report["classified_rows"]["out"][0][0] ^= 1
    journal.write_text(json.dumps(report))
    assert (
        probe_cli.main(["resume", *file_args], environment={}, transport=transport) == 1
    )
    assert (transport.exchanges, transport.submissions, transport.job_reads) == (
        3,
        1,
        2,
    )


@_requires_native_compiler
@_requires_native_compiler
def test_ibm_probe_cli_keeps_ambiguous_submissions_from_being_repeated(
    probe_cli, tmp_path
) -> None:
    transport = _QualifiedTransport("ambiguous")
    environment = {
        "IBM_QUANTUM_CRN": "fixture-instance",
        "IBM_QUANTUM_IAM_TOKEN": "fixture-iam-token",
    }
    file_args = ["--journal", str(tmp_path / "possible-job.json")]
    submit = [
        "submit",
        "--backend",
        "ibm_fez",
        "--calibration-id",
        "cal-ibm",
        "--mode",
        "static",
        *file_args,
    ]
    assert probe_cli.main(submit, environment=environment, transport=transport) == 1
    assert json.loads(Path(file_args[-1]).read_text())["phase"] == "prepared"
    assert probe_cli.main(submit, environment=environment, transport=transport) == 1
    assert (
        probe_cli.main(
            ["resume", *file_args], environment=environment, transport=transport
        )
        == 1
    )
    assert (transport.submissions, transport.job_reads) == (1, 0)


class _Executor:
    def __init__(self, failure: str | None) -> None:
        self.failure = failure
        self.posts = 0
        self.gets = 0
        self.echo: dict[str, str] = {}

    def post_json(self, url, payload, headers, timeout):
        self.posts += 1
        self.echo = payload["params"]["quantum_program"]["passthrough_data"]
        if self.failure == "ambiguous":
            raise TimeoutError("response dropped")
        if self.failure == "malformed_job":
            return {"id": "invalid/job"}
        return {"id": "known_job"}

    def get_json(self, url, headers, timeout):
        self.gets += 1
        if url.endswith("exclude_params=true"):
            return {
                "id": "other_job" if self.failure == "job" else "known_job",
                "backend": "other_backend" if self.failure == "backend" else "ibm_fez",
                "calibration_id": (
                    "other_cal" if self.failure == "calibration" else "cal-ibm"
                ),
                "program": {"id": "executor"},
                "state": {
                    "status": "Failed" if self.failure == "failed" else "Completed"
                },
            }
        return {
            "schema_version": "v2.0",
            "passthrough_data": (
                dict(self.echo, flagquantum_handoff="other")
                if self.failure == "echo"
                else self.echo
            ),
            "data": [{"results": {"out": _tensor([[1, 0, 0], [0, 1, 0]])}}],
        }


def _execute(transport: _Executor, *, qualified: bool = True):
    program = CircuitIR(3, (Instruction("x", (1,)),))
    qpy = _physical_provider_qpy(program, classical_width=0, result_slots=(1, 0, 2))
    client = _IbmExecutorClient(transport, "fixture-token", "fixture-crn")
    return client.execute(
        qpy,
        snapshot=_snapshot(qualified=qualified),
        backend="ibm_fez",
        shots=2,
        handoff_identity="known_handoff",
        widths={"out": 3},
    )


def test_pack_order_stays_contiguous_across_shot_boundaries() -> None:
    rows = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]]
    assert _classified_rows(_tensor(rows), shots=5, width=3) == tuple(map(tuple, rows))


@pytest.mark.parametrize(
    "fault",
    [
        {"shape": [3, 5]},
        {"shape": [True, 3]},
        {"dtype": "u8"},
        {"data": "invalid"},
        {"data": _encoded(b"\x00")},
        {"data": _encoded(b"\xff\xff")},
        {"data": _encoded(b"\0" * 32)},
    ],
)
def test_result_rejects_bad_tensor(fault: dict[str, object]) -> None:
    with pytest.raises(ExecutionError, match="classified register"):
        _classified_rows(_tensor([[0, 0, 0]] * 5) | fault, shots=5, width=3)


def test_unqualified_snapshot_cannot_create_a_job() -> None:
    transport = _Executor(None)
    with pytest.raises(CapabilityError, match="qualified physical"):
        _execute(transport, qualified=False)
    assert transport.posts == transport.gets == 0


@pytest.mark.parametrize(
    ("failure", "message", "gets"),
    [
        ("ambiguous", "outcome is unknown", 0),
        ("malformed_job", "no valid job", 0),
        ("job", "different submission", 1),
        ("backend", "different submission", 1),
        ("calibration", "calibration", 1),
        ("failed", "did not complete", 1),
        ("echo", "does not bind", 2),
    ],
)
def test_executor_preserves_job_identity_without_reposting(
    failure: str, message: str, gets: int
) -> None:
    transport = _Executor(failure)
    with pytest.raises(ExecutionError, match=message):
        _execute(transport)
    assert transport.posts == 1 and transport.gets == gets


def test_executor_decodes_physical_terminal_register_in_logical_order() -> None:
    transport = _Executor(None)
    job, result = _execute(transport)
    assert job == "known_job"
    assert result == {"out": ((1, 0, 0), (0, 1, 0))}
    assert transport.posts == 1 and transport.gets == 2


def _public_ibm_snapshot(transport, now):
    from flagquantum.compiler.artifacts.projected_handoff import PROJECTED_TOPOLOGY
    from flagquantum.compute.remote.qpu._ibm_executor import _IbmDeviceBinding
    from flagquantum.core.target_capabilities import EvidenceLevel, FactExposure

    device = _IbmDeviceBinding.from_responses(
        "ibm_fez",
        "cal-ibm",
        configuration=transport.configuration,
        properties=transport.properties,
        status=transport.status,
    )
    snapshot = _compilation_snapshot(device, now)
    fact = snapshot.facts[0]
    facts = {
        "qubits.logical_capacity": device.qubit_count,
        "limits.maximum_program_operations": 1000,
        "limits.maximum_shots": device.max_shots,
        "artifacts.profiles": ("openqasm-3.0",),
        "measurements.results": ("samples",),
        "precision.effective_dtype": "complex128",
    }
    return replace(
        snapshot,
        snapshot_id="",
        facts=(
            *snapshot.facts,
            *(
                replace(
                    fact,
                    name=name,
                    value=value,
                    fact_exposure=(
                        FactExposure.OBSERVED
                        if name == "precision.effective_dtype"
                        else FactExposure.DECLARED
                    ),
                )
                for name, value in facts.items()
            ),
        ),
        evidence_refs=tuple(
            replace(ref, level=EvidenceLevel.OBSERVABLE)
            for ref in snapshot.evidence_refs
        ),
        extensions={
            **snapshot.to_dict()["extensions"],
            PROJECTED_TOPOLOGY: CouplingMap(
                device.qubit_count, device.cz_edges
            ).topology_identity,
            **_snapshot().extensions,
        },
    )


@_requires_native_compiler
@_requires_native_compiler
def test_public_ibm_target_uses_existing_compile_and_run_without_sdk() -> None:
    import flagquantum as fq
    from flagquantum.compute.remote import ibm_executor_target
    from flagquantum.compute.remote.qpu import ibm_executor_target as qpu_entry

    assert ibm_executor_target is qpu_entry
    transport = _ProbeBackend("static")
    snapshot = _public_ibm_snapshot(transport, datetime.now(timezone.utc))
    circuit = CircuitIR(2, (Instruction("x", (1,)),), dtype="complex128")
    with ibm_executor_target(
        "ibm_fez",
        token="fixture-token",
        service_crn="fixture-crn",
        static_snapshot=snapshot,
        transport=transport,
    ) as target:
        assert target == "ibm-quantum:ibm_fez"
        compiled = fq.compile(circuit, target=target, target_qubits=(1, 0))
        assert compiled.metadata["target_unitary_compilation"][
            "routed_initial_layout"
        ] == (1, 0)
        assert len(transport.requests) == 3 and transport.request is None
        result = fq.run(
            circuit,
            target=target,
            shots=256,
            outputs=fq.samples(),
            target_qubits=(1, 0),
        )
        assert result.samples.tolist() == [[0, 1]] * 256
        assert result.provenance["provider_job_id"] == "qualification-job"
    with pytest.raises(ValueError, match="requires a named external compiler"):
        fq.compile(circuit, target=target)
    assert transport.request["calibration_id"] == "cal-ibm"


@_requires_native_compiler
@_requires_native_compiler
def test_public_ibm_static_sampling_compilation_can_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flagquantum as fq
    from flagquantum.compiler.artifacts import projected_handoff
    from flagquantum.compute.remote import ibm_executor_target
    from flagquantum.core.ir import MeasurementNode

    def refuse_compilation(*args, **kwargs):
        raise AssertionError("native compiler called")

    def reject_stale_snapshot(*args, **kwargs):
        raise ArtifactCompilationError("projected target snapshot is not current")

    source = CircuitIR(
        2,
        (Instruction("x", (1,)),),
        dtype="complex128",
        measurements=(MeasurementNode("samples", (1, 0), shots=256),),
    )
    direct = _ProbeBackend("static")
    replay = _ProbeBackend("static")
    snapshot = _public_ibm_snapshot(direct, datetime.now(timezone.utc))
    layout = (1, 0)
    for transport in (direct, replay):
        with ibm_executor_target(
            "ibm_fez",
            token="fixture-token",
            service_crn="fixture-crn",
            static_snapshot=snapshot,
            transport=transport,
        ) as target:
            if transport is direct:
                expected = fq.run(source, target=target, target_qubits=layout)
                continue
            compiled = fq.compile(source, target=target, target_qubits=layout)
            portable = CircuitIR.from_json(compiled.to_json())
            assert portable.measurements[0].wires == (0, 1)
            assert (
                fq.compile(portable, target=target).content_hash
                == portable.content_hash
            )
            with pytest.raises(CapabilityError, match="target_qubits conflicts"):
                fq.run(portable, target=target, target_qubits=(0, 1))
            edited = replace(portable, instructions=())
            with pytest.raises(
                CapabilityError, match="does not match native source replay"
            ):
                fq.run(edited, target=target)
            assert replay.request is None
            with monkeypatch.context() as stage:
                stage.setattr(
                    _PreparedUpstreamCompiler, "_compile_word", refuse_compilation
                )
                with (
                    ibm_executor_target(
                        "ibm_fez",
                        token="fixture-token",
                        service_crn="fixture-crn",
                        static_snapshot=snapshot,
                        transport=_ProbeBackend("static"),
                    ) as nested,
                    pytest.raises(AssertionError, match="native compiler called"),
                ):
                    fq.run(portable, target=nested)
                with monkeypatch.context() as stale:
                    stale.setattr(
                        projected_handoff,
                        "_check_freshness",
                        reject_stale_snapshot,
                    )
                    with pytest.raises(
                        ArtifactCompilationError, match="snapshot is not current"
                    ):
                        fq.run(portable, target=target)
                assert replay.request is None
                actual = fq.run(portable, target=target)
            assert (
                expected.samples.tolist() == actual.samples.tolist() == [[1, 0]] * 256
            )

    with pytest.raises(CapabilityError, match="requires its qualified target"):
        fq.run(portable, target=target)
    assert (
        direct.request["params"]["quantum_program"]
        == replay.request["params"]["quantum_program"]
    )


@_requires_native_compiler
@_requires_native_compiler
def test_ibm_static_artifact_submission_verifies_the_transport_binding(
    monkeypatch,
) -> None:
    from math import pi

    from flagquantum.compiler.artifacts.artifact_compilation import (
        compile_circuit_artifact_for_target,
    )
    from flagquantum.compiler.artifacts.projected_handoff import _handoff_state
    from flagquantum.compute.remote.qpu.ibm import (
        ibm_executor_target,
        run_ibm_executor_artifact,
    )
    from flagquantum.core._artifacts import (
        ProgramArtifactV2,
        bind_circuit_artifact,
        read_program_artifact_json,
    )
    from flagquantum.core._compilation_evidence import (
        read_compilation_evidence_bundle_json,
    )
    from flagquantum.core.ir import MeasurementNode
    from flagquantum.core.parameters import Parameter

    transport = _ProbeBackend("static")
    now = datetime.now(timezone.utc)
    snapshot = _public_ibm_snapshot(transport, now)
    coupling = CouplingMap(3, ((0, 1),))
    source = ProgramArtifactV2.from_circuit_ir(
        CircuitIR(
            2,
            (Instruction("rx", (1,), {"theta": Parameter("angle")}),),
            measurements=(MeasurementNode("samples", (0, 1)),),
            dtype="complex128",
        ),
        producer="executor-artifact-test",
    )
    binding = bind_circuit_artifact(source, {"angle": pi}, producer="binding-test")
    artifact, evidence = compile_circuit_artifact_for_target(
        binding,
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=snapshot,
        producer="flagquantum.compiler",
        coupling_map=coupling,
        evaluated_at=now,
        initial_layout=(1, 0),
        evidence_version="5.0",
    )
    portable = read_program_artifact_json(artifact.to_json())
    independent = read_compilation_evidence_bundle_json(evidence.to_json())
    _handoff_state.__dict__.clear()
    calls = 0
    compile_word = _PreparedUpstreamCompiler._compile_word

    def count_replay(*args, **kwargs):
        nonlocal calls
        calls += 1
        return compile_word(*args, **kwargs)

    monkeypatch.setattr(_PreparedUpstreamCompiler, "_compile_word", count_replay)
    with ibm_executor_target(
        "ibm_fez",
        token="fixture-token",
        service_crn="fixture-crn",
        static_snapshot=snapshot,
        transport=transport,
    ) as target:
        with pytest.raises(ExecutionError, match="binding"):
            run_ibm_executor_artifact(
                bind_circuit_artifact(source, {"angle": 0.0}, producer="binding-test"),
                portable,
                evidence=independent,
                target=target,
                shots=256,
            )
        assert transport.request is None
        result = run_ibm_executor_artifact(
            binding,
            portable,
            evidence=independent,
            target=target,
            shots=256,
        )
    assert calls == 1
    assert result.samples.tolist() == [[0, 1]] * 256


@_requires_native_compiler
@_requires_native_compiler
def test_public_ibm_unitary_compilation_preserves_source_width_on_execution() -> None:
    import flagquantum as fq
    from flagquantum.compute.remote import ibm_executor_target

    source = CircuitIR(2, (Instruction("x", (1,)),), dtype="complex128")
    direct = _ProbeBackend("static")
    same_binding = _ProbeBackend("static")
    new_binding = _ProbeBackend("static")
    snapshot = _public_ibm_snapshot(direct, datetime.now(timezone.utc))
    credentials = {"token": "fixture-token", "service_crn": "fixture-crn"}
    layout = (1, 0)
    with ibm_executor_target(
        "ibm_fez", **credentials, static_snapshot=snapshot, transport=direct
    ) as target:
        expected = fq.run(
            source, target=target, shots=256, outputs=fq.samples(), target_qubits=layout
        )
    with ibm_executor_target(
        "ibm_fez", **credentials, static_snapshot=snapshot, transport=same_binding
    ) as target:
        compiled = fq.compile(source, target=target, target_qubits=layout)
        assert compiled.n_wires == 3
        portable = CircuitIR.from_json(compiled.to_json())
        assert fq.compile(portable, target=target).content_hash == portable.content_hash
        with pytest.raises(CapabilityError, match="target_qubits conflicts"):
            fq.run(portable, target=target, shots=256, target_qubits=(0, 1))
        actual = fq.run(portable, target=target, shots=256, outputs=fq.samples())
    with ibm_executor_target(
        "ibm_fez", **credentials, static_snapshot=snapshot, transport=new_binding
    ) as target:
        edited = replace(portable, instructions=())
        with pytest.raises(
            CapabilityError, match="does not match native source replay"
        ):
            fq.run(edited, target=target, shots=256)
        assert new_binding.request is None
        replayed = fq.run(portable, target=target, shots=256, outputs=fq.samples())
    with pytest.raises(CapabilityError, match="requires its qualified target"):
        fq.run(portable, target=target, shots=256)
    assert (
        expected.samples.tolist()
        == actual.samples.tolist()
        == replayed.samples.tolist()
    )
    assert expected.samples.tolist() == [[0, 1]] * 256
    assert (
        direct.request["params"]["quantum_program"]
        == (same_binding.request["params"]["quantum_program"])
        == new_binding.request["params"]["quantum_program"]
    )


def test_public_ibm_target_restores_outer_modes_and_clears_unspecified_modes() -> None:
    from flagquantum.compute.remote.qpu import ibm_executor_target
    from flagquantum.runtime.dynamic.projected_execution import (
        _resolve_qualified_projected_target,
    )
    from flagquantum.runtime.projected_static_execution import (
        _resolve_qualified_projected_static_target,
    )

    outer = _DeviceMetadata()
    inner = _DeviceMetadata()
    snapshot = _public_ibm_snapshot(outer, datetime.now(timezone.utc))
    credentials = {"token": "fixture-token", "service_crn": "fixture-crn"}
    with ibm_executor_target(
        "ibm_fez",
        **credentials,
        static_snapshot=snapshot,
        transport=outer,
    ) as target:
        static = _resolve_qualified_projected_static_target(target)
        assert (
            static is not None and _resolve_qualified_projected_target(target) is None
        )
        with ibm_executor_target(
            "ibm_fez", **credentials, dynamic_snapshot=snapshot, transport=inner
        ):
            dynamic = _resolve_qualified_projected_target(target)
            assert (
                dynamic is not None
                and _resolve_qualified_projected_static_target(target) is None
            )
            with ibm_executor_target(
                "ibm_fez", **credentials, static_snapshot=snapshot, transport=outer
            ):
                assert _resolve_qualified_projected_static_target(target) is not None
                assert _resolve_qualified_projected_target(target) is None
            assert _resolve_qualified_projected_target(target) is dynamic
        assert _resolve_qualified_projected_static_target(target) is static
        assert _resolve_qualified_projected_target(target) is None
    assert _resolve_qualified_projected_static_target(target) is None
    assert _resolve_qualified_projected_target(target) is None


def test_public_ibm_target_rejects_stale_snapshot_without_network() -> None:
    from flagquantum.compute.remote.qpu import ibm_executor_target

    transport = _DeviceMetadata()
    stale = _public_ibm_snapshot(transport, datetime(2026, 1, 1, tzinfo=timezone.utc))
    with (
        pytest.raises(CapabilityError, match="evidence is not current"),
        ibm_executor_target(
            "ibm_fez",
            token="fixture-token",
            service_crn="fixture-crn",
            static_snapshot=stale,
            transport=transport,
        ),
    ):
        pytest.fail("a stale snapshot must not bind")
    assert transport.requests == []


@pytest.mark.parametrize("mode", ("static", "dynamic"))
@pytest.mark.parametrize("calibrated_layout", (False, True))
@_requires_native_compiler
@_requires_native_compiler
def test_ibm_probe_cli_exports_only_verified_snapshot(
    probe_cli, tmp_path, capsys, mode, calibrated_layout, monkeypatch
):
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _CZ_LINK_ERRORS,
    )
    from flagquantum.compute.remote.qpu import ibm_executor_target
    from flagquantum.core.target_capabilities import TargetCapabilitySnapshot

    transport = _QualifiedTransport("static" if mode == "static" else None)
    if calibrated_layout:
        for gate in transport.properties["gates"]:
            if gate["gate"] == "cz":
                gate["parameters"].append({"name": "gate_error", "value": 0.014})
    environment = {
        "IBM_QUANTUM_CRN": "fixture-instance",
        "IBM_QUANTUM_API_KEY": "fixture-api-key",
    }
    journal = tmp_path / "probe.json"
    capability_file = tmp_path / "capabilities.json"
    exported = tmp_path / "qualified.json"

    def dynamic_features(candidate, extensions):
        from datetime import timedelta

        from flagquantum.compute.remote.package import CloudBackendProfile
        from flagquantum.core.target_capabilities import FactExposure
        from flagquantum.runtime.dynamic.conformance import DynamicFeatureSet
        from flagquantum.runtime.dynamic.remote_capabilities import (
            dynamic_remote_snapshot,
        )

        identity = candidate.target_identity
        profile = CloudBackendProfile(
            provider=identity.provider,
            name="ibm_fez",
            n_qubits=transport.configuration["n_qubits"],
            supports_dynamic_circuits=True,
            dynamic_dialect="openqasm3",
        )
        declaration = dynamic_remote_snapshot(
            profile,
            features=DynamicFeatureSet(
                "fixture", supported_conditional_gates=("x", "sx", "rz", "cz")
            ),
            captured_at=now,
            ttl=timedelta(minutes=5),
            provider_version=identity.provider_version,
            target_revision=identity.target_revision,
            environment_id=identity.environment_id,
            evidence_id="fixture-dynamic-results",
            evidence_sha256="1" * 64,
            evidence_state="verified",
        )
        target_fact = next(
            fact for fact in declaration.facts if fact.name == "target.class"
        )
        return replace(
            candidate,
            snapshot_id="",
            facts=(
                *candidate.facts,
                target_fact,
                replace(
                    target_fact,
                    name="dynamic.classical_assignments",
                    value=("xor", "guarded_xor", "assigned_readout"),
                    fact_exposure=FactExposure.OBSERVED,
                ),
            ),
            evidence_refs=(*candidate.evidence_refs, declaration.evidence_refs[0]),
            extensions={**extensions, **declaration.to_dict()["extensions"]},
        )

    now = datetime.now(timezone.utc)
    candidate = _public_ibm_snapshot(transport, now)
    extensions = candidate.to_dict()["extensions"]
    del extensions[_TARGET_EXTENSION]
    candidate = replace(candidate, snapshot_id="", extensions=extensions)
    if mode == "dynamic":
        candidate = dynamic_features(candidate, extensions)
    capability_file.write_text(json.dumps(candidate.to_dict()))

    def run(*args):
        return probe_cli.main(list(args), environment=environment, transport=transport)

    journal_args = ("--journal", str(journal))
    export = (
        "snapshot",
        *journal_args,
        "--capabilities",
        str(capability_file),
        "--output",
        str(exported),
    )
    probe_options = (
        "--backend",
        "ibm_fez",
        "--calibration-id",
        "cal-ibm",
        "--mode",
        mode,
        "--capabilities",
        str(capability_file),
    )
    if calibrated_layout:
        probe_options += ("--calibrated-layout",)
    missing_fact = (
        "dynamic.classical_assignments" if mode == "dynamic" else "limits.maximum_shots"
    )
    incomplete = replace(
        candidate,
        snapshot_id="",
        facts=tuple(fact for fact in candidate.facts if fact.name != missing_fact),
    )
    capability_file.write_text(json.dumps(incomplete.to_dict()))
    assert run("check", *probe_options) == 1
    assert missing_fact in capsys.readouterr().err
    assert run("submit", *probe_options, *journal_args) == 1
    assert transport.submissions == 0 and not journal.exists()

    capability_file.write_text(json.dumps(candidate.to_dict()))
    assert run("check", *probe_options) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["public_request_checked"] is True
    assert preview["portable_artifact_request_checked"] is True
    assert transport.submissions == 0 and not journal.exists()

    def reject_artifact(*args, **kwargs):
        raise ExecutionError("portable artifact replay failed")

    with monkeypatch.context() as staged:
        staged.setattr(probe_cli, "run_ibm_executor_artifact", reject_artifact)
        assert run("submit", *probe_options, *journal_args) == 1
    assert "portable artifact replay failed" in capsys.readouterr().err
    assert transport.submissions == 0 and not journal.exists()

    assert run("submit", *probe_options, *journal_args) == 0
    assert run(*export) == 1 and not exported.exists()
    assert run("resume", *journal_args) == 0
    accepted_record = json.loads(journal.read_text())
    assert accepted_record["passed"] is True

    # A result digest is locally reproducible and cannot by itself prove that
    # the rows came from the job. The export rereads the provider result.
    edited = json.loads(journal.read_text())
    edited["classified_rows"]["out"][0][0] ^= 1
    edited["result_sha256"] = probe_cli._result_digest(edited["classified_rows"])
    journal.write_text(json.dumps(edited))
    assert run(*export) == 1 and not exported.exists()
    assert "job readback does not match" in capsys.readouterr().err
    journal.write_text(json.dumps(accepted_record))

    circuits = transport.request["params"]["quantum_program"]["circuits"]
    original_qpy = circuits["b64_data"]
    circuits["b64_data"] = _encoded(b"another payload")
    assert run(*export) == 1 and not exported.exists()
    assert "input does not match the qualified QPY" in capsys.readouterr().err
    circuits["b64_data"] = original_qpy

    # An expired capability declaration cannot be refreshed by an old journal.
    expired = replace(
        candidate,
        snapshot_id="",
        captured_at="2026-01-01T00:00:00+00:00",
        valid_until="2026-01-01T01:00:00+00:00",
    )
    capability_file.write_text(json.dumps(expired.to_dict()))
    assert run(*export) == 1 and not exported.exists()
    assert "capability snapshot is not current" in capsys.readouterr().err
    capability_file.write_text(json.dumps(candidate.to_dict()))
    assert run(*export) == 0 and transport.submissions == 1

    qualified = TargetCapabilitySnapshot.from_dict(json.loads(exported.read_text()))
    assert qualified.facts == candidate.facts
    assert qualified.valid_until == candidate.valid_until
    proof = qualified.extensions[_TARGET_EXTENSION]["probe"]
    assert proof["mode"] == mode and proof["job_id"] == "qualification-job"
    assert (_CZ_LINK_ERRORS in qualified.extensions) == calibrated_layout
    assert proof.get("calibrated_layout", False) == calibrated_layout
    assert proof["portable_artifact_request_checked"] is True
    assert proof["qpy_sha256"] == accepted_record["qpy_sha256"]
    assert proof["result_sha256"] == accepted_record["result_sha256"]
    assert "fixture-iam-token" not in exported.read_text()
    assert "fixture-instance" not in exported.read_text()
    args = {"backend": "ibm_fez", "token": "fixture-iam-token", "transport": transport}
    qualified_mode = {f"{mode}_snapshot": qualified}
    with ibm_executor_target(
        **args, service_crn="fixture-instance", **qualified_mode
    ) as target:
        assert target == "ibm-quantum:ibm_fez"
    if calibrated_layout:
        errors = qualified.extensions[_CZ_LINK_ERRORS]
        assert errors and all(rate == 0.014 for _, _, rate in errors)
        for bad in (None, (*errors[1:], (*errors[0][:2], 0.8))):
            extensions = qualified.to_dict()["extensions"]
            if bad is None:
                extensions.pop(_CZ_LINK_ERRORS)
            else:
                extensions[_CZ_LINK_ERRORS] = bad
            forged = replace(qualified, snapshot_id="", extensions=extensions)
            with (
                pytest.raises(
                    CapabilityError, match="layout calibration|CZ link errors"
                ),
                ibm_executor_target(
                    **args,
                    service_crn="fixture-instance",
                    **{f"{mode}_snapshot": forged},
                ),
            ):
                pytest.fail("altered calibration must fail before execution")
    with (
        pytest.raises(CapabilityError, match="mode or service instance"),
        ibm_executor_target(**args, service_crn="wrong-instance", **qualified_mode),
    ):
        pytest.fail("a proof for another instance must not bind")
    other_mode = "dynamic" if mode == "static" else "static"
    with (
        pytest.raises(CapabilityError, match="mode or service instance"),
        ibm_executor_target(
            **args,
            service_crn="fixture-instance",
            **{f"{other_mode}_snapshot": qualified},
        ),
    ):
        pytest.fail("a proof for the other mode must not bind")
    transport.properties["last_update_date"] = "2026-12-08T01:10:00Z"
    with (
        pytest.raises(CapabilityError, match="discovered calibration metadata"),
        ibm_executor_target(**args, service_crn="fixture-instance", **qualified_mode),
    ):
        pytest.fail("a proof for different calibration metadata must not bind")
    assert transport.submissions == 1
