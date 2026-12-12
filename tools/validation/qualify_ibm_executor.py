"""Check, submit, read, and export evidence for an IBM Executor probe."""

import json
import os
import sys
from argparse import ArgumentParser
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError

import flagquantum as fq
from flagquantum.compiler.artifacts.artifact_compilation import (
    compile_circuit_artifact_for_target,
)
from flagquantum.compiler.artifacts.projected_feedback_handoff import (
    FeedbackCompilationArtifact,
)
from flagquantum.compiler.artifacts.projected_handoff import (
    PROJECTED_TOPOLOGY,
    _handoff_state,
)
from flagquantum.compiler.artifacts.upstream_static_compilation import (
    _upstream_target_basis,
)
from flagquantum.compiler.formats._measurement_readback import (
    _preserve_measurement_readback,
)
from flagquantum.compiler.topology.coupling import CouplingMap
from flagquantum.compute.remote.qpu._ibm_executor import (
    _EXECUTOR_VERSION,
    _HERON_BASIS,
    _PROVIDER,
    _TARGET_EXTENSION,
    _bind_qualified_ibm_executor,
    _IbmExecutorClient,
    _probe_device_binding,
    _verify_probe_job_input,
)
from flagquantum.compute.remote.qpu._ibm_qualification import (
    _SHOTS,
    _assess_ibm_probe_rows,
    _ibm_probe_source,
    _prepare_ibm_qualification_probe,
)
from flagquantum.compute.remote.qpu.ibm import (
    _IbmTransport,
    run_ibm_executor_artifact,
)
from flagquantum.core._artifacts import (
    ProgramArtifactV2,
    ProgramArtifactV3,
    read_program_artifact_json,
)
from flagquantum.core._compilation_evidence import (
    read_compilation_evidence_bundle_json,
)
from flagquantum.core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
from flagquantum.core.ir import CircuitIR
from flagquantum.core.target_capabilities import (
    RequirementSet,
    TargetCapabilitySnapshot,
    match_target_capabilities,
)
from flagquantum.errors import CapabilityError, CompilationError, ExecutionError

_IAM_URL = "https://iam.cloud.ibm.com/identity/token"
_SCHEMA = "flagquantum.ibm_executor_qualification_probe.v1"


def _client(environment, transport, region, wait):
    crn = environment.get("IBM_QUANTUM_CRN")
    token = environment.get("IBM_QUANTUM_IAM_TOKEN")
    key = environment.get("IBM_QUANTUM_API_KEY")
    if not crn or not (token or key):
        raise ValueError(
            "Set IBM_QUANTUM_CRN and IBM_QUANTUM_API_KEY or IBM_QUANTUM_IAM_TOKEN"
        )
    if token and key:
        raise ValueError("Set only one IBM Quantum credential")
    if key:
        try:
            payload = transport.post_form(
                _IAM_URL,
                {"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": key},
                {"Accept": "application/json"},
                30,
            )
        except (OSError, ValueError) as error:
            code = f" (HTTP {error.code})" if isinstance(error, HTTPError) else ""
            raise ExecutionError(f"IBM IAM credential exchange failed{code}") from None
        token = payload.get("access_token") if isinstance(payload, Mapping) else None
        if not isinstance(token, str) or not token or token != token.strip():
            raise ExecutionError("IBM IAM did not return a valid access token")
    return _IbmExecutorClient(transport, token, crn, region=region, result_timeout=wait)


def _write_journal(path, payload, *, create=False):
    if create:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
    else:
        temporary = None
        try:
            with NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, delete=False
            ) as file:
                temporary = Path(file.name)
                json.dump(payload, file, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _prepare(client, backend, calibration, mode, *, calibrated_layout=False):
    device = client.discover(backend=backend, calibration_id=calibration)
    captured = datetime.now(timezone.utc)
    plan = _prepare_ibm_qualification_probe(
        device, mode=mode, captured=captured, calibrated_layout=calibrated_layout
    )
    record = dict(
        schema=_SCHEMA,
        phase="prepared",
        mode=mode,
        region=client.region,
        backend=backend,
        calibration_id=calibration,
        backend_version=device.backend_version,
        calibrated_at=device.calibrated_at.isoformat(),
        device_metadata_sha256=device.response_digests,
        physical_width=device.qubit_count,
        cz_couplings=len(device.cz_edges),
        captured_at=captured.isoformat(),
        probe_compiled_at=captured.isoformat(),
        initial_layout=plan.initial_layout,
        readout=plan.readout,
        shots=_SHOTS,
        widths=plan.widths,
        artifact_id=plan.artifact_id,
        qpy_sha256=sha256(plan.qpy).hexdigest(),
    )
    if calibrated_layout:
        record["calibrated_layout"] = True
    return replace(client, device=device), plan, record


def _resume(client, path, record):
    if record.get("instance_sha256") != sha256(client.service_crn.encode()).hexdigest():
        raise ValueError("The probe journal belongs to another IBM instance")
    archive = None
    widths = {"out": 2}
    if record["mode"] == "dynamic":
        replay = CircuitIR.from_dict(record["feedback_replay"])
        _, archive = _preserve_measurement_readback(replay)
        widths["c"] = archive.classical_width + len(archive.measurement_slots)
    if widths != record["widths"] or record["shots"] != _SHOTS:
        raise ValueError("The probe journal has an invalid register or shot binding")
    rows = client._read_calibrated_job(
        record["job_id"],
        backend=record["backend"],
        calibration=record["calibration_id"],
        handoff_identity=record["artifact_id"],
        qpy_sha256=record["qpy_sha256"],
        shots=_SHOTS,
        widths=widths,
    )
    totals, matches, resets, passed = _assess_ibm_probe_rows(archive, rows)
    record.update(
        phase="complete",
        branch_shots=totals,
        matching_shots=matches,
        reset_zero_shots=resets,
        passed=passed,
        classified_rows=rows,
        result_sha256=_result_digest(rows),
        verified_at=datetime.now(timezone.utc).isoformat(),
    )
    _write_journal(path, record)
    return passed


def _result_digest(rows):
    return sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _read_journal(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("schema") != _SCHEMA:
        raise ValueError("Unrecognized IBM qualification journal")
    if record.get("mode") not in {"static", "dynamic"}:
        raise ValueError("Invalid mode in IBM qualification journal")
    if type(record.get("calibrated_layout", False)) is not bool:
        raise ValueError("Invalid layout calibration mode in IBM qualification journal")
    return record


def _check_completed_probe(record):
    if record.get("phase") != "complete" or record.get("passed") is not True:
        raise ValueError("A passing completed IBM probe is required")
    if _result_digest(record["classified_rows"]) != record["result_sha256"]:
        raise ValueError("The recorded classified rows do not match their digest")


def _check_snapshot_device(candidate, device, now):
    identity = candidate.target_identity
    backend, calibration = device.backend, device.calibration_id
    if (
        identity.provider != _PROVIDER
        or identity.target_id != f"{_PROVIDER}:{backend}"
        or identity.target_revision != calibration
        or identity.provider_version != device.backend_version
    ):
        raise CapabilityError(
            "The capability snapshot identifies a different IBM device or calibration"
        )
    if not match_target_capabilities(
        RequirementSet(requirements=()), candidate, evaluated_at=now
    ).executable:
        raise CapabilityError("IBM capability snapshot is not current")

    coupling = CouplingMap(device.qubit_count, sorted(device.cz_edges))
    if candidate.extensions.get(PROJECTED_TOPOLOGY) != coupling.topology_identity:
        raise CapabilityError(
            "IBM device topology differs from the capability snapshot"
        )
    if _upstream_target_basis(candidate, coupling, now) != _HERON_BASIS:
        raise CapabilityError("IBM device basis differs from the capability snapshot")


class _CapturedRequestError(Exception):
    def __init__(self, payload):
        self.payload = payload


class _ReadOnlyPreview:
    def get_json(self, url, headers, timeout):
        raise ExecutionError("IBM request preview attempted a provider read")

    def post_form(self, url, payload, headers, timeout):
        raise ExecutionError("IBM request preview attempted a credential exchange")

    def post_json(self, url, payload, headers, timeout):
        if not url.endswith("/jobs"):
            raise ExecutionError("IBM preview attempted an unexpected request")
        raise _CapturedRequestError(payload)


def _capture_public_request(action: Callable[[], object]) -> Mapping[str, object]:
    try:
        action()
    except _CapturedRequestError as request:
        return request.payload
    raise ExecutionError(
        "IBM device request preview did not reach the submission boundary"
    )


def _check_public_request(client, candidate, device, plan, mode, now):
    # Both SDK-free entry points run normally, stopping at the in-memory
    # submission boundary. They can be checked before the probe qualifies a target.
    readonly = replace(client, transport=_ReadOnlyPreview())
    snapshots = {f"{mode}_snapshot": candidate}
    with _bind_qualified_ibm_executor(
        readonly,
        backend=device.backend,
        evaluated_at=now,
        discovered_device=device,
        **snapshots,
    ):
        source = _ibm_probe_source(mode)
        if mode == "static":
            precision = next(
                (
                    fact.value
                    for fact in candidate.facts
                    if fact.name == "precision.effective_dtype"
                ),
                None,
            )
            if precision in ("complex64", "complex128"):
                source = replace(source, dtype=precision)
        target = candidate.target_identity.target_id
        layout = plan.initial_layout if mode == "static" else None
        direct = _capture_public_request(
            lambda: fq.run(source, target=target, target_qubits=layout, shots=_SHOTS)
        )
        portable = _preview_artifact_request(
            source, candidate, device, mode, now, layout
        )
    for payload in (direct, portable):
        if (payload.get("backend"), payload.get("calibration_id")) != (
            device.backend,
            device.calibration_id,
        ):
            raise ExecutionError(
                "IBM public request does not bind to the calibrated probe"
            )
        _verify_probe_job_input(payload.get("params"), plan.qpy, _SHOTS)


def _preview_artifact_request(source, snapshot, device, mode, now, layout):
    bound = ProgramArtifactV2.from_circuit_ir(source, producer="flagquantum.probe")
    settings = dict(
        backend="qasm",
        profile="openqasm-3.0",
        snapshot=snapshot,
        producer="flagquantum.compiler",
        evaluated_at=now,
        coupling_map=CouplingMap(device.qubit_count, sorted(device.cz_edges)),
        initial_layout=layout,
    )
    if mode == "static":
        executable, bundle = compile_circuit_artifact_for_target(
            bound, evidence_version="5.0", **settings
        )
        artifact = read_program_artifact_json(executable.to_json())
        evidence = read_compilation_evidence_bundle_json(bundle.to_json())
        assert isinstance(artifact, ProgramArtifactV3)
        assert isinstance(evidence, CompilationEvidenceBundleV5)
        # Force the same independent source replay as a different process.
        _handoff_state.__dict__.pop("proof", None)
    else:
        compiled = compile_circuit_artifact_for_target(
            bound, evidence_version="feedback-1.0", **settings
        )
        artifact = FeedbackCompilationArtifact.from_json(compiled.to_json())
        evidence = None
    source_artifact = read_program_artifact_json(bound.to_json())
    assert isinstance(source_artifact, ProgramArtifactV2)
    return _capture_public_request(
        lambda: run_ibm_executor_artifact(
            source_artifact,
            artifact,
            target=snapshot.target_identity.target_id,
            shots=_SHOTS,
            evidence=evidence,
        )
    )


def _executor_contract(calibration):
    return {
        "version": _EXECUTOR_VERSION,
        "physical_isa": True,
        "ordered_classified_registers": True,
        "calibration_id": calibration,
    }


def _export_snapshot(client, record, candidate, now):
    if record["instance_sha256"] != sha256(client.service_crn.encode()).hexdigest():
        raise ValueError("The probe journal belongs to another IBM instance")
    backend, calibration = record["backend"], record["calibration_id"]
    device = client.discover(backend=backend, calibration_id=calibration)
    binding = _probe_device_binding(device)
    if (
        binding["backend_version"] != record["backend_version"]
        or binding["calibrated_at"] != record["calibrated_at"]
        or list(device.response_digests[:2]) != record["device_metadata_sha256"][:2]
    ):
        raise CapabilityError(
            "Current IBM calibration metadata does not match the probe journal"
        )
    _check_snapshot_device(candidate, device, now)

    compiled_at = record.get("probe_compiled_at")
    captured = datetime.fromisoformat(compiled_at) if compiled_at is not None else None
    calibrated_layout = record.get("calibrated_layout", False)
    plan = _prepare_ibm_qualification_probe(
        device,
        mode=record["mode"],
        captured=captured,
        calibrated_layout=calibrated_layout,
    )
    qpy_digest = sha256(plan.qpy).hexdigest()
    if (
        record["shots"] != _SHOTS
        or record["widths"] != plan.widths
        or tuple(record["initial_layout"]) != plan.initial_layout
        or tuple(record["readout"]) != plan.readout
        or record["qpy_sha256"] != qpy_digest
        or (captured is not None and record["artifact_id"] != plan.artifact_id)
    ):
        raise ValueError(
            "IBM probe journal does not reproduce the qualified physical circuit"
        )
    rows = client._read_calibrated_job(
        record["job_id"],
        backend=backend,
        calibration=calibration,
        handoff_identity=record["artifact_id"],
        qpy_sha256=qpy_digest,
        shots=_SHOTS,
        widths=plan.widths,
        expected_qpy=plan.qpy,
    )
    verified_digest = _result_digest(rows)
    if (
        verified_digest != record["result_sha256"]
        or not _assess_ibm_probe_rows(plan.archive, rows)[-1]
    ):
        raise ExecutionError("IBM job readback does not match a passing recorded probe")

    # These probes attest transport and readback. Operation capabilities
    # and the snapshot's freshness window come from the supplied snapshot.
    evidence = {
        **binding,
        "mode": record["mode"],
        "job_id": record["job_id"],
        "qpy_sha256": qpy_digest,
        "result_sha256": verified_digest,
        "region": client.region,
        "instance_sha256": record["instance_sha256"],
        "portable_artifact_request_checked": True,
    }
    if calibrated_layout:
        evidence["calibrated_layout"] = True
    extensions = candidate.to_dict()["extensions"]
    extensions[_TARGET_EXTENSION] = {
        **_executor_contract(calibration),
        "probe": evidence,
    }
    qualified = device.compile_snapshot(
        replace(candidate, snapshot_id="", extensions=extensions),
        calibrated_layout=calibrated_layout,
    )
    _check_public_request(client, qualified, device, plan, record["mode"], now)
    return qualified


def _parser():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("check", "submit"):
        action = commands.add_parser(command)
        action.add_argument("--backend", required=True)
        action.add_argument("--calibration-id", required=True)
        action.add_argument("--mode", required=True, choices=("static", "dynamic"))
        action.add_argument("--region", default="us-east", choices=("us-east", "eu-de"))
        action.add_argument("--capabilities", type=Path)
        action.add_argument(
            "--calibrated-layout",
            action="store_true",
            help="Use the device's reported CZ error rates for layout selection.",
        )
        if command == "submit":
            action.add_argument("--journal", type=Path, required=True)
    resume = commands.add_parser("resume")
    resume.add_argument("--journal", type=Path, required=True)
    resume.add_argument("--wait", type=float, default=600)
    snapshot = commands.add_parser("snapshot")
    snapshot.add_argument("--journal", type=Path, required=True)
    snapshot.add_argument("--capabilities", type=Path, required=True)
    snapshot.add_argument("--output", type=Path, required=True)
    snapshot.add_argument("--wait", type=float, default=600)
    return parser


def main(argv=None, *, environment=None, transport=None):
    args = _parser().parse_args(argv)
    environment = os.environ if environment is None else environment
    transport = _IbmTransport() if transport is None else transport
    try:
        if args.command == "snapshot":
            if args.output.exists():
                raise ValueError("The snapshot output already exists")
            record = _read_journal(args.journal)
            _check_completed_probe(record)
            candidate = TargetCapabilitySnapshot.from_dict(
                json.loads(args.capabilities.read_text(encoding="utf-8"))
            )
            client = _client(environment, transport, record["region"], args.wait)
            snapshot = _export_snapshot(
                client, record, candidate, datetime.now(timezone.utc)
            )
            _write_journal(args.output, snapshot.to_dict(), create=True)
            print(
                json.dumps(
                    {"snapshot_id": snapshot.snapshot_id, "mode": record["mode"]},
                    indent=2,
                )
            )
            return 0
        if args.command == "resume":
            record = _read_journal(args.journal)
            if record.get("phase") not in {"submitted", "complete"}:
                raise ValueError("Journal has no confirmed IBM job ID")
            if record["phase"] == "complete":
                if _result_digest(record["classified_rows"]) != record["result_sha256"]:
                    raise ValueError(
                        "The recorded classified rows do not match their digest"
                    )
                passed = record["passed"] is True
            else:
                client = _client(environment, transport, record["region"], args.wait)
                passed = _resume(client, args.journal, record)
        else:
            if args.command == "submit" and args.journal.exists():
                raise ValueError(
                    "Journal already exists. Resume it or use a new path for a different probe."
                )
            client = _client(environment, transport, args.region, 600)
            client, plan, record = _prepare(
                client,
                args.backend,
                args.calibration_id,
                args.mode,
                calibrated_layout=args.calibrated_layout,
            )
            if args.capabilities is not None:
                candidate = TargetCapabilitySnapshot.from_dict(
                    json.loads(args.capabilities.read_text(encoding="utf-8"))
                )
                now = datetime.now(timezone.utc)
                device = client.device
                _check_snapshot_device(candidate, device, now)
                extensions = candidate.to_dict()["extensions"]
                extensions[_TARGET_EXTENSION] = _executor_contract(args.calibration_id)
                preview = device.compile_snapshot(
                    replace(candidate, snapshot_id="", extensions=extensions),
                    calibrated_layout=args.calibrated_layout,
                )
                _check_public_request(client, preview, device, plan, args.mode, now)
                record["public_request_checked"] = True
                record["portable_artifact_request_checked"] = True
            if args.command == "submit":
                record["instance_sha256"] = sha256(
                    client.service_crn.encode()
                ).hexdigest()
                if plan.archive is not None:
                    record["feedback_replay"] = plan.archive.program.to_dict()
                _write_journal(args.journal, record, create=True)
                record["job_id"] = client._submit_calibrated(
                    plan.qpy,
                    backend=args.backend,
                    calibration=args.calibration_id,
                    shots=_SHOTS,
                    handoff_identity=plan.artifact_id,
                )
                record.update(
                    phase="submitted",
                    submitted_at=datetime.now(timezone.utc).isoformat(),
                )
                _write_journal(args.journal, record)
            passed = True
        summary = {
            key: value
            for key, value in record.items()
            if key not in {"feedback_replay", "classified_rows"}
        }
        print(json.dumps(summary, indent=2))
        return 0 if passed else 2
    except HTTPError as error:
        print(f"IBM endpoint returned HTTP {error.code}", file=sys.stderr)
    except (
        CapabilityError,
        CompilationError,
        ExecutionError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        print(str(error), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
