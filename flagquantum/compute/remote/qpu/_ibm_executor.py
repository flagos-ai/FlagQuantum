"""Private IBM Executor v2 transport for independently verified physical programs."""

from __future__ import annotations

import json
import re
from base64 import b64decode, b64encode
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from hashlib import sha256
from itertools import chain
from math import isfinite
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlencode
from zlib import compress, decompressobj
from zlib import error as zlib_error

from flagquantum.compiler.formats._measurement_readback import (
    _preserve_measurement_readback,
)
from flagquantum.compiler.formats._provider_qpy import _physical_provider_qpy
from flagquantum.core.target_capabilities import TargetCapabilitySnapshot
from flagquantum.errors import CapabilityError, ExecutionError

from .http import QuantumCloudTransport

if TYPE_CHECKING:
    from flagquantum.compiler.formats._measurement_readback import _MeasurementReadback
    from flagquantum.compute.remote.package import CloudBackendProfile
    from flagquantum.compute.remote.validation import ArtifactDeploymentDryRun
    from flagquantum.core._artifacts import (
        CircuitArtifactBindingResult,
        ProgramArtifactV2,
    )
    from flagquantum.core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
    from flagquantum.core.ir import CircuitIR
    from flagquantum.runtime.dynamic.projected_deployment import (
        _ProjectedDeploymentPackage,
    )
    from flagquantum.runtime.results import ExecutionResult

_PROVIDER = "ibm-quantum"
_EXECUTOR_VERSION = "v2.0"
_API_VERSION = "2026-04-15"
_TARGET_EXTENSION = "org.flagquantum.ibm-executor-v2"
_HERON_BASIS = ("rz", "sx", "x", "cz")
_REGION_URLS = {
    "us-east": "https://quantum.cloud.ibm.com/api/v1",
    "eu-de": "https://eu-de.quantum.cloud.ibm.com/api/v1",
}
_JOB_ID = re.compile(r"[A-Za-z0-9_-]+")


def _operational(parameters: object) -> bool:
    if not isinstance(parameters, list) or any(
        not isinstance(item, Mapping) for item in parameters
    ):
        raise CapabilityError("IBM device returned malformed calibration parameters")
    values = [
        item.get("value") for item in parameters if item.get("name") == "operational"
    ]
    if len(values) > 1 or (values and values[0] not in (0, 1)):
        raise CapabilityError(
            "IBM device returned an invalid operational calibration flag"
        )
    return not values or bool(values[0])


@dataclass(frozen=True)
class _IbmDeviceBinding:
    backend: str
    calibration_id: str
    backend_version: str
    calibrated_at: datetime
    qubit_count: int
    max_shots: int
    instructions: frozenset[str]
    unavailable_qubits: frozenset[int]
    cz_edges: frozenset[tuple[int, int]]
    response_digests: tuple[str, str, str]
    cz_link_errors: tuple[tuple[int, int, float], ...] = ()

    def compile_snapshot(
        self,
        snapshot: TargetCapabilitySnapshot,
        *,
        calibrated_layout: bool | None = None,
    ) -> TargetCapabilitySnapshot:
        from flagquantum.compiler.artifacts.upstream_static_compilation import (
            _CZ_LINK_ERRORS,
            _UNAVAILABLE_WIRES,
        )

        updates: dict[str, tuple[int, ...] | tuple[tuple[int, int, float], ...]] = {}
        unavailable = tuple(sorted(self.unavailable_qubits))
        recorded = snapshot.extensions.get(_UNAVAILABLE_WIRES)
        if recorded is not None and recorded != unavailable:
            raise CapabilityError(
                "IBM unavailable physical slots differ from the qualified target evidence"
            )
        if recorded is None and unavailable:
            updates[_UNAVAILABLE_WIRES] = unavailable

        if _CZ_LINK_ERRORS in snapshot.extensions:
            if calibrated_layout is False:
                raise CapabilityError("The IBM probe did not use a calibrated layout")
            if (
                not self.cz_link_errors
                or snapshot.extensions[_CZ_LINK_ERRORS] != self.cz_link_errors
            ):
                raise CapabilityError(
                    "IBM CZ link errors differ from the qualified target evidence"
                )
        elif calibrated_layout:
            if not self.cz_link_errors:
                raise CapabilityError(
                    "IBM device has no complete operational CZ link calibration"
                )
            updates[_CZ_LINK_ERRORS] = self.cz_link_errors

        if updates:
            return replace(
                snapshot,
                snapshot_id="",
                extensions={**snapshot.to_dict()["extensions"], **updates},
            )
        return snapshot

    @classmethod
    def from_responses(
        cls,
        backend: str,
        calibration_id: str,
        *,
        configuration: Mapping[str, Any],
        properties: Mapping[str, Any],
        status: Mapping[str, Any],
    ) -> _IbmDeviceBinding:
        version = configuration.get("backend_version")
        width = configuration.get("n_qubits")
        max_shots = configuration.get("max_shots")
        if (
            configuration.get("backend_name") != backend
            or configuration.get("simulator") is not False
            or not isinstance(version, str)
            or not version
            or properties.get("backend_version") != version
            or properties.get("backend_name", backend) != backend
            or status.get("backend_version", version) != version
            or status.get("state") is not True
            or type(width) is not int
            or width <= 0
            or type(max_shots) is not int
            or max_shots <= 0
            or any(
                reply.get("calibration_id", calibration_id) != calibration_id
                for reply in (configuration, properties)
            )
        ):
            raise CapabilityError(
                "IBM device is unavailable or its configuration and calibration disagree"
            )
        try:
            timestamp = properties["last_update_date"]
            if isinstance(timestamp, str) and timestamp.endswith("Z"):
                timestamp = timestamp[:-1] + "+00:00"
            calibrated_at = datetime.fromisoformat(timestamp)
        except (KeyError, ValueError, TypeError) as error:
            raise CapabilityError(
                "IBM device returned no valid calibration timestamp"
            ) from error
        if calibrated_at.utcoffset() is None:
            raise CapabilityError(
                "IBM device calibration timestamp is missing its timezone"
            )

        basis = configuration.get("basis_gates")
        supported = configuration.get("supported_instructions")
        if (
            not isinstance(basis, list)
            or not isinstance(supported, list)
            or any(
                not isinstance(name, str)
                for names in (basis, supported)
                for name in names
            )
        ):
            raise CapabilityError(
                "IBM device returned invalid instruction capabilities"
            )
        instructions = frozenset(basis) | frozenset(supported)
        if not set(_HERON_BASIS) <= set(basis) or "measure" not in instructions:
            raise CapabilityError(
                "IBM device does not advertise the native Heron gate set"
            )

        def edge(wires: object) -> tuple[int, int]:
            if (
                not isinstance(wires, list)
                or len(wires) != 2
                or any(type(wire) is not int or not 0 <= wire < width for wire in wires)
                or wires[0] == wires[1]
            ):
                raise CapabilityError("IBM device returned an invalid coupling edge")
            return min(wires), max(wires)

        couplings = configuration.get("coupling_map")
        qubits, gates = properties.get("qubits"), properties.get("gates")
        if (
            not isinstance(couplings, list)
            or not isinstance(qubits, list)
            or len(qubits) != width
            or not isinstance(gates, list)
            or any(not isinstance(gate, Mapping) for gate in gates)
        ):
            raise CapabilityError(
                "IBM device returned malformed coupling or calibration data"
            )
        unavailable = frozenset(
            index for index, params in enumerate(qubits) if not _operational(params)
        )
        enabled: set[tuple[int, int]] = set()
        disabled: set[tuple[int, int]] = set()
        errors: dict[tuple[int, int], set[float | None]] = {}
        for gate in gates:
            if gate.get("gate") != "cz":
                continue
            link = edge(gate.get("qubits"))
            params = gate.get("parameters")
            if not _operational(params):
                disabled.add(link)
                continue
            enabled.add(link)
            values = [
                item.get("value") for item in params if item.get("name") == "gate_error"
            ]
            value = values[0] if len(values) == 1 else None
            probability = (
                float(value)
                if (type(value) is int or type(value) is float) and 0 <= value <= 1
                else None
            )
            errors.setdefault(link, set()).add(probability)
        calibrated_edges = (set(map(edge, couplings)) & enabled) - disabled
        cz_edges = frozenset(
            link for link in calibrated_edges if unavailable.isdisjoint(link)
        )
        if not cz_edges:
            raise CapabilityError(
                "IBM device returned no operational calibrated CZ edges"
            )
        rates: list[tuple[int, int, float]] = []
        for left, right in sorted(cz_edges):
            edge_errors = errors[left, right]
            if len(edge_errors) != 1 or None in edge_errors:
                rates = []
                break
            rate = next(iter(edge_errors))
            assert rate is not None
            rates.append((left, right, rate))
        configuration_digest, properties_digest, status_digest = (
            sha256(
                json.dumps(reply, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            for reply in (configuration, properties, status)
        )
        return cls(
            backend,
            calibration_id,
            version,
            calibrated_at,
            width,
            max_shots,
            instructions,
            unavailable,
            cz_edges,
            (configuration_digest, properties_digest, status_digest),
            tuple(rates),
        )

    def check_program(
        self,
        program: CircuitIR,
        *,
        readout: tuple[int, ...],
        shots: int,
        inline_stores: bool = False,
    ) -> None:
        if program.n_wires != self.qubit_count or shots > self.max_shots:
            raise CapabilityError(
                "IBM program width or shot count does not match the device binding"
            )
        for wire in chain(readout, (wire for gate in program for wire in gate.wires)):
            if not 0 <= wire < self.qubit_count or wire in self.unavailable_qubits:
                raise CapabilityError("IBM program uses an unavailable physical qubit")
        for gate in program:
            if gate.name == "classical_xor" and inline_stores:
                continue
            opcode = "store" if gate.name == "classical_xor" else gate.name
            if opcode not in self.instructions:
                raise CapabilityError(f"IBM device does not advertise {opcode}")
            if {
                "conditions",
                "condition_clauses",
            } & gate.metadata.keys() and "if_else" not in self.instructions:
                raise CapabilityError("IBM device does not advertise if_else")
            if opcode == "cz" and tuple(sorted(gate.wires)) not in self.cz_edges:
                raise CapabilityError(
                    "IBM program uses an unavailable calibrated CZ edge"
                )


def _calibration(snapshot: TargetCapabilitySnapshot, backend: str) -> str:
    identity = snapshot.target_identity
    contract = snapshot.extensions.get(_TARGET_EXTENSION)
    if (
        identity.provider != _PROVIDER
        or identity.target_id != f"{_PROVIDER}:{backend}"
        or not isinstance(contract, Mapping)
        or contract.get("version") != _EXECUTOR_VERSION
        or contract.get("physical_isa") is not True
        or contract.get("ordered_classified_registers") is not True
    ):
        raise CapabilityError(
            "IBM Executor target has no qualified physical execution contract"
        )
    calibration = contract.get("calibration_id")
    if (
        not isinstance(calibration, str)
        or not calibration
        or calibration != calibration.strip()
    ):
        raise CapabilityError("IBM Executor target has no calibrated device binding")
    return calibration


def _compressed_bytes(data: bytes) -> str:
    return b64encode(compress(data)).decode("ascii")


def _build_request(
    qpy: bytes,
    *,
    backend: str,
    calibration: str,
    shots: int,
    handoff_identity: str,
) -> dict[str, Any]:
    if not qpy.startswith(b"QISKIT\x11") or qpy[10:18] != b"\0" * 7 + b"\x01":
        raise ExecutionError("IBM Executor needs one QPY v17 physical circuit")
    if type(shots) is not int or shots <= 0:
        raise ValueError("IBM Executor requires a positive integer shot count")
    return {
        "program_id": "executor",
        "backend": backend,
        "calibration_id": calibration,
        "params": {
            "schema_version": _EXECUTOR_VERSION,
            "options": {"init_qubits": True},
            "quantum_program": {
                "circuits": {
                    "b64_data": _compressed_bytes(qpy),
                    "qpy_version": 17,
                    "num_programs": 1,
                },
                "items": [
                    {
                        "item_type": "circuit",
                        "circuit_arguments": {
                            "data": _compressed_bytes(b""),
                            "shape": [0],
                            "dtype": "f64",
                        },
                        "shape": [],
                        "chunk_size": "auto",
                    }
                ],
                "shots": shots,
                "meas_level": "classified",
                "passthrough_data": {
                    "flagquantum_handoff": handoff_identity,
                    "flagquantum_qpy_sha256": sha256(qpy).hexdigest(),
                },
            },
        },
    }


def _classified_rows(
    tensor: object, *, shots: int, width: int
) -> tuple[tuple[int, ...], ...]:
    shape = tensor.get("shape") if isinstance(tensor, Mapping) else None
    if (
        not isinstance(tensor, Mapping)
        or tensor.get("dtype") != "bool"
        or not isinstance(shape, list)
        or any(type(size) is not int for size in shape)
        or shape != [shots, width]
        or width <= 0
    ):
        raise ExecutionError("IBM Executor returned a mismatched classified register")
    encoded = tensor.get("data")
    if not isinstance(encoded, str):
        raise ExecutionError("IBM Executor returned no classified register bytes")
    bit_count = shots * width
    byte_count = (bit_count + 7) // 8
    # A normal zlib stream for this fixed-size tensor cannot require this headroom.
    if len(encoded) > 2 * byte_count + 256:
        raise ExecutionError(
            "IBM Executor classified register payload exceeds its bounds"
        )
    try:
        decoder = decompressobj()
        binary = decoder.decompress(b64decode(encoded, validate=True), byte_count + 1)
    except (ValueError, zlib_error) as error:
        raise ExecutionError(
            "IBM Executor returned invalid classified register bytes"
        ) from error
    if (
        len(binary) != byte_count
        or not decoder.eof
        or decoder.unused_data
        or decoder.unconsumed_tail
        or (bit_count % 8 and binary[-1] >> (bit_count % 8))
    ):
        raise ExecutionError(
            "IBM Executor classified register has invalid length or padding"
        )
    # The vendor packs the entire C-ordered tensor, even for rows narrower than a byte.
    return tuple(
        tuple(
            (binary[bit // 8] >> (bit % 8)) & 1 for bit in range(start, start + width)
        )
        for start in range(0, bit_count, width)
    )


def _result_registers(
    payload: Mapping[str, Any],
    passthrough: Mapping[str, str],
    *,
    shots: int,
    widths: Mapping[str, int],
) -> dict[str, tuple[tuple[int, ...], ...]]:
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_version") != _EXECUTOR_VERSION
        or payload.get("passthrough_data") != passthrough
    ):
        raise ExecutionError(
            "IBM Executor result does not bind to the submitted physical circuit"
        )
    items = payload.get("data")
    if (
        not isinstance(items, list)
        or len(items) != 1
        or not isinstance(items[0], Mapping)
    ):
        raise ExecutionError("IBM Executor expected exactly one circuit result")
    registers = items[0].get("results")
    if not isinstance(registers, Mapping) or registers.keys() != widths.keys():
        raise ExecutionError("IBM Executor returned different register names")
    return {
        name: _classified_rows(registers[name], shots=shots, width=width)
        for name, width in widths.items()
    }


@dataclass(frozen=True)
class _IbmExecutorClient:
    transport: QuantumCloudTransport
    token: str = field(repr=False)
    service_crn: str = field(repr=False)
    region: Literal["us-east", "eu-de"] = "us-east"
    request_timeout: float = 30.0
    result_timeout: float = 600.0
    poll_interval: float = 1.0
    device: _IbmDeviceBinding | None = None

    def __post_init__(self) -> None:
        if self.region not in _REGION_URLS:
            raise ValueError("unsupported IBM Executor region")
        if (
            not isinstance(self.token, str)
            or not isinstance(self.service_crn, str)
            or not self.token
            or not self.service_crn
            or any(char in self.token + self.service_crn for char in "\r\n")
        ):
            raise ValueError("invalid IBM Executor credentials")
        if not all(
            isfinite(value) and value > 0
            for value in (
                self.request_timeout,
                self.result_timeout,
                self.poll_interval,
            )
        ):
            raise ValueError(
                "IBM Executor timeouts and poll interval must be finite and positive"
            )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Service-CRN": self.service_crn,
            "IBM-API-Version": _API_VERSION,
            "Accept": "application/json",
        }

    def discover(self, *, backend: str, calibration_id: str) -> _IbmDeviceBinding:
        """Read metadata for an explicitly selected calibration without submitting jobs."""
        if re.fullmatch(r"ibm_[a-z0-9_]+", backend) is None:
            raise ValueError("invalid IBM backend name")
        if not calibration_id or calibration_id != calibration_id.strip():
            raise ValueError("IBM device discovery requires an explicit calibration ID")
        base = f"{_REGION_URLS[self.region]}/backends/{backend}"
        query = urlencode({"calibration_id": calibration_id})
        headers = self._headers()
        configuration = self.transport.get_json(
            f"{base}/configuration?{query}", headers, self.request_timeout
        )
        properties = self.transport.get_json(
            f"{base}/properties?{query}", headers, self.request_timeout
        )
        status = self.transport.get_json(
            f"{base}/status", headers, self.request_timeout
        )
        if any(
            not isinstance(reply, Mapping)
            for reply in (configuration, properties, status)
        ):
            raise CapabilityError("IBM device returned non-object metadata")
        return _IbmDeviceBinding.from_responses(
            backend,
            calibration_id,
            configuration=configuration,
            properties=properties,
            status=status,
        )

    def execute(
        self,
        qpy: bytes,
        *,
        snapshot: TargetCapabilitySnapshot,
        backend: str,
        shots: int,
        handoff_identity: str,
        widths: Mapping[str, int],
    ) -> tuple[str, dict[str, tuple[tuple[int, ...], ...]]]:
        calibration = _calibration(snapshot, backend)
        return self._execute_calibrated(
            qpy,
            backend=backend,
            calibration=calibration,
            shots=shots,
            handoff_identity=handoff_identity,
            widths=widths,
        )

    def _execute_calibrated(
        self,
        qpy: bytes,
        *,
        backend: str,
        calibration: str,
        shots: int,
        handoff_identity: str,
        widths: Mapping[str, int],
    ) -> tuple[str, dict[str, tuple[tuple[int, ...], ...]]]:
        job_id = self._submit_calibrated(
            qpy,
            backend=backend,
            calibration=calibration,
            shots=shots,
            handoff_identity=handoff_identity,
        )
        return job_id, self._read_calibrated_job(
            job_id,
            backend=backend,
            calibration=calibration,
            shots=shots,
            handoff_identity=handoff_identity,
            qpy_sha256=sha256(qpy).hexdigest(),
            widths=widths,
        )

    def _submit_calibrated(
        self,
        qpy: bytes,
        *,
        backend: str,
        calibration: str,
        shots: int,
        handoff_identity: str,
    ) -> str:
        if self.device is not None and (backend, calibration) != (
            self.device.backend,
            self.device.calibration_id,
        ):
            raise CapabilityError(
                "IBM submission does not match the discovered device calibration"
            )
        payload = _build_request(
            qpy,
            backend=backend,
            calibration=calibration,
            shots=shots,
            handoff_identity=handoff_identity,
        )
        headers = self._headers()
        endpoint = f"{_REGION_URLS[self.region]}/jobs"
        # No automatic POST retry: an observed error can follow task creation.
        try:
            reply = self.transport.post_json(
                endpoint, payload, headers, self.request_timeout
            )
        except (OSError, ValueError) as error:
            raise ExecutionError(
                "IBM Executor submission outcome is unknown"
            ) from error
        job_id = reply.get("id") if isinstance(reply, Mapping) else None
        if not isinstance(job_id, str) or _JOB_ID.fullmatch(job_id) is None:
            raise ExecutionError(
                "IBM Executor submission returned no valid job identity"
            )
        return job_id

    def _read_calibrated_job(
        self,
        job_id: str,
        *,
        backend: str,
        calibration: str,
        shots: int,
        handoff_identity: str,
        qpy_sha256: str,
        widths: Mapping[str, int],
        expected_qpy: bytes | None = None,
    ) -> dict[str, tuple[tuple[int, ...], ...]]:
        if not isinstance(job_id, str) or _JOB_ID.fullmatch(job_id) is None:
            raise ValueError("invalid IBM Executor job identity")
        job_url = f"{_REGION_URLS[self.region]}/jobs/{job_id}"
        headers = self._headers()
        exclude_params = "true" if expected_qpy is None else "false"
        deadline = monotonic() + self.result_timeout
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ExecutionError(
                    f"IBM Executor job {job_id} did not complete before timeout"
                )
            job = self.transport.get_json(
                f"{job_url}?exclude_params={exclude_params}",
                headers,
                min(self.request_timeout, remaining),
            )
            execution = job.get("program") if isinstance(job, Mapping) else None
            if (
                not isinstance(job, Mapping)
                or job.get("id") != job_id
                or job.get("backend") != backend
                or not isinstance(execution, Mapping)
                or execution.get("id") != "executor"
            ):
                raise ExecutionError(
                    "IBM Executor job identifies a different submission, backend, or program"
                )
            state = job.get("state")
            status = state.get("status") if isinstance(state, Mapping) else None
            if status == "Completed":
                break
            if status not in {"Queued", "Running"}:
                raise ExecutionError(
                    f"IBM Executor job {job_id} did not complete successfully"
                )
            sleep(min(self.poll_interval, max(0.0, deadline - monotonic())))
        if job.get("calibration_id") != calibration:
            raise ExecutionError(
                "IBM Executor job calibration does not match the selected device"
            )
        if expected_qpy is not None:
            _verify_probe_job_input(job.get("params"), expected_qpy, shots)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise ExecutionError(
                f"IBM Executor job {job_id} result was not fetched before timeout"
            )
        raw = self.transport.get_json(
            f"{job_url}/results", headers, min(self.request_timeout, remaining)
        )
        passthrough = {
            "flagquantum_handoff": handoff_identity,
            "flagquantum_qpy_sha256": qpy_sha256,
        }
        return _result_registers(raw, passthrough, shots=shots, widths=widths)


def _verify_probe_job_input(params: object, qpy: bytes, shots: int) -> None:
    """Check the retained job input independently of its passthrough values."""
    if not isinstance(params, Mapping):
        raise ExecutionError("IBM probe job has no retained input")
    program = params.get("quantum_program")
    options = params.get("options")
    if (
        not isinstance(program, Mapping)
        or not isinstance(options, Mapping)
        or options.get("init_qubits") is not True
        or program.get("shots") != shots
    ):
        raise ExecutionError(
            "IBM probe job input has a different shot or initialization contract"
        )
    circuits = program.get("circuits")
    if (
        not isinstance(circuits, Mapping)
        or circuits.get("qpy_version") != 17
        or circuits.get("num_programs") != 1
    ):
        raise ExecutionError("IBM probe job has no single QPY v17 circuit")
    payload = circuits.get("b64_data")
    if not isinstance(payload, str) or len(payload) > 2 * len(qpy) + 128:
        raise ExecutionError("IBM probe job input has invalid QPY data")
    try:
        stream = decompressobj()
        actual = stream.decompress(b64decode(payload, validate=True), len(qpy) + 1)
    except (ValueError, zlib_error) as error:
        raise ExecutionError("IBM probe job input has invalid QPY data") from error
    if actual != qpy or not stream.eof or stream.unused_data:
        raise ExecutionError("IBM probe job input does not match the qualified QPY")


def _physical_feedback_request(
    program: CircuitIR,
    readout: tuple[int, ...],
    device: _IbmDeviceBinding | None,
    shots: int,
) -> tuple[bytes, _MeasurementReadback, dict[str, int]]:
    program, archive = _preserve_measurement_readback(program)
    feedback_width = archive.classical_width + len(archive.measurement_slots)
    inline_stores = device is not None and "store" not in device.instructions
    if device is not None:
        device.check_program(
            program, readout=readout, shots=shots, inline_stores=inline_stores
        )
    try:
        qpy = _physical_provider_qpy(
            program,
            classical_width=feedback_width,
            result_slots=readout,
            inline_stores=inline_stores,
        )
    except ValueError as error:
        raise CapabilityError(
            f"IBM dynamic program cannot be encoded for the device: {error}"
        ) from error
    widths = {"out": len(readout)}
    if feedback_width:
        widths["c"] = feedback_width
    return qpy, archive, widths


@dataclass(frozen=True)
class _IbmExecutorDynamicAdapter:
    client: _IbmExecutorClient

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
        _calibration(snapshot, profile.name)
        # This text came from the compiler's strict device seal. The adapter will
        # independently verify and encode its instructions before sending bytes.
        c_width = 0
        for line in program.splitlines()[3:5]:
            match = re.fullmatch(r"bit\[([0-9]+)\] c;", line)
            if match is not None:
                c_width = int(match[1])
                break
        return {
            "target": snapshot.target_identity.target_id,
            "snapshot_id": snapshot.snapshot_id,
            "receipt_identity": receipt_identity,
            "provider_legality": "accepted",
            "blockers": [],
            "program_sha256": sha256(program.encode()).hexdigest(),
            "shots": shots,
            "physical_mapping_binding": "provider_precompiled_program",
            "result_layout": {
                "bit_order": "ascending_register_index",
                "out_width": logical_width,
                "c_width": c_width,
            },
        }

    def run_attested(
        self,
        package: _ProjectedDeploymentPackage,
        *,
        expected_producer_identity: str,
    ) -> ExecutionResult:
        verified = package._read_for_adapter(
            self, expected_producer_identity=expected_producer_identity
        )
        readout = tuple(json.loads(verified.artifact.receipt)["final_layout"])
        qpy, archive, widths = _physical_feedback_request(
            verified.admission.program,
            readout,
            self.client.device,
            verified.shots,
        )
        job_id, registers = self.client.execute(
            qpy,
            snapshot=package._target.snapshot,
            backend=package.backend.name,
            shots=verified.shots,
            handoff_identity=verified.identity,
            widths=widths,
        )
        classical = registers.get("c", ((),) * verified.shots)
        paired_rows = [
            {
                "out": "".join(map(str, out)),
                "c": "".join(str(max(bit, 0)) for bit in archive.restore(feedback)),
            }
            for out, feedback in zip(registers["out"], classical, strict=True)
        ]
        return verified.decode_result(
            {
                "job_id": job_id,
                "package_identity": verified.identity,
                "rows": paired_rows,
            },
            expected_job_id=job_id,
        )


@dataclass(frozen=True)
class _IbmExecutorStaticAdapter:
    client: _IbmExecutorClient
    snapshot: TargetCapabilitySnapshot
    evaluated_at: datetime | None = None

    def run_admitted(
        self,
        request: ArtifactDeploymentDryRun,
        *,
        source: ProgramArtifactV2 | CircuitArtifactBindingResult,
        evidence: CompilationEvidenceBundleV5,
        name: str | None,
        expected_producer_identity: str,
    ) -> ExecutionResult:
        import torch

        from flagquantum.compute.remote.validation import (
            _prepare_attested_projected_deployment,
        )
        from flagquantum.core._artifacts import (
            ProgramArtifactV3,
            read_program_artifact_json,
        )
        from flagquantum.core._compilation_evidence import (
            read_compilation_evidence_bundle_json,
        )
        from flagquantum.runtime.results import ExecutionResult

        artifact = read_program_artifact_json(request.artifact.to_json())
        independent_evidence = read_compilation_evidence_bundle_json(evidence.to_json())
        if not isinstance(artifact, ProgramArtifactV3) or not isinstance(
            independent_evidence, type(evidence)
        ):
            raise ExecutionError(
                "IBM Executor requires verified V5 static deployment evidence"
            )
        verified, replay = _prepare_attested_projected_deployment(
            artifact,
            snapshot=self.snapshot,
            source=source,
            compilation_evidence=independent_evidence,
            provider=request.provider,
            target_id=request.target_id,
            shots=request.shots,
            expected_producer_identity=expected_producer_identity,
            evaluated_at=self.evaluated_at,
        )
        if self.client.device is not None:
            self.client.device.check_program(
                replay.legalization.program,
                readout=replay.final_layout,
                shots=verified.shots,
            )
        qpy = _physical_provider_qpy(
            replay.legalization.program,
            classical_width=0,
            result_slots=replay.final_layout,
        )
        job_id, registers = self.client.execute(
            qpy,
            snapshot=self.snapshot,
            backend=verified.target_id.partition(":")[2],
            shots=verified.shots,
            handoff_identity=verified.artifact_identity,
            widths={"out": verified.logical_result_width},
        )
        return ExecutionResult(
            samples=torch.tensor(registers["out"], dtype=torch.int64),
            provenance={
                "provider_job_id": job_id,
                "target_snapshot_id": verified.snapshot_id,
            },
            runtime={"mode": "provider_terminal_measurement", "shots": verified.shots},
        )


def _probe_device_binding(device: _IbmDeviceBinding) -> dict[str, str]:
    configuration, properties, _ = device.response_digests
    return {
        "backend_version": device.backend_version,
        "calibrated_at": device.calibrated_at.isoformat(),
        "configuration_sha256": configuration,
        "properties_sha256": properties,
    }


@contextmanager
def _bind_qualified_ibm_executor(
    client: _IbmExecutorClient,
    *,
    backend: str,
    static_snapshot: TargetCapabilitySnapshot | None = None,
    dynamic_snapshot: TargetCapabilitySnapshot | None = None,
    evaluated_at: datetime | None = None,
    discovered_device: _IbmDeviceBinding | None = None,
) -> Iterator[_IbmDeviceBinding]:
    """Bind the current calibration's physical topology to the stable execution facade."""
    from flagquantum.compiler.artifacts.projected_handoff import PROJECTED_TOPOLOGY
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _CZ_LINK_ERRORS,
        _upstream_target_basis,
    )
    from flagquantum.compiler.topology.coupling import CouplingMap
    from flagquantum.compute.remote.package import CloudBackendProfile
    from flagquantum.core.target_capabilities import (
        RequirementSet,
        match_target_capabilities,
    )
    from flagquantum.runtime.dynamic.projected_deployment import _ProjectedDynamicTarget
    from flagquantum.runtime.dynamic.projected_execution import (
        _bind_qualified_projected_target,
    )
    from flagquantum.runtime.projected_static_execution import (
        _bind_qualified_projected_static_target,
        _ProjectedStaticTarget,
    )

    snapshots = tuple(
        item for item in (static_snapshot, dynamic_snapshot) if item is not None
    )
    if not snapshots:
        raise CapabilityError("IBM Executor requires qualified target evidence")
    calibrations = {_calibration(snapshot, backend) for snapshot in snapshots}
    if len(calibrations) != 1:
        raise CapabilityError(
            "IBM execution modes must bind the same device calibration"
        )
    qualified_probes = []
    for mode, snapshot in (("static", static_snapshot), ("dynamic", dynamic_snapshot)):
        if snapshot is None:
            continue
        contract = snapshot.extensions[_TARGET_EXTENSION]
        if isinstance(contract, Mapping) and "probe" in contract:
            probe = contract["probe"]
            if (
                not isinstance(probe, Mapping)
                or probe.get("mode") != mode
                or probe.get("region") != client.region
                or probe.get("instance_sha256")
                != sha256(client.service_crn.encode()).hexdigest()
            ):
                raise CapabilityError(
                    "IBM probe does not match the execution mode or service instance"
                )
            if probe.get("calibrated_layout", False) is not (
                _CZ_LINK_ERRORS in snapshot.extensions
            ):
                raise CapabilityError(
                    "IBM probe does not match the snapshot layout calibration"
                )
            qualified_probes.append(probe)
        if not match_target_capabilities(
            RequirementSet(requirements=()),
            snapshot,
            evaluated_at=evaluated_at,
        ).executable:
            raise CapabilityError(
                "IBM Executor qualified target evidence is not current"
            )

    calibration = next(iter(calibrations))
    device = (
        client.discover(backend=backend, calibration_id=calibration)
        if discovered_device is None
        else discovered_device
    )
    if (device.backend, device.calibration_id) != (backend, calibration):
        raise CapabilityError("IBM discovery does not match the qualified target")
    expected = _probe_device_binding(device)
    if any(
        probe.get(key) != value
        for probe in qualified_probes
        for key, value in expected.items()
    ):
        raise CapabilityError(
            "IBM probe does not match the discovered calibration metadata"
        )
    coupling = CouplingMap(device.qubit_count, sorted(device.cz_edges))
    for snapshot in snapshots:
        if snapshot.extensions.get(PROJECTED_TOPOLOGY) != coupling.topology_identity:
            raise CapabilityError(
                "IBM device topology differs from the qualified target evidence"
            )
        if _upstream_target_basis(snapshot, coupling, evaluated_at) != _HERON_BASIS:
            raise CapabilityError(
                "IBM device basis differs from the qualified target evidence"
            )
    if dynamic_snapshot is not None and "if_else" not in device.instructions:
        raise CapabilityError("IBM device does not advertise if_else")

    client = replace(client, device=device)
    static_target = None
    if static_snapshot is not None:
        static_snapshot = device.compile_snapshot(static_snapshot)
        adapter = _IbmExecutorStaticAdapter(client, static_snapshot, evaluated_at)
        static_target = _ProjectedStaticTarget(
            static_snapshot, coupling, adapter, evaluated_at
        )
    dynamic_target = None
    if dynamic_snapshot is not None:
        dynamic_snapshot = device.compile_snapshot(dynamic_snapshot)
        profile = CloudBackendProfile(
            provider=_PROVIDER,
            name=backend,
            n_qubits=device.qubit_count,
            basis_gates=_HERON_BASIS,
            coupling_map=coupling,
            supports_dynamic_circuits=True,
            dynamic_dialect="openqasm3",
        )
        dynamic_target = _ProjectedDynamicTarget(
            profile, dynamic_snapshot, _IbmExecutorDynamicAdapter(client), evaluated_at
        )
    with ExitStack() as stack:
        stack.enter_context(_bind_qualified_projected_static_target(static_target))
        stack.enter_context(_bind_qualified_projected_target(dynamic_target))
        yield device
