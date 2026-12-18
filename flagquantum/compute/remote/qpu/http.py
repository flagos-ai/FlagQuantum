"""Shared HTTP transport and provider implementation for quantum services."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http.client import HTTPResponse
from typing import Any, Protocol, cast
from typing import get_type_hints as _class_type_hints
from urllib import parse, request
from urllib.error import HTTPError, URLError

from flagquantum.compute.remote.package import (
    CloudBackendProfile,
    DeploymentPackage,
    validate_deployment_package,
)

from .contracts import (
    DeploymentResult,
    ProviderTaskHandle,
    QuantumProvider,
    build_result_metadata,
    build_submission_receipt,
)
from .result_parsing import _extract_counts


class QuantumCloudTransport(Protocol):
    """Small transport protocol used by provider adapters."""

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]: ...

    def get_json(
        self,
        url: str,
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]: ...

    def post_form(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]: ...

    def put_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]: ...


class UrllibTransport:
    """Standard-library JSON/form transport."""

    def _open(self, req: request.Request, *, timeout: float) -> HTTPResponse:
        return cast(HTTPResponse, request.urlopen(req, timeout=timeout))

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]:
        data = json.dumps(dict(payload)).encode("utf-8")
        req = request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", **dict(headers)},
            method="POST",
        )
        with self._open(req, timeout=timeout) as response:
            return cast(Mapping[str, Any], json.loads(response.read().decode("utf-8")))

    def get_json(
        self,
        url: str,
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]:
        req = request.Request(url, headers=dict(headers), method="GET")
        with self._open(req, timeout=timeout) as response:
            return cast(Mapping[str, Any], json.loads(response.read().decode("utf-8")))

    def post_form(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]:
        data = parse.urlencode(dict(payload)).encode("utf-8")
        req = request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                **dict(headers),
            },
            method="POST",
        )
        with self._open(req, timeout=timeout) as response:
            return cast(Mapping[str, Any], json.loads(response.read().decode("utf-8")))

    def put_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout: float,
    ) -> Mapping[str, Any]:
        data = json.dumps(dict(payload)).encode("utf-8")
        req = request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", **dict(headers)},
            method="PUT",
        )
        with self._open(req, timeout=timeout) as response:
            return cast(Mapping[str, Any], json.loads(response.read().decode("utf-8")))


@dataclass(frozen=True)
class ProviderEndpoints:
    """Provider endpoint paths relative to ``base_url``."""

    submit: str = "/jobs"
    status: str = "/jobs/{task_id}/status"
    result: str = "/jobs/{task_id}/result"
    backends: str = "/backends"


@dataclass(frozen=True)
class ProviderCredentials:
    """Provider authentication material."""

    token: str | None = None
    user_id: str | None = None
    extra_headers: Mapping[str, str] = field(default_factory=dict)


class HttpQuantumProvider(QuantumProvider):
    """Provider adapter for OpenQASM-style HTTP quantum-cloud APIs."""

    provider = "http"

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        credentials: ProviderCredentials | None = None,
        endpoints: ProviderEndpoints | None = None,
        transport: QuantumCloudTransport | None = None,
        timeout: float = 30.0,
        default_backend: str = "default",
        default_n_qubits: int = 32,
    ) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.credentials = credentials or ProviderCredentials()
        self.endpoints = endpoints or ProviderEndpoints()
        self.transport = transport or UrllibTransport()
        self.timeout = float(timeout)
        self.default_backend = default_backend
        self.default_n_qubits = int(default_n_qubits)

    def _url(self, path: str, **values: Any) -> str:
        return self.base_url + path.format(**values)

    def _headers(self) -> dict[str, str]:
        headers = dict(self.credentials.extra_headers)
        if self.credentials.token:
            headers.setdefault("Authorization", f"Bearer {self.credentials.token}")
        if self.credentials.user_id:
            headers.setdefault("X-User-Id", self.credentials.user_id)
        return headers

    def list_devices(
        self, n_qubits: int | None = None
    ) -> tuple[CloudBackendProfile, ...]:
        try:
            payload = self.transport.get_json(
                self._url(self.endpoints.backends),
                self._headers(),
                self.timeout,
            )
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            raise RuntimeError(
                f"{self.provider} backend discovery failed: {exc}"
            ) from exc

        if not isinstance(payload, Mapping):
            raise RuntimeError(
                f"{self.provider} backend discovery response must be a JSON object"
            )
        if "backends" in payload:
            rows = payload["backends"]
        elif "data" in payload:
            rows = payload["data"]
        else:
            raise RuntimeError(
                f"{self.provider} backend discovery response is missing a backends list"
            )
        if not isinstance(rows, Sequence) or isinstance(
            rows, (str, bytes, bytearray, memoryview)
        ):
            raise RuntimeError(
                f"{self.provider} backend discovery response backends must be a sequence"
            )
        if not rows:
            raise RuntimeError(
                f"{self.provider} backend discovery returned no backends"
            )

        profiles = []
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise RuntimeError(
                    f"{self.provider} backend discovery row {index} must be an object"
                )
            if "name" in row:
                name = row["name"]
            elif "backend" in row:
                name = row["backend"]
            else:
                name = self.default_backend
            if not isinstance(name, str) or not name.strip():
                raise RuntimeError(
                    f"{self.provider} backend discovery row {index} name must be a non-empty string"
                )

            width_key = next(
                (key for key in ("n_wires", "nqubits", "qubits") if key in row),
                None,
            )
            if width_key is None:
                qubits = n_qubits if n_qubits is not None else self.default_n_qubits
                width_label = "requested width"
            else:
                qubits = row[width_key]
                width_label = width_key
            if type(qubits) is not int or qubits <= 0:
                raise RuntimeError(
                    f"{self.provider} backend {name!r} {width_label} must be a positive integer"
                )

            if "basis_gates" in row:
                raw_gates = row["basis_gates"]
                if (
                    not isinstance(raw_gates, Sequence)
                    or isinstance(raw_gates, (str, bytes, bytearray, memoryview))
                    or any(not isinstance(gate, str) for gate in raw_gates)
                ):
                    raise RuntimeError(
                        f"{self.provider} backend {name!r} basis_gates must be a sequence of strings"
                    )
                basis_gates = tuple(raw_gates)
            else:
                basis_gates = ()

            if "is_simulator" in row:
                is_simulator = row["is_simulator"]
                if type(is_simulator) is not bool:
                    raise RuntimeError(
                        f"{self.provider} backend {name!r} is_simulator must be a boolean"
                    )
            else:
                is_simulator = False

            if n_qubits is not None and qubits < n_qubits:
                continue
            profiles.append(
                CloudBackendProfile(
                    provider=self.provider,
                    name=name,
                    n_qubits=qubits,
                    basis_gates=basis_gates,
                    is_simulator=is_simulator,
                    metadata=dict(row),
                )
            )
        if not profiles:
            raise RuntimeError(
                f"{self.provider} backend discovery returned no backends with at least "
                f"{n_qubits} qubits"
            )
        return tuple(profiles)

    def _submit_payload(self, package: DeploymentPackage) -> dict[str, Any]:
        return {
            "schema": package.metadata.get("deployment_package_schema"),
            "name": package.name,
            "backend": package.backend.name,
            "shots": package.shots,
            "qasm": package.qasm,
            "qasm_version": package.qasm_version,
            "routing_evidence_sha256": package.metadata.get("routing_evidence_sha256"),
            "deployment_artifact_sha256": package.metadata.get(
                "deployment_artifact_sha256"
            ),
            "metadata": dict(package.metadata),
        }

    def submit(self, package: DeploymentPackage) -> ProviderTaskHandle:
        validate_deployment_package(package)
        response = self.transport.post_json(
            self._url(self.endpoints.submit),
            self._submit_payload(package),
            self._headers(),
            self.timeout,
        )
        task_id = response.get("task_id", response.get("job_id", response.get("id")))
        if task_id is None:
            raise RuntimeError(
                f"{self.provider} submit response does not contain a task id."
            )
        return ProviderTaskHandle(
            provider=self.provider,
            task_id=str(task_id),
            backend_name=package.backend.name,
            payload=build_submission_receipt(package, response),
        )

    def query_status(self, handle: ProviderTaskHandle) -> str:
        response = self.transport.get_json(
            self._url(self.endpoints.status, task_id=handle.task_id),
            self._headers(),
            self.timeout,
        )
        return str(response.get("status", response.get("state", "Unknown")))

    def fetch_result(self, handle: ProviderTaskHandle) -> DeploymentResult:
        response = self.transport.get_json(
            self._url(self.endpoints.result, task_id=handle.task_id),
            self._headers(),
            self.timeout,
        )
        counts = _extract_counts(response, provider=self.provider)
        return DeploymentResult(
            handle=handle,
            counts=counts,
            shots=sum(counts.values()),
            metadata=build_result_metadata(handle, response),
        )


__all__ = [
    "HttpQuantumProvider",
    "ProviderCredentials",
    "ProviderEndpoints",
    "QuantumCloudTransport",
    "UrllibTransport",
]


# Resolve field types for public dataclass introspection.
# Dataclass constructor/field contracts stay unchanged; introspection needs no facade import.
for _public_hint_class in (
    ProviderCredentials,
    ProviderEndpoints,
):
    _public_field_hints = _class_type_hints(_public_hint_class, include_extras=True)
    _public_hint_class.__annotations__ = {
        name: _public_field_hints[name] for name in _public_hint_class.__annotations__
    }
del _public_hint_class, _public_field_hints
