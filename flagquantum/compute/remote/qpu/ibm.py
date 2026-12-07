"""Connect qualified IBM Executor targets to the ordinary FlagQuantum facade."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPResponse
from typing import Literal, cast
from urllib.request import HTTPRedirectHandler, Request, build_opener

from flagquantum.core.target_capabilities import TargetCapabilitySnapshot

from .http import QuantumCloudTransport, UrllibTransport

__all__ = ("ibm_executor_target",)


class _RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


class _IbmTransport(UrllibTransport):
    def __init__(self) -> None:
        self._opener = build_opener(_RejectRedirect())

    def _open(self, req: Request, *, timeout: float) -> HTTPResponse:
        return cast(HTTPResponse, self._opener.open(req, timeout=timeout))


@contextmanager
def ibm_executor_target(
    backend: str,
    *,
    token: str,
    service_crn: str,
    static_snapshot: TargetCapabilitySnapshot | None = None,
    dynamic_snapshot: TargetCapabilitySnapshot | None = None,
    region: Literal["us-east", "eu-de"] = "us-east",
    transport: QuantumCloudTransport | None = None,
) -> Iterator[str]:
    """Bind a calibrated IBM target and yield the target name for compile and run.

    Supply the capability snapshots issued for the execution modes you need.
    They must describe the same selected calibration. Entering the context
    checks the current device against those snapshots through read-only
    discovery. Call `fq.run` inside the context to submit an execution.
    `token` is an IBM IAM access token for the service instance identified by
    `service_crn`. A custom transport handles both discovery and execution.
    """
    from ._ibm_executor import (
        _PROVIDER,
        _bind_qualified_ibm_executor,
        _IbmExecutorClient,
    )

    client = _IbmExecutorClient(
        _IbmTransport() if transport is None else transport,
        token,
        service_crn,
        region=region,
    )
    with _bind_qualified_ibm_executor(
        client,
        backend=backend,
        static_snapshot=static_snapshot,
        dynamic_snapshot=dynamic_snapshot,
    ) as device:
        yield f"{_PROVIDER}:{device.backend}"
