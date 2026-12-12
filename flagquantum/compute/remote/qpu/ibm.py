"""Connect qualified IBM Executor targets to the ordinary FlagQuantum facade."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPResponse
from typing import TYPE_CHECKING, Literal, cast
from urllib.request import HTTPRedirectHandler, Request, build_opener

from flagquantum.core.target_capabilities import TargetCapabilitySnapshot

from .http import QuantumCloudTransport, UrllibTransport

if TYPE_CHECKING:
    from flagquantum.compiler.artifacts.projected_feedback_handoff import (
        FeedbackCompilationArtifact,
    )
    from flagquantum.core._artifacts import (
        CircuitArtifactBindingResult,
        ProgramArtifactV2,
        ProgramArtifactV3,
    )
    from flagquantum.core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
    from flagquantum.runtime.results import ExecutionResult

__all__ = ("ibm_executor_target", "run_ibm_executor_artifact")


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


def run_ibm_executor_artifact(
    source: ProgramArtifactV2 | CircuitArtifactBindingResult,
    artifact: ProgramArtifactV3 | FeedbackCompilationArtifact,
    *,
    target: str,
    shots: int,
    evidence: CompilationEvidenceBundleV5 | None = None,
    name: str | None = None,
) -> ExecutionResult:
    """Replay a native artifact against its source and submit to a bound target.

    Supply V5 evidence for a static executable. A feedback artifact already
    contains its compilation evidence. Pass the name yielded by
    `ibm_executor_target` as the target.
    """
    from flagquantum.compiler.artifacts.projected_feedback_handoff import (
        FeedbackCompilationArtifact,
    )
    from flagquantum.core._artifacts import ProgramArtifactV3
    from flagquantum.core.artifacts.compilation._v5 import CompilationEvidenceBundleV5
    from flagquantum.errors import CapabilityError
    from flagquantum.runtime.projected_static_execution import (
        _resolve_qualified_projected_static_target,
        _submit_projected_static_artifact,
    )

    if type(shots) is not int or shots <= 0:
        raise ValueError("remote execution shots must be a positive integer")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("remote execution name must be a non-empty string")
    if not isinstance(target, str) or not target.lower().startswith("ibm-quantum:"):
        raise CapabilityError("IBM artifact execution requires a qualified IBM target")
    if isinstance(artifact, FeedbackCompilationArtifact):
        if evidence is not None:
            raise TypeError("feedback artifact already contains compilation evidence")
        from flagquantum.runtime.dynamic.deployment import deploy_dynamic_circuit

        return cast(
            "ExecutionResult",
            deploy_dynamic_circuit(
                source,
                None,
                backend=target,
                shots=shots,
                name=name or "flagquantum_dynamic_job",
                compiled_artifact=artifact,
            ),
        )
    if not isinstance(artifact, ProgramArtifactV3) or not isinstance(
        evidence, CompilationEvidenceBundleV5
    ):
        raise TypeError("IBM static artifacts require V3 executable and V5 evidence")
    qualified = _resolve_qualified_projected_static_target(target)
    if qualified is None:
        raise CapabilityError("IBM static artifact requires a qualified static target")
    return _submit_projected_static_artifact(
        qualified, source, artifact, evidence, shots=shots, name=name
    )
