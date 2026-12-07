"""Logical output projections shared by projected device execution."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from ..core.measurement import OutputRequest
from ..errors import CapabilityError, ExecutionError
from .results import ExecutionResult, MeasurementResult


def _projected_output(
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    n_wires: int,
) -> tuple[OutputRequest, tuple[int, ...]]:
    requests: tuple[OutputRequest, ...]
    if outputs is None:
        requests = (OutputRequest("counts"),)
    elif isinstance(outputs, OutputRequest):
        requests = (outputs,)
    else:
        requests = tuple(outputs)
    if len(requests) != 1 or not isinstance(requests[0], OutputRequest):
        raise TypeError("projected remote execution requires one OutputRequest")
    requested = requests[0]
    if requested.kind not in {"samples", "counts"} or requested.observable is not None:
        raise CapabilityError(
            "projected remote execution requires computational-basis samples or counts"
        )
    wires = requested.qubits or tuple(range(n_wires))
    if any(wire >= n_wires for wire in wires):
        raise ValueError("projected remote output wire is outside the logical circuit")
    return requested, wires


def _project_execution_result(
    result: ExecutionResult,
    output: OutputRequest,
    wires: tuple[int, ...],
    shots: int,
    logical_width: int,
) -> ExecutionResult:
    samples = result.samples
    if samples is None or tuple(samples.shape) != (shots, logical_width):
        raise ExecutionError(
            "projected adapter returned an invalid logical sample register"
        )
    projected = samples[:, wires]
    metadata = {
        "stage": "final",
        "fq_output_kind": output.kind,
        "fq_output_index": 0,
        "fq_output_name": output.name,
    }
    if output.name is not None:
        metadata["name"] = output.name
    output_samples: Tensor | None
    if output.kind == "counts":
        counts: Counter[str | int] = Counter(
            "".join(map(str, row)) for row in projected.tolist()
        )
        final = MeasurementResult(
            "counts", wires, [dict(counts)], shots=shots, metadata=metadata
        )
        output_samples = None
    else:
        output_samples = projected
        final = MeasurementResult(
            "sample", wires, projected, shots=shots, metadata=metadata
        )
    classical = tuple(
        item for item in result.measurements if item.kind == "mid_circuit_measurement"
    )
    return replace(result, samples=output_samples, measurements=(final, *classical))
