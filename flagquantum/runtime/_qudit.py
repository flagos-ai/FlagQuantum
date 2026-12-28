"""Direct CPU execution of finite product-space circuits."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from flagquantum.core.ir.mixed import MixedCircuitIR
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.qudit import QuditCircuit

from .options import ExecutionOptions
from .results import ExecutionResult, MeasurementResult


def preflight(
    ir: MixedCircuitIR,
    options: ExecutionOptions | None,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
) -> tuple[tuple[OutputRequest, ...], int | None, dict[str, int]]:
    """Validate outputs and bound known tensor storage before allocating the state."""
    opts = options or ExecutionOptions()
    if (
        opts.method not in (None, "auto", "statevector")
        or opts.device not in (None, "cpu")
        or opts.batch_size not in (None, 1)
        or opts.backend not in (None, "pytorch")
        or opts.target not in (None, "auto", "state")
        or opts.precision not in (None, ir.dtype)
    ):
        raise CapabilityError(
            "Qudit execution requires a single CPU PyTorch statevector at circuit precision"
        )
    if shots is not None and opts.shots is not None and shots != opts.shots:
        raise ValidationError("Conflicting shot counts")
    shots = opts.shots if shots is None else shots
    if shots is not None and (type(shots) is not int or shots < 1):
        raise ValidationError("shots must be a positive integer")
    requests = (
        (outputs,) if isinstance(outputs, OutputRequest) else tuple(outputs or ())
    )
    if opts.seed is not None and opts.seed >= 2**64:
        raise ValidationError("Seed must fit in an unsigned 64-bit integer")
    if not requests and shots is not None:
        requests = (OutputRequest("samples"),)
    axes = tuple(range(len(ir.dimensions)))
    for request in requests:
        if (
            request.kind not in ("probabilities", "samples")
            or request.observable is not None
        ):
            raise CapabilityError(
                "Qudit outputs support computational probabilities and samples"
            )
        if any(i not in axes for i in request.qubits):
            raise ValidationError("Output subsystem outside circuit")
    if any(r.kind == "samples" for r in requests) != (shots is not None):
        raise ValidationError("Sample requests and shots must be supplied together")
    element = 8 if ir.dtype == "complex64" else 16
    state_bytes = ir.state_bytes
    if state_bytes >= 2**63:
        raise CapabilityError("Qudit state exceeds the addressable tensor storage size")
    output_bytes = 0
    workspace = 0
    for gate in ir.instructions:
        size = math.prod(ir.dimensions[i] for i in gate.targets)
        if gate.name in ("clock", "sum"):
            workspace = max(workspace, 48 * size)
        elif gate.name not in ("shift", "fourier", "rxy"):
            workspace = max(workspace, 4 * size * size * element)
    for request in requests:
        selected = request.qubits or axes
        if request.kind == "samples":
            output_bytes += 8 * (shots or 0) * len(selected)
        else:
            output_bytes += (element // 2) * math.prod(
                ir.dimensions[i] for i in selected
            )
    if shots:
        workspace = max(workspace, 8 * shots * (2 * len(axes) + 2))
    # State, reordered input and result can coexist during a contraction.
    working_bytes = (2 * state_bytes if ir.instructions or requests else 0) + workspace
    total = state_bytes + working_bytes + output_bytes
    if total >= 2**63:
        raise CapabilityError("Mixed execution exceeds addressable tensor storage")
    if opts.memory_limit_bytes is not None and total > opts.memory_limit_bytes:
        raise CapabilityError(
            f"Estimated tensor storage {total} bytes exceeds memory limit {opts.memory_limit_bytes}"
        )
    return (
        requests,
        shots,
        {
            "state_bytes": state_bytes,
            "workspace_bytes": working_bytes,
            "output_bytes": output_bytes,
            "estimated_bytes": total,
        },
    )


def run_qudit(
    circuit: QuditCircuit,
    *,
    options: ExecutionOptions | None,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
) -> ExecutionResult:
    """Adapt local statevectors and measurement axes to the public batch convention."""
    opts = options or ExecutionOptions()
    requests, shots, resources = preflight(circuit.to_ir(), opts, outputs, shots)
    axes = tuple(range(len(circuit.dimensions)))
    result = circuit.run()
    state = result.statevector().unsqueeze(0)
    if opts.require_gradients and not state.requires_grad:
        raise CapabilityError("No live qudit gradient graph")
    samples = None
    if shots is not None:
        generator = (
            None
            if opts.seed is None
            else torch.Generator(device="cpu").manual_seed(opts.seed)
        )
        samples = result.draw(shots, generator=generator).unsqueeze(0)
    measurements = []
    for index, request in enumerate(requests):
        selected = request.qubits or axes
        if request.kind == "samples":
            assert samples is not None
            value = samples[:, :, list(selected)]
        else:
            value = result.probabilities(selected).unsqueeze(0)
        measurements.append(
            MeasurementResult(
                kind=request.kind,
                qubits=selected,
                value=value,
                shots=shots if request.kind == "samples" else None,
                metadata={
                    "fq_output_index": index,
                    "fq_output_kind": request.kind,
                    "fq_output_name": request.name,
                },
            )
        )
    sample_values = [m.value for m in measurements if m.kind == "samples"]
    return ExecutionResult(
        state=state,
        measurements=tuple(measurements),
        samples=(
            sample_values[0]
            if len(sample_values) == 1 and isinstance(sample_values[0], torch.Tensor)
            else None
        ),
        runtime={
            **resources,
            "simulation_engine": "torch_qudit_statevector",
            "dimensions": circuit.dimensions,
            "device": "cpu",
            "distribution_semantics": "single_device_fast_path",
        },
    )
