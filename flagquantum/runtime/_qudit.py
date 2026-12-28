"""Direct CPU execution of finite product-space circuits."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.qudit import QuditCircuit

from .options import ExecutionOptions
from .results import ExecutionResult, MeasurementResult


def run_qudit(
    circuit: QuditCircuit,
    *,
    options: ExecutionOptions | None,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
) -> ExecutionResult:
    """Adapt local statevectors and measurement axes to the public batch convention."""
    opts = options or ExecutionOptions()
    if (
        opts.method not in (None, "auto", "statevector")
        or opts.device not in (None, "cpu")
        or opts.batch_size not in (None, 1)
        or opts.backend not in (None, "pytorch")
        or opts.target not in (None, "auto", "state")
        or opts.precision not in (None, str(circuit.dtype).removeprefix("torch."))
    ):
        raise CapabilityError(
            "Qudit execution requires a single CPU PyTorch statevector at circuit precision"
        )
    if opts.memory_limit_bytes is not None:
        raise CapabilityError("Qudit execution cannot enforce a memory limit")
    if shots is not None and opts.shots is not None and shots != opts.shots:
        raise ValidationError("Conflicting shot counts")
    shots = opts.shots if shots is None else shots
    if shots is not None and (type(shots) is not int or shots < 1):
        raise ValidationError("shots must be a positive integer")
    requests = (
        (outputs,) if isinstance(outputs, OutputRequest) else tuple(outputs or ())
    )
    if not requests and shots is not None:
        requests = (OutputRequest("samples"),)
    axes = tuple(range(len(circuit.dimensions)))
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
            "simulation_engine": "torch_qudit_statevector",
            "dimensions": circuit.dimensions,
            "device": "cpu",
            "distribution_semantics": "single_device_fast_path",
        },
    )
