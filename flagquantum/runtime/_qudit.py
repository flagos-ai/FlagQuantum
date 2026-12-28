"""Batched PyTorch execution of finite product-space circuits."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from flagquantum.core.ir.mixed import MixedCircuitIR
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.qudit import QuditCircuit
from flagquantum.simulation.qudit_measurement import (
    expectation,
    histogram,
    reduced,
    validate_observable,
)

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
        or opts.device not in (None, "auto", ir.device)
        or opts.batch_size not in (None, ir.batch_size)
        or opts.backend not in (None, "pytorch")
        or opts.target not in (None, "auto", "state")
        or opts.precision not in (None, ir.dtype)
    ):
        raise CapabilityError(
            "Qudit execution requires PyTorch statevectors matching circuit batch, device and precision"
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
        if request.observable is not None and request.kind != "expectation":
            raise CapabilityError("Qudit sampling requires computational basis")
        if request.kind == "expectation" and request.qubits:
            raise ValidationError("Select sites on observable factors")
        if any(i not in axes for i in request.qubits):
            raise ValidationError("Output subsystem outside circuit")
    if any(r.kind in ("samples", "counts") for r in requests) != (shots is not None):
        raise ValidationError("Sample requests and shots must be supplied together")
    element = 8 if ir.dtype == "complex64" else 16
    state_bytes = ir.state_bytes
    if state_bytes >= 2**63:
        raise CapabilityError("Qudit state exceeds the addressable tensor storage size")
    output_bytes = 0
    workspace = 0
    for gate in ir.instructions:
        size = math.prod(ir.dimensions[i] for i in gate.targets)
        if gate.name in ("rz", "phase", "cphase", "swap") and any(
            ir.dimensions[i] > 2 for i in gate.targets
        ):
            workspace = max(workspace, 48 * size)
        elif gate.name == "controlled_unitary":
            workspace = max(
                workspace, 4 * ir.dimensions[gate.targets[1]] ** 2 * element
            )
        elif gate.name in ("clock", "sum"):
            workspace = max(workspace, 48 * size)
        elif gate.name not in ("shift", "fourier", "rxy", "givens"):
            workspace = max(workspace, 4 * size * size * element)
    for request in requests:
        selected = request.qubits or axes
        width = math.prod(ir.dimensions[i] for i in selected)
        if request.kind == "density_matrix":
            output_bytes += element * width**2
        elif request.kind == "vn_entropy":
            output_bytes += element // 2
            workspace = max(
                workspace, 4 * element * min(width, ir.dimension // width) ** 2
            )
        elif request.kind == "expectation":
            d = validate_observable(request.observable, ir.dimensions)
            output_bytes += element // 2
            workspace = max(workspace, 8 * element * d * d)
        elif request.kind == "counts":
            output_bytes += 16 * min(width, shots or 0)
            workspace = max(workspace, 48 * (shots or 0))
        elif request.kind == "samples":
            output_bytes += 8 * (shots or 0) * len(selected)
        else:
            output_bytes += (element // 2) * math.prod(
                ir.dimensions[i] for i in selected
            )
    if shots:
        workspace = max(workspace, 8 * shots * (2 * len(axes) + 2))
    output_bytes *= ir.batch_size
    workspace *= ir.batch_size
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
    initial_state: torch.Tensor | None = None,
) -> ExecutionResult:
    """Adapt local statevectors and measurement axes to the public batch convention."""
    opts = options or ExecutionOptions()
    if initial_state is not None:
        if circuit.initial_state is not None:
            raise ValidationError("Initial amplitudes supplied twice")
        circuit = circuit.copy()
        circuit.initial_state = initial_state
    requests, shots, resources = preflight(circuit.to_ir(), opts, outputs, shots)
    axes = tuple(range(len(circuit.dimensions)))
    result = circuit.execute()
    state = result.statevector()

    samples = None
    if shots is not None:
        generator = (
            None
            if opts.seed is None
            else torch.Generator(device=circuit.device).manual_seed(opts.seed)
        )
        samples = result.draw(shots, generator=generator)
    measurements = []
    for index, request in enumerate(requests):
        selected = request.qubits or axes
        if request.kind == "expectation":
            value = expectation(result._state, request.observable)
        elif request.kind in ("density_matrix", "vn_entropy"):
            value = reduced(
                result._state, selected, request.kind == "vn_entropy", request.log_base
            )
        elif request.kind == "counts":
            assert samples is not None
            value = histogram(samples, circuit.dimensions, selected)
        elif request.kind == "samples":
            assert samples is not None
            value = samples[:, :, list(selected)]
        else:
            value = result.probabilities(selected)
        measurements.append(
            MeasurementResult(
                kind=request.kind,
                qubits=selected,
                value=value,
                shots=shots if request.kind in ("samples", "counts") else None,
                metadata={
                    "name": request.name,
                    "fq_output_index": index,
                    "fq_output_kind": request.kind,
                    "fq_output_name": request.name,
                },
            )
        )
    sample_values = [m.value for m in measurements if m.kind == "samples"]
    energies = [m.value for m in measurements if m.kind == "expectation"]
    energy = (
        None
        if not energies
        else energies[0] if len(energies) == 1 else torch.stack(energies, dim=-1)
    )
    if (
        opts.require_gradients
        and not state.requires_grad
        and (energy is None or not energy.requires_grad)
    ):
        raise CapabilityError("No live qudit gradient graph")
    return ExecutionResult(
        value=energy,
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
            "device": str(state.device),
            "batch_size": circuit.batch_size,
            "distribution_semantics": "single_device_fast_path",
        },
    )
