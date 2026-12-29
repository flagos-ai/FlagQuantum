"""Batched PyTorch execution of finite product-space circuits."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch

from flagquantum.core.contracts import AccuracyContract
from flagquantum.core.ir.mixed import CHANNELS, MixedCircuitIR
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation import qudit_density
from flagquantum.simulation.entropy import entropy_from_density_matrix
from flagquantum.simulation.qudit import QuditCircuit, draw_levels
from flagquantum.simulation.qudit_measurement import (
    expectation,
    histogram,
    reduced,
    validate_observable,
)

from ._qudit_selection import select
from .options import ExecutionOptions
from .results import ExecutionResult, MeasurementResult


def method_for(ir: MixedCircuitIR, opts: ExecutionOptions) -> str:
    if opts.method in ("mps", "tensor_network"):
        return opts.method
    if ir.requires_density and opts.method == "statevector":
        raise CapabilityError(
            "Noisy circuits and density inputs require density_matrix"
        )
    return (
        "density_matrix"
        if ir.requires_density or opts.method == "density_matrix"
        else "statevector"
    )


def preflight(
    ir: MixedCircuitIR,
    options: ExecutionOptions | None,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
) -> tuple[tuple[OutputRequest, ...], int | None, dict[str, int]]:
    """Validate outputs and bound known tensor storage before allocating the state."""
    opts = options or ExecutionOptions()
    network = opts.method in ("mps", "tensor_network")
    density = method_for(ir, opts) == "density_matrix" or (
        network and ir.requires_density
    )
    if (
        opts.method
        not in (None, "auto", "statevector", "density_matrix", "mps", "tensor_network")
        or opts.device not in (None, "auto", ir.device)
        or opts.batch_size not in (None, ir.batch_size)
        or opts.backend not in (None, "pytorch")
        or (
            opts.target not in (None, "auto", "state")
            and not (network and opts.target in ("expectation", "samples"))
        )
        or opts.precision not in (None, ir.dtype)
    ):
        raise CapabilityError(
            "Mixed execution requires PyTorch with matching batch, device and precision"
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
    if density and not requests:
        requests = (OutputRequest("density_matrix"),)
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
    if network:
        from ._qudit_network import estimate

        return requests, shots, estimate(ir, opts, requests, shots)
    element = 8 if ir.dtype == "complex64" else 16
    state_bytes = (
        ir.batch_size * ir.dimension * (ir.dimension if density else 1) * element
    )
    if state_bytes >= 2**63:
        raise CapabilityError("Qudit state exceeds the addressable tensor storage size")
    output_bytes = 0
    workspace = 0
    for gate in ir.instructions:
        size = math.prod(ir.dimensions[i] for i in gate.targets)
        if gate.name in CHANNELS:
            workspace = max(workspace, 4 * size * size * element)
        elif gate.name in ("rz", "phase", "cphase", "swap") and any(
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
                workspace,
                4
                * element
                * (width if density else min(width, ir.dimension // width)) ** 2,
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
    working_bytes = (
        (6 if density else 2) * state_bytes if ir.instructions or requests else 0
    ) + workspace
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
    """Adapt local states and measurement axes to the public batch convention."""
    opts = options or ExecutionOptions()
    if initial_state is not None:
        if circuit.initial_state is not None:
            raise ValidationError("Initial state supplied twice")
        circuit = circuit.copy()
        circuit.initial_state = initial_state
    ir = circuit.to_ir()
    opts, details = select(ir, opts, outputs, shots)
    requests, shots, resources = preflight(ir, opts, outputs, shots)
    resources.update(details)
    if opts.method in ("mps", "tensor_network"):
        from ._qudit_network import network_outputs

        vector, values, info = network_outputs(
            circuit, ir, opts, requests, shots, resources["workspace_bytes"]
        )
        assembled = _assemble(ir, opts, requests, shots, resources, vector, values)
        if not info:
            return assembled
        accuracy = AccuracyContract(
            metric="trace_distance_upper_bound",
            value=max(info["trace_distance_bounds"]),
            tolerance=details["max_trace_distance"],
            passed=True if details["max_trace_distance"] is not None else None,
        )
        return replace(
            assembled, runtime={**assembled.runtime, **info}, accuracy=accuracy
        )
    density = method_for(ir, opts) == "density_matrix"
    axes = tuple(range(len(circuit.dimensions)))
    if density:
        state = qudit_density.evolve(circuit, ir)
        tensor = state.reshape(ir.batch_size, *ir.dimensions, ir.dimension)
    else:
        result = circuit.execute()
        state = result.statevector()
        tensor = result._state

    samples = None
    if shots is not None:
        generator = (
            None
            if opts.seed is None
            else torch.Generator(device=circuit.device).manual_seed(opts.seed)
        )
        if density:
            samples = draw_levels(
                qudit_density.probabilities(state, ir.dimensions, axes),
                ir.dimensions,
                shots,
                generator,
            )
        else:
            samples = result.draw(shots, generator=generator)
    values = []
    for request in requests:
        value: torch.Tensor | list[dict[int, int]]
        selected = request.qubits or axes
        if request.kind == "expectation":
            value = expectation(tensor, request.observable, density=density)
        elif density and request.kind in ("density_matrix", "vn_entropy"):
            rho = qudit_density.trace_out(state, ir.dimensions, selected)
            value = (
                entropy_from_density_matrix(rho, log_base=request.log_base)
                if request.kind == "vn_entropy"
                else rho
            )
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
            value = (
                qudit_density.probabilities(state, ir.dimensions, selected)
                if density
                else result.probabilities(selected)
            )
        values.append(value)
    return _assemble(
        ir,
        opts,
        requests,
        shots,
        resources,
        None if density else state,
        values,
        state.requires_grad,
    )


def _assemble(
    ir: MixedCircuitIR,
    opts: ExecutionOptions,
    requests: tuple[OutputRequest, ...],
    shots: int | None,
    resources: dict[str, Any],
    vector: torch.Tensor | None,
    values: list[Any],
    live: bool = False,
) -> ExecutionResult:
    """Keep output ordering, names and training semantics identical across methods."""
    method = method_for(ir, opts)
    axes = tuple(range(len(ir.dimensions)))
    measurements = []
    for index, (request, value) in enumerate(zip(requests, values, strict=True)):
        selected = request.qubits or axes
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
    energies = [
        m.value
        for m in measurements
        if m.kind == "expectation" and isinstance(m.value, torch.Tensor)
    ]
    energy = (
        None
        if not energies
        else energies[0] if len(energies) == 1 else torch.stack(energies, dim=-1)
    )
    if (
        opts.require_gradients
        and not live
        and not (vector is not None and vector.requires_grad)
        and not any(isinstance(v, torch.Tensor) and v.requires_grad for v in values)
    ):
        raise CapabilityError("No live qudit gradient graph")
    return ExecutionResult(
        value=energy,
        state=vector,
        measurements=tuple(measurements),
        samples=(
            sample_values[0]
            if len(sample_values) == 1 and isinstance(sample_values[0], torch.Tensor)
            else None
        ),
        runtime={
            **resources,
            "simulation_engine": f"torch_qudit_{method}",
            "method": method,
            "dimensions": ir.dimensions,
            "device": ir.device,
            "batch_size": ir.batch_size,
            "distribution_semantics": "single_device_fast_path",
            **(
                {"dense_state_materialized": vector is not None, "truncated": False}
                if method in ("mps", "tensor_network")
                else {}
            ),
        },
    )
