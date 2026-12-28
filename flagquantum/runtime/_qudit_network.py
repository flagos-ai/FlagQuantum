"""Admission and result assembly for exact mixed product tensor networks."""

from __future__ import annotations

import math
from typing import Any

import torch

from flagquantum.core.ir.mixed import MixedCircuitIR
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.entropy import entropy_from_density_matrix
from flagquantum.simulation.mps.qudit_adaptive import Truncation
from flagquantum.simulation.qudit import QuditCircuit
from flagquantum.simulation.qudit_measurement import histogram, validate_observable
from flagquantum.simulation.tensor_network.qudit import ProductNetwork

from .options import ExecutionOptions
from .qudit_options import QuditOptions


def _adaptive(
    ir: MixedCircuitIR, opts: ExecutionOptions, dry: bool
) -> Truncation | None:
    if (
        not isinstance(opts, QuditOptions)
        or opts.method != "mps"
        or not opts.allow_approximate
    ):
        return None
    if not dry and torch.is_grad_enabled():
        params = (p for g in ir.instructions for p in (g.matrix, *g.params.values()))
        if getattr(ir.initial_state, "requires_grad", False) or any(
            getattr(p, "requires_grad", False) for p in params
        ):
            raise CapabilityError("Adaptive MPS does not support live gradients")
    zeros = torch.zeros(
        ir.batch_size, dtype=torch.float64, device="meta" if dry else ir.device
    )
    return Truncation(opts.max_bond, opts.max_trace_distance, zeros, zeros.clone())


def _full(
    ir: MixedCircuitIR, opts: ExecutionOptions, requests: tuple[OutputRequest, ...]
) -> bool:
    return not ir.requires_density and (not requests or opts.target == "state")


def _sample_axes(
    ir: MixedCircuitIR, requests: tuple[OutputRequest, ...]
) -> tuple[int, ...]:
    axes = tuple(range(len(ir.dimensions)))
    return tuple(
        sorted(
            {
                i
                for r in requests
                if r.kind in ("samples", "counts")
                for i in r.qubits or axes
            }
        )
    )


def _measure(
    network: ProductNetwork, r: OutputRequest, selected: tuple[int, ...]
) -> torch.Tensor:
    if r.kind == "expectation":
        return network.expectation(r.observable)
    if r.kind == "probabilities":
        return network.probabilities(selected)[:, 0]
    if r.kind == "vn_entropy" and not network.ir.requires_density:
        other = tuple(i for i in range(len(network.dims)) if i not in selected)
        if math.prod(network.dims[i] for i in other) < math.prod(
            network.dims[i] for i in selected
        ):
            selected = other
    rho = network.density(selected)
    if r.kind == "vn_entropy" and not network.dry:
        return entropy_from_density_matrix(rho, log_base=r.log_base)
    return rho


def estimate(
    ir: MixedCircuitIR,
    opts: ExecutionOptions,
    requests: tuple[OutputRequest, ...],
    shots: int | None,
) -> dict[str, int]:
    if opts.target == "expectation" and not any(
        r.kind == "expectation" for r in requests
    ):
        raise ValidationError("Request an expectation for target='expectation'")
    if opts.target == "samples" and not shots:
        raise ValidationError("Sampling requires shots")
    b = ir.batch_size
    element = 8 if ir.dtype == "complex64" else 16
    axes = tuple(range(len(ir.dimensions)))
    output = ir.dimension * b * element if _full(ir, opts, requests) else 0
    for r in requests:
        selected = r.qubits or axes
        k = math.prod(ir.dimensions[i] for i in selected)
        if r.kind == "expectation":
            validate_observable(r.observable, ir.dimensions)
        if r.kind == "counts":
            output += b * 16 * min(k, shots or 0)
        elif r.kind == "samples":
            output += b * 8 * (shots or 0) * len(selected)
        elif r.kind == "density_matrix":
            output += b * element * k * k
        elif r.kind == "probabilities":
            output += b * element * k // 2
        else:
            output += b * element // 2

    def check(n: int) -> None:
        if n >= 2**63:
            raise CapabilityError(
                "Tensor network output or workspace exceeds addressable storage"
            )
        if opts.memory_limit_bytes is not None and n > opts.memory_limit_bytes:
            raise CapabilityError(
                f"Estimated tensor storage {n} bytes exceeds memory limit {opts.memory_limit_bytes}"
            )

    check(output)
    try:
        network = ProductNetwork(ir, str(opts.method), None, _adaptive(ir, opts, True))
        if _full(ir, opts, requests):
            network.state()
        for r in requests:
            if r.kind not in ("samples", "counts"):
                _measure(network, r, r.qubits or axes)
        if shots:
            network.sample(_sample_axes(ir, requests), shots, opts.seed)
    except (OverflowError, RuntimeError) as exc:
        raise CapabilityError(f"Cannot plan mixed tensor contraction: {exc}") from exc
    state = network.resident * element
    scratch = 4 * network.peak * element + 8 * b * (shots or 0) * len(axes)
    if network.chain and network.chain.adaptive:
        scratch += 8 * network.peak * element
    total = state + scratch + output
    check(total)
    return {
        "state_bytes": state,
        "output_bytes": output,
        "workspace_bytes": scratch,
        "estimated_bytes": total,
        "max_bond": network.bond,
        "routing_swaps": network.swaps,
    }


def network_outputs(
    circuit: QuditCircuit,
    ir: MixedCircuitIR,
    opts: ExecutionOptions,
    requests: tuple[OutputRequest, ...],
    shots: int | None,
    workspace: int,
) -> tuple[torch.Tensor | None, list[Any], dict[str, Any]]:
    adaptive = _adaptive(ir, opts, False)
    network = ProductNetwork(ir, str(opts.method), circuit, adaptive)
    if adaptive and opts.memory_limit_bytes is not None:
        network.contraction_limit = workspace // (4 * network.dtype.itemsize)
    axes = tuple(range(len(ir.dimensions)))
    state = network.state() if _full(ir, opts, requests) else None
    draws = (
        None
        if shots is None
        else network.sample(_sample_axes(ir, requests), shots, opts.seed)
    )
    values = []
    for r in requests:
        selected = r.qubits or axes
        if r.kind in ("samples", "counts"):
            assert draws is not None
            values.append(
                draws[:, :, list(selected)]
                if r.kind == "samples"
                else histogram(draws, ir.dimensions, selected)
            )
        else:
            values.append(_measure(network, r, selected))
    info = {}
    if adaptive:
        info = {
            "max_bond": network.bond,
            "truncated": bool(adaptive.cuts),
            "truncation_count": adaptive.cuts,
            "trace_distance_bounds": adaptive.bounds.tolist(),
            "discarded_weight_sums": adaptive.discarded.tolist(),
        }
    return state, values, info
