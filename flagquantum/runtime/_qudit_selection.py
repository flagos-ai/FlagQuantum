"""Deterministic shape-only method selection for mixed circuits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, replace
from math import isqrt
from typing import Any

from flagquantum.core.ir.mixed import MixedCircuitIR
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError

from .options import ExecutionOptions
from .qudit_options import QuditOptions


def select(
    ir: MixedCircuitIR,
    opts: ExecutionOptions,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
) -> tuple[ExecutionOptions, dict[str, Any]]:
    from ._qudit import preflight

    if opts.method != "auto" and not (opts.method == "mps" and opts.allow_approximate):
        return opts, {}
    base = {f.name: getattr(opts, f.name) for f in fields(ExecutionOptions)}
    estimates = {}
    if opts.method == "auto":
        methods = (
            ("density_matrix", "tensor_network")
            if ir.requires_density
            else ("statevector", "mps", "tensor_network")
        )
        candidates = {}
        for method in methods:
            candidate = ExecutionOptions(
                **{**base, "method": method, "allow_approximate": False}
            )
            try:
                cost = preflight(ir, candidate, outputs, shots)[2]["estimated_bytes"]
            except CapabilityError:
                continue
            estimates[method] = cost
            candidates[method] = candidate
        if candidates:
            best = candidates[min(estimates, key=estimates.__getitem__)]
            return best, {
                "selection": "lowest_estimated_exact_bytes",
                "exact_estimates": estimates,
            }
        if not opts.allow_approximate or ir.requires_density:
            raise CapabilityError(
                "No supported exact mixed method fits the requested options and memory limit"
            )
    if opts.require_gradients:
        raise CapabilityError("Adaptive MPS cannot provide gradients")
    cap = getattr(opts, "max_bond", None)
    tolerance = getattr(opts, "max_trace_distance", None)
    if cap is None and tolerance is None:
        tolerance = 1e-6
    adaptive = QuditOptions(
        **{**base, "method": "mps"}, max_bond=cap, max_trace_distance=tolerance
    )
    if opts.memory_limit_bytes is not None:
        # Every canonical Schmidt rank is bounded by sqrt(total dimension).
        high = min(
            cap or isqrt(ir.dimension), isqrt(ir.dimension), opts.memory_limit_bytes
        )
        low = 1
        preflight(ir, replace(adaptive, max_bond=low), outputs, shots)
        while low < high:
            k = min(2 * low, high)
            try:
                resources = preflight(
                    ir, replace(adaptive, max_bond=k), outputs, shots
                )[2]
            except CapabilityError:
                high = k - 1
                break
            low = k
            if resources["max_bond"] < k:
                high = k
        while low < high:
            k = (low + high + 1) // 2
            try:
                preflight(ir, replace(adaptive, max_bond=k), outputs, shots)
                low = k
            except CapabilityError:
                high = k - 1
        adaptive = replace(adaptive, max_bond=low)
    return adaptive, {
        "selection": "adaptive_mps",
        "bond_limit": adaptive.max_bond,
        "max_trace_distance": tolerance,
    }
