"""Opt-in planning for repeated, fixed-topology, complex128 CUDA forwards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .dual_graph import DualGraph, _inputs
from .native_prefix import NativePrefixGraph
from .short_forward import ShortForward


@dataclass(frozen=True)
class ForwardCosts:
    """Estimated extra graph setup and per-call savings, both in milliseconds."""

    setup_ms: float
    saving_ms: float

    def __post_init__(self):
        for value in (self.setup_ms, self.saving_ms):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Expected finite timing estimates")
        if self.setup_ms < 0:
            raise ValueError("Expected nonnegative extra setup time")

    def use_graph(self, calls: int) -> bool:
        if type(calls) is not int or calls < 1:
            raise ValueError("Expected a positive integer call count")
        return self.saving_ms > 0 and calls >= self.setup_ms / self.saving_ms


def _brickwork(n, wires):
    """Recognize alternating complete layers without looking at gate values."""
    if n < 2 or n % 2:
        return None
    start = depth = pairs = 0
    while start < len(wires):
        for i in range(n):
            if start == len(wires) or wires[start] != (i,):
                return None
            start += 1
        for i in range(depth % 2, n - 1, 2):
            if start == len(wires) or wires[start] != (i, i + 1):
                return None
            start += 1
            pairs += 1
        depth += 1
    return depth, pairs


def _a800_costs(n, cap, shape, warm):
    if shape is None:
        return None
    depth, pairs = shape
    # Single-threaded host BLAS. Estimate launch amortization per split,
    # including the rotations and second sensitivity trajectory in each layer.
    if cap == 16 and 24 <= n <= 32 and 8 <= depth <= 9:
        # Cold setup includes a lazily captured suffix on long routes.
        # Per-pair savings increase as wider layers amortize graph launches.
        saving = 0.242 + 0.00278 * (n - 24) + 0.020 * (depth - 8)
        setup = 2560
    elif cap == 8 and 24 <= n <= 64 and 5 <= depth <= 8:
        saving = 0.165 + 0.01 * (depth - 5)
        setup = 1900 + 0.65 * pairs
    else:
        return None
    return ForwardCosts(0.65 * pairs if warm else setup, saving * pairs)


class ForwardPlanner:
    """Construct just one backend per job. Reuse the planner across jobs.

    With no caller-supplied costs, estimate the crossover for regular A800
    layers and keep graph dispatch elsewhere. Assumes single-threaded host
    BLAS and an initially cold Triton cache. A successful graph build hints
    that the same device, topology and cap are warm within this planner.
    No states or gate values are cached. Pass measured costs for other
    machines, external cache reuse or different gate patterns.

    Build and run under torch.no_grad() on one CUDA stream. The optional
    library must be a trusted build of native_prefix.cpp.
    """

    def __init__(self, *, library: Path | None = None):
        self._library = library
        self._warm = set()

    def plan(
        self,
        circuit: Any,
        cap: int,
        *,
        calls: int,
        costs: ForwardCosts | None = None,
    ) -> ShortForward | DualGraph:
        if type(calls) is not int or calls < 1:
            raise ValueError("Expected a positive integer call count")
        if costs is not None and not isinstance(costs, ForwardCosts):
            raise TypeError("Expected ForwardCosts")
        n, gates = _inputs(circuit, cap)
        device = gates[0][1].device
        shape = _brickwork(n, tuple(w for w, _ in gates))
        key = (device, n, cap, shape)
        if costs is None and "A800" in torch.cuda.get_device_name(device):
            costs = _a800_costs(n, cap, shape, key in self._warm)
        if costs is not None and not costs.use_graph(calls):
            return ShortForward(circuit, cap)

        options = dict(
            screen_tails=True,
            early_check=True,
            routed=True,
            retry_interval=11,
            overlap_probe=True,
            group_bonds=True,
            shared_jacobi=True,
            parallel_compile=True,
        )
        if self._library is None:
            graph = DualGraph(circuit, cap, **options)
        else:
            graph = NativePrefixGraph(
                circuit,
                cap,
                library=self._library,
                preview_suffix=True,
                parallel_retry=True,
                **options,
            )
        if shape is not None:
            self._warm.add(key)
        return graph
