"""Opt-in planning for repeated, fixed-topology, complex128 CUDA forwards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .dual_graph import DualGraph, _inputs, _split_shapes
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


def _a800_costs(n, cap, shape, warm, *, disk_cached=False):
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
        # Retain the measured depth-eight saving and interpolate.
        saving = 0.175 + (0.020 / 3) * (depth - 5)
        setup = 1900 + 0.65 * pairs
    else:
        return None
    # A disk hit still pays for runtime initialization in a fresh process.
    # A long route can capture the remaining suffix on its first replay.
    if warm:
        setup = 0.65 * pairs
    elif disk_cached:
        setup = 850 + 0.65 * pairs
    return ForwardCosts(setup, saving * pairs)


class ForwardPlanner:
    """Construct just one backend per job. Reuse the planner across jobs.

    With no caller-supplied costs, estimate the crossover for regular A800
    layers and keep graph dispatch elsewhere. Assumes single-threaded host
    BLAS and an initially cold Triton cache. A successful graph build hints
    that the same device, cap and set of split dimensions are warm within
    this planner. Pass disk_cached=True only when the required compiled
    kernels are known to be available in the current Triton disk cache.
    This is a timing hint only. It never bypasses kernel compilation.
    No states or gate values are cached. Pass measured costs for other
    machines or different gate patterns. Explicit costs take precedence.

    Build and run under torch.no_grad() on one CUDA stream. The optional
    library must be a trusted build of native_prefix.cpp. With sweep_peak
    the shared graph solver reduces the residual once per Jacobi sweep.
    With fuse_layout the same solver loads SWAP and gate output layouts
    directly. refine_screened requests additional checks on sensitive
    accepted graph outputs and requires the native library. These options
    do not change ShortForward or the cost model. retain_backoff_hint gives
    a previously verified cut one more attempt within the same backoff.
    """

    def __init__(
        self,
        *,
        library: Path | None = None,
        sweep_peak: bool = False,
        fuse_layout: bool = False,
        refine_screened: bool = False,
        retain_backoff_hint: bool = False,
    ):
        if type(refine_screened) is not bool:
            raise TypeError("Expected a boolean refinement policy")
        if refine_screened and library is None:
            raise ValueError("Screened refinement requires a native library")
        if type(retain_backoff_hint) is not bool:
            raise TypeError("Expected a boolean backoff hint policy")
        self._refine_screened = refine_screened
        self._retain_backoff_hint = retain_backoff_hint
        if type(fuse_layout) is not bool:
            raise TypeError("Expected a boolean layout policy")
        self._fuse_layout = fuse_layout
        if type(sweep_peak) is not bool:
            raise TypeError("Expected a boolean Jacobi sweep policy")
        self._sweep_peak = sweep_peak
        if retain_backoff_hint and library is None:
            raise ValueError("Retaining a backoff hint requires a native library")
        self._library = library
        self._warm = set()

    def plan(
        self,
        circuit: Any,
        cap: int,
        *,
        calls: int,
        costs: ForwardCosts | None = None,
        disk_cached: bool = False,
    ) -> ShortForward | DualGraph:
        if type(calls) is not int or calls < 1:
            raise ValueError("Expected a positive integer call count")
        if type(disk_cached) is not bool:
            raise TypeError("Expected a boolean disk cache hint")
        if costs is not None and not isinstance(costs, ForwardCosts):
            raise TypeError("Expected ForwardCosts")
        n, gates = _inputs(circuit, cap)
        device = gates[0][1].device
        wires = tuple(w for w, _ in gates)
        shape = _brickwork(n, wires)
        # Complete nearest-neighbor layers cannot close a nonlocal cycle.
        # Different widths can share the same compiled Jacobi kernels.
        key = None
        if shape is not None:
            key = (device, cap, frozenset(_split_shapes(n, wires, cap, None)))
        if costs is None and "A800" in torch.cuda.get_device_name(device):
            costs = _a800_costs(
                n, cap, shape, key in self._warm, disk_cached=disk_cached
            )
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
            sweep_peak=self._sweep_peak,
            fuse_layout=self._fuse_layout,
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
                refine_screened=self._refine_screened,
                retain_backoff_hint=self._retain_backoff_hint,
                **options,
            )
        if key is not None:
            self._warm.add(key)
        return graph
