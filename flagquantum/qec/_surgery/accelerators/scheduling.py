"""Conservative routing for single-lane directed surgery estimates."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from flagquantum.compute.local.pytorch import cuda_current_device
from flagquantum.compute.local.registry import get_platform_runtime
from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.cache.pair_cache import _pair_tables, _TableKey

if TYPE_CHECKING:
    from flagquantum.qec._surgery.accelerators.matching import _AcceleratorReplay
    from flagquantum.qec.dem.graph import DecodingGraph


def _candidate() -> torch.device | None:
    # Explicit providers remain available even if not benchmarked for auto.
    if (
        get_platform_runtime("cuda").is_available()
        and os.getenv("TRITON_INTERPRET") != "1"
    ):
        try:
            import triton.language as triton_language
        except ImportError:
            return None
        if hasattr(triton_language, "gather"):
            return torch.device("cuda", cuda_current_device())
    if torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"):
        return torch.device("mps", 0)
    return None


@dataclass
class _Route:
    reason: str
    matcher: _AcceleratorReplay | None = None
    cpu_rows: int = 0

    def bypass(self, count: int) -> bool:
        # Once the GPU leaves a large fraction unresolved, avoid paying
        # both matching costs on every subsequent directed batch.
        match = self.matcher
        if match is None or match.records < 2048 or 4 * match.fallback < match.records:
            return False
        self.cpu_rows += count
        return True


def _select(
    graph: DecodingGraph | None,
    widths: tuple[int, ...],
    window: int,
    commit: int,
    rows: int,
    batch: int,
) -> _Route:
    from flagquantum.qec._surgery.accelerators.matching import _TritonReplay
    from flagquantum.qec._surgery.accelerators.metal import _MetalReplay

    if graph is None:
        return _Route("outside_directed_profile")
    if rows < 65536 or batch < 2048:
        return _Route("small_workload")
    if any(w % 8 for w in widths) or not 1 <= graph.num_observables <= 30:
        return _Route("unsupported_layout")
    device = _candidate()
    if device is None:
        return _Route("no_accelerator")
    if device.type == "mps" and batch < 8192:
        return _Route("small_metal_batch")
    key = _TableKey.for_schedule(graph, tuple(widths), window, commit, device)
    warm = _pair_tables.contains(key)
    if not warm and rows < 1048576:
        return _Route("cold_tables")
    backend = _MetalReplay if device.type == "mps" else _TritonReplay
    try:
        matcher = backend(graph, widths, window, commit)
    except (CapabilityError, ValueError, torch.OutOfMemoryError):
        return _Route("unsupported_matcher")
    return _Route("cached_tables" if warm else "large_workload", matcher)
