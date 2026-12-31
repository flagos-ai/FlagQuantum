"""Memory estimates and plan-local resources for fixed DQME solves."""

from __future__ import annotations

from threading import get_ident
from typing import TYPE_CHECKING

import torch

from flagquantum.simulation.dynamics.dqme.evolution import PreparedRK4
from flagquantum.simulation.dynamics.dqme.parity import preserves_parity

if TYPE_CHECKING:
    from .dqme import DQMEPlan


def direct_storage(
    blocks: int, edges: int, size: int, block: int, copies: int, graded: bool = False
) -> int:
    """Lower bound shared by the runtime selector and each direct candidate."""
    return blocks * (block * copies + size) + edges * (
        (32 + 4 * size) if graded else (16 + 3 * size)
    )


class PlanCache:
    """One execution context per fixed plan. Replacement plans start empty."""

    def __init__(self) -> None:
        self._entry: tuple[tuple[object, ...], PreparedRK4] | None = None

    @property
    def data(self) -> PreparedRK4 | None:
        entry = self._entry
        return entry[1] if entry else None

    def prepare(self, plan: DQMEPlan) -> PreparedRK4 | None:
        p = plan.problem
        if (
            plan.solver != "direct"
            or plan.memory_limit_bytes is not None
            or not p.couplings
            or p.workspace is not None
            or p.drives
            or p.compression
            or p.method != "runge-kutta"
            or p.require_gradients
            or p.rk_tolerance is not None
        ):
            return None
        operands = (
            p.initial,
            p.times,
            p.initial_blocks,
            p.hamiltonian,
            *p.couplings,
            *p.coefficients,
            *p.collapse,
        )
        tensors = [v for v in operands if isinstance(v, torch.Tensor)]
        if any(v.requires_grad or v.is_inference() for v in tensors):
            return None
        stream = None
        if p.initial.is_cuda:
            from flagquantum.compute.local.pytorch import cuda_current_stream_handle

            stream = cuda_current_stream_handle(p.initial.device)
        key = (
            get_ident(),
            stream,
            plan.local_kernel,
            torch.is_inference_mode_enabled(),
            torch.are_deterministic_algorithms_enabled(),
            tuple(v._version for v in tensors),
        )
        # Publish a single pair. Concurrent callers on different streams
        # keep their own entry alive until their execution has completed.
        entry = self._entry
        if entry is None or entry[0] != key:
            entry = (key, PreparedRK4())
            self._entry = entry
        return entry[1]


def uses_parity(plan: DQMEPlan) -> bool:
    """Keep full storage for history, continuations and adaptive trials."""
    if plan.shard is not None:
        return plan.shard.parity is not None
    p = plan.problem
    return (
        plan.solver == "direct"
        and plan.tier_search is None
        and plan.accuracy_policy is None
        and plan.memory_limit_bytes is None
        and p.store_hierarchy != "all"
        and p.workspace is None
        and p.method == "runge-kutta"
        and not p.compression
        and not p.times.requires_grad
        and preserves_parity(p)
    )
