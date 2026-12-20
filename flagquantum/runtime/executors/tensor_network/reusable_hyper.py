"""Cache executable joint hyper-search plans independently of gate values."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from flagquantum.simulation.tensor_network.hyper_slice import (
    HyperSliceResult,
    search_hyper_slices,
)
from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.planning.cache import _PlanCache
from flagquantum.version import __version__

from .plan_cache import _restore_slicing


class ReusableHyperSliceOptimizer:
    """Reuse a versioned full plan with its original trial statistics."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self._cache = _PlanCache(directory)

    def search(
        self,
        nodes: Sequence[TensorNetworkNode],
        output_labels: Sequence[int],
        *,
        world_size: int,
        max_slices: int = 4096,
        max_repeats: int = 64,
        max_time: float | None = None,
        seed: int = 0,
        cache_only: bool = False,
        overwrite: bool = False,
    ) -> tuple[HyperSliceResult, bool]:
        """Return the original search result and whether this call skipped search."""
        if cache_only and overwrite:
            raise ValueError("cache_only and overwrite are mutually exclusive")
        identity = (
            "joint-hyper-v1",
            __version__,
            torch.__version__,
            [
                (n.name, n.labels, tuple(n.tensor.shape), str(n.tensor.dtype))
                for n in nodes
            ],
            tuple(output_labels),
            world_size,
            max_slices,
            max_repeats,
            max_time,
            seed,
        )

        def create() -> dict[str, Any]:
            result = search_hyper_slices(
                nodes,
                output_labels,
                world_size=world_size,
                max_slices=max_slices,
                max_repeats=max_repeats,
                max_time=max_time,
                seed=seed,
            )
            return dict(
                slicing=asdict(result.plan),
                trials=result.trials,
                elapsed_seconds=result.elapsed_seconds,
                winning_trial=result.winning_trial,
                parameters=result.parameters,
            )

        def restore(record: dict[str, Any]) -> HyperSliceResult:
            return HyperSliceResult(
                _restore_slicing(record),
                record["trials"],
                record["elapsed_seconds"],
                record["winning_trial"],
                record["parameters"],
            )

        return self._cache.get(
            identity, create, restore, cache_only=cache_only, overwrite=overwrite
        )
