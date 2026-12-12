"""Distributed tensor-network runtime implementation.

Import planning, execution, records, and evidence from their owning modules.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = (
    "ShardedTensorNetworkTrainingResult",
    "train_distributed_tensor_network",
)


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(
        import_module("flagquantum.runtime.executors.tensor_network.training"), name
    )


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
