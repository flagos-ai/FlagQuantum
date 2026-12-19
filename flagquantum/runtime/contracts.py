"""Backend-neutral execution contracts for runtime consumers."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .options import ExecutionOptions

if TYPE_CHECKING:
    from .distributed.protocols import (
        DistributedExecutionRecord,
        DistributedExecutionRequest,
        DistributedExecutor,
    )
    from .policy import RuntimePolicy
    from .results import ExecutionResult, MeasurementResult, normalize_execution_result
    from .training.module import Module

__all__ = (
    "DistributedExecutionRecord",
    "DistributedExecutionRequest",
    "DistributedExecutor",
    "ExecutionOptions",
    "ExecutionResult",
    "MeasurementResult",
    "Module",
    "RuntimePolicy",
    "normalize_execution_result",
)


def __getattr__(name: str) -> Any:
    # Options alone do not require training, distributed or result adapters.
    if name == "Module":
        return import_module(".training.module", __package__).Module
    if name == "RuntimePolicy":
        return import_module(".policy", __package__).RuntimePolicy
    if name in {"ExecutionResult", "MeasurementResult", "normalize_execution_result"}:
        return getattr(import_module(".results", __package__), name)
    if name in {
        "DistributedExecutionRecord",
        "DistributedExecutionRequest",
        "DistributedExecutor",
    }:
        return getattr(import_module(".distributed.protocols", __package__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
