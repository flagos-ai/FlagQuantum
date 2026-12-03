"""Explicitly unstable FlagQuantum APIs with no compatibility guarantee.

Experimental capabilities are grouped by domain. Feature symbols are not
re-exported here so discovery stays small and ownership remains clear.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = (
    "artifacts",
    "distributed",
    "dynamic",
    "execution",
    "interop",
    "mps",
    "numerics",
    "planning",
    "simulation",
)


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}; "
            "use a domain namespace such as experimental.dynamic or "
            "experimental.distributed"
        )
    if name == "artifacts":
        return import_module("flagquantum.experimental.artifacts")
    if name == "distributed":
        return import_module("flagquantum.experimental.distributed")
    if name == "dynamic":
        return import_module("flagquantum.experimental.dynamic")
    if name == "execution":
        return import_module("flagquantum.experimental.execution")
    if name == "interop":
        return import_module("flagquantum.experimental.interop")
    if name == "mps":
        return import_module("flagquantum.experimental.mps")
    if name == "numerics":
        return import_module("flagquantum.experimental.numerics")
    if name == "planning":
        return import_module("flagquantum.experimental.planning")
    if name == "simulation":
        return import_module("flagquantum.experimental.simulation")
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
