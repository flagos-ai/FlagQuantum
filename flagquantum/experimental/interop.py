"""Unstable third-party adapter implementations."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_ADAPTER_NAMES = ("braket", "cirq", "cudaq", "pennylane", "qiskit")
__all__ = _ADAPTER_NAMES


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    if name == "braket":
        return import_module("flagquantum.ecosystem.braket")
    if name == "cirq":
        return import_module("flagquantum.ecosystem.cirq")
    if name == "cudaq":
        return import_module("flagquantum.ecosystem.cudaq")
    if name == "pennylane":
        return import_module("flagquantum.ecosystem.pennylane")
    if name == "qiskit":
        return import_module("flagquantum.ecosystem.qiskit")
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
