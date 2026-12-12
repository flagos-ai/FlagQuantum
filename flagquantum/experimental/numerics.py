"""Unstable numerical representations and conformance interfaces."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_PUBLIC_NAMES = (
    "execute_split_real_imag_expectation",
    "execute_split_real_imag_statevector",
    "parameter_shift_split_real_imag_gradient",
)
__all__ = _PUBLIC_NAMES


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    return getattr(
        import_module("flagquantum.runtime.executors.statevector.split_real_imag"), name
    )


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
