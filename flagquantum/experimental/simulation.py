"""Unstable specialized simulation workflows."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_PUBLIC_NAMES = (
    "IsingBraidProgram",
    "QuditCircuit",
    "QuditOptions",
    "RydbergProgram",
    "run_dmrg",
    "run_tebd",
)
__all__ = _PUBLIC_NAMES


def __getattr__(name: str) -> Any:
    if name == "IsingBraidProgram":
        return getattr(import_module("flagquantum.core.ising"), name)
    if name == "QuditOptions":
        return getattr(import_module("flagquantum.runtime.qudit_options"), name)
    if name == "QuditCircuit":
        return getattr(import_module("flagquantum.simulation.qudit"), name)
    if name == "RydbergProgram":
        return getattr(import_module("flagquantum.core.rydberg"), name)
    if name == "run_dmrg":
        return getattr(import_module("flagquantum.simulation.mps.dmrg"), name)
    if name == "run_tebd":
        return getattr(import_module("flagquantum.simulation.mps.tebd"), name)
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
