"""Statevector runtime environment configuration."""

from __future__ import annotations

import os

DEFAULT_AUTO_CUT = True
DEFAULT_CUT_GRAPH = True
DEFAULT_CUT_FULL_GRAPH = True
DEFAULT_PAIR_LAYERS = True
DEFAULT_WINDOW_CUT = True
DEFAULT_COMPLEX_CUT = True


def get_bool(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def mode() -> str:
    value = os.getenv("FQ_SV_RUNTIME_MODE", "auto").strip().lower()
    if value not in {"auto", "portable", "max_perf"}:
        raise ValueError("FQ_SV_RUNTIME_MODE must be auto, portable, or max_perf")
    return value


__all__ = (
    "DEFAULT_AUTO_CUT",
    "DEFAULT_COMPLEX_CUT",
    "DEFAULT_CUT_FULL_GRAPH",
    "DEFAULT_CUT_GRAPH",
    "DEFAULT_PAIR_LAYERS",
    "DEFAULT_WINDOW_CUT",
    "get_bool",
    "mode",
)
