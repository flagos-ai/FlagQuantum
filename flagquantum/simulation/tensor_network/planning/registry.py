"""Native hyper search driver registry.

Derived from ``cotengra/hyperoptimizers/hyper.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_HYPER_SEARCH_SPACE: dict[str, dict[str, dict[str, Any]]] = {}
_HYPER_CONSTANTS: dict[str, dict[str, Any]] = {}
_PATH_FNS: dict[str, Callable[..., Any]] = {}


def register_hyper_function(
    name: str,
    ssa_func: Callable[..., Any],
    space: dict[str, dict[str, Any]],
    constants: dict[str, Any] | None = None,
) -> None:
    """Register a function returning a tree together with its sampling space."""
    _PATH_FNS[name] = ssa_func
    _HYPER_SEARCH_SPACE[name] = space
    _HYPER_CONSTANTS[name] = {} if constants is None else constants


def list_hyper_functions() -> list[str]:
    return sorted(_PATH_FNS)


def get_hyper_space() -> dict[str, dict[str, dict[str, Any]]]:
    return _HYPER_SEARCH_SPACE


def get_hyper_constants() -> dict[str, dict[str, Any]]:
    return _HYPER_CONSTANTS
