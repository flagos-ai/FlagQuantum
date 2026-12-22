"""Registry for adaptive parameter samplers.

Derived from ``cotengra/hyperoptimizers/hyper.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class HyperOptLib:
    """Base interface for native hyper-optimization drivers."""

    def setup(
        self,
        methods: Sequence[str],
        space: Mapping[str, Any],
        optimizer: Any = None,
        **kwargs: Any,
    ) -> None:
        raise NotImplementedError

    def get_setting(self) -> dict[str, Any]:
        raise NotImplementedError

    def report_result(
        self,
        setting: Mapping[str, Any],
        trial: Mapping[str, Any],
        score: float,
    ) -> None:
        raise NotImplementedError

    def cleanup(self) -> None:
        pass


_OPTLIB_DEFAULTS: dict[str, dict[str, Any]] = {}
_OPTLIB_FNS: dict[str, type[HyperOptLib]] = {}


def register_hyper_optlib(
    name: str, cls: type[HyperOptLib], defaults: Mapping[str, Any] | None = None
) -> None:
    """Register a sampler class and its default options."""
    _OPTLIB_FNS[name] = cls
    _OPTLIB_DEFAULTS[name] = dict(defaults or {})
