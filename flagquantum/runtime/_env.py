"""Shared parsing for environment variables."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import overload

_Env = Mapping[str, str | None]


def _environment(env: _Env | None) -> _Env:
    return os.environ if env is None else env


def optional_env_int(name: str, *, env: _Env | None = None) -> int | None:
    """Parse an optional integer variable, rejecting non-integer values."""

    raw = _environment(env).get(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def env_int(name: str, default: int = 0, *, env: _Env | None = None) -> int:
    """Parse an integer variable, using ``default`` only when it is unset."""

    value = optional_env_int(name, env=env)
    return int(default) if value is None else value


def env_positive_float(name: str, default: float, *, env: _Env | None = None) -> float:
    """Parse a positive finite float, using ``default`` only when it is unset."""

    raw = _environment(env).get(name)
    if raw is None or not str(raw).strip():
        value = float(default)
        source: object = default
    else:
        source = raw
        try:
            value = float(str(raw).strip())
        except ValueError as exc:
            raise ValueError(
                f"{name} must be positive and finite, got {raw!r}"
            ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {source!r}")
    return value


@overload
def first_env_int(*names: str, default: int, env: _Env | None = None) -> int: ...


@overload
def first_env_int(
    *names: str, default: None = None, env: _Env | None = None
) -> int | None: ...


def first_env_int(
    *names: str, default: int | None = None, env: _Env | None = None
) -> int | None:
    """Return the first present integer variable in priority order."""

    source = _environment(env)
    for name in names:
        value = optional_env_int(name, env=source)
        if value is not None:
            return value
    return default
