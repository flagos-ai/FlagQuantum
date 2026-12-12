"""Shared scalar and batched angle operations for Core operators."""

from typing import Any


def _scale_angle(value: Any, factor: int | float) -> Any:
    """Scale a scalar or each member of a batched angle, preserving its container."""
    if isinstance(value, (list, tuple)):
        return type(value)(_scale_angle(item, factor) for item in value)
    return value * factor
