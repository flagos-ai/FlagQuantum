"""Experimental mixed-circuit controls, separate from the stable option schema."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..errors import ValidationError
from .options import (
    EXECUTION_OPTIONS_SCHEMA,
    ExecutionOptions,
    _validate_optional_integer,
)

_SCHEMA = "flagquantum.qudit_options"


@dataclass(frozen=True, slots=True)
class QuditOptions(ExecutionOptions):
    """Select an engine and optionally bound pure-state MPS truncation."""

    method: str | None = "auto"
    max_bond: int | None = None
    max_trace_distance: float | None = None

    def __post_init__(self) -> None:
        ExecutionOptions.__post_init__(self)
        _validate_optional_integer("max_bond", self.max_bond, minimum=1)
        t = self.max_trace_distance
        if t is not None and (type(t) not in (int, float) or not 0 <= t <= 1):
            raise ValidationError("max_trace_distance must be in [0, 1]")
        if (self.max_bond is not None or t is not None) and (
            not self.allow_approximate or self.method not in ("mps", "auto")
        ):
            raise ValidationError(
                "Truncation controls require allow_approximate=True and method='mps' or 'auto'"
            )

    def to_dict(self) -> dict[str, object]:
        return {**ExecutionOptions.to_dict(self), "schema": _SCHEMA}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> QuditOptions:
        if payload.get("schema") != _SCHEMA:
            raise ValidationError("Invalid qudit options schema")
        options = super(QuditOptions, cls).from_dict(
            {**payload, "schema": EXECUTION_OPTIONS_SCHEMA}
        )
        assert isinstance(options, cls)
        return options


def read_options(payload: Mapping[str, Any]) -> ExecutionOptions:
    if isinstance(payload, Mapping) and payload.get("schema") == _SCHEMA:
        return QuditOptions.from_dict(payload)
    return ExecutionOptions.from_dict(payload)
