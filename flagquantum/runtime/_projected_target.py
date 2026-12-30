"""Validate projected circuit views against their qualified execution targets."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..errors import CapabilityError

if TYPE_CHECKING:
    from ..core.ir.circuit import CircuitIR


def _projected_view(ir: CircuitIR) -> str | None:
    from ..core.ir.circuit import (
        _is_projected_feedback_view,
        _is_projected_sampling_view,
        _is_projected_unitary_view,
    )

    detected = [
        view
        for view, flagged in (
            ("feedback", _is_projected_feedback_view(ir)),
            ("sampling", _is_projected_sampling_view(ir)),
            ("unitary", _is_projected_unitary_view(ir)),
        )
        if flagged
    ]
    if len(detected) > 1:
        raise CapabilityError(
            "compiled circuit has conflicting projected target evidence"
        )
    return detected[0] if detected else None


def _require_qualified_projected_target(
    *,
    view: str,
    compiler: str | None,
    target: str | Mapping[str, Any] | None,
) -> tuple[Any, Any]:
    if compiler not in (None, "flagquantum"):
        raise CapabilityError(
            f"compiled {view} circuit requires the native FlagQuantum compiler"
        )
    if not isinstance(target, str):
        raise CapabilityError(f"compiled {view} circuit requires its qualified target")

    module_name = (
        "flagquantum.runtime.dynamic.projected_execution"
        if view == "feedback"
        else "flagquantum.runtime.projected_static_execution"
    )
    projected = sys.modules.get(module_name)
    if projected is None:
        raise CapabilityError(f"compiled {view} circuit requires its qualified target")
    qualified = (
        projected._resolve_qualified_projected_target(target)
        if view == "feedback"
        else projected._resolve_qualified_projected_static_target(target)
    )
    if qualified is None:
        raise CapabilityError(f"compiled {view} circuit requires its qualified target")
    return projected, qualified
