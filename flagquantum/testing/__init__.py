"""Published watchdog type locators retained for serialized payloads."""

from typing import Any

from flagquantum.runtime.observability.watchdog import (
    PhaseAwareWatchdog,
    ProgressSnapshot,
    StallDiagnosis,
)

__all__ = ("PhaseAwareWatchdog", "ProgressSnapshot", "StallDiagnosis")


def __getattr__(name: str) -> Any:
    if name == "require_general_mps_capacity":
        from flagquantum_validation import require_general_mps_capacity

        return require_general_mps_capacity
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
