"""Stable exception contracts for the matrix-product-state backend."""

import math
from collections.abc import Mapping, Sequence
from typing import Any


class NonlocalMPSCompilationError(ValueError):
    """A gate cannot execute through an adjacent rank boundary."""


class MPSFullMaterializationError(RuntimeError):
    """Production rank-local MPS results cannot reconstruct the full state."""


class MPSForwardLifetimeError(RuntimeError):
    """A layer-local forward tensor survived beyond its declared last use."""


class MPSReverseContractError(RuntimeError):
    """The sharded reverse tape, transport, or memory contract is invalid."""


class MPSTrainingError(RuntimeError):
    """A distributed MPS training lifecycle or evidence check failed."""


def add_exception_note(error: BaseException, note: str) -> None:
    """Attach a diagnostic note while supporting Python versions before 3.11."""
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(note)
        return
    existing = getattr(error, "__notes__", None)
    if existing is None:
        notes = []
    elif isinstance(existing, list):
        notes = existing
    else:
        notes = list(existing)
    notes.append(note)
    setattr(error, "__notes__", notes)


def _add_transport_cleanup_note(
    primary: BaseException,
    cleanup: BaseException,
) -> None:
    """Attach a cleanup failure without hiding the forward failure."""
    note = (
        "MPS point-to-point transport drain also failed: "
        f"{type(cleanup).__name__}: {cleanup}"
    )
    add_exception_note(primary, note)


def _validate_forward_errors(
    truncation_records: Sequence[Mapping[str, Any]],
    global_error_budget: float | None,
    error_budget_policy: str,
    truncation_gradient_policy: str,
) -> None:
    """Enforce the error contract after all owners have reported their splits."""
    truncation_error = sum(
        float(record["discarded_weight"]) for record in truncation_records
    )
    # Require a measured in-budget total. A NaN would evade a simple
    # greater-than comparison and contradict the summary.
    if (
        global_error_budget is not None
        and not truncation_error <= global_error_budget
        and error_budget_policy == "enforce"
    ):
        # The refused run states which boundary it failed, and `nan > budget` is
        # not a true statement about the value that was read, so the non-finite
        # case says what it is instead of asserting the inequality.
        detail = (
            f"{truncation_error} > {global_error_budget}"
            if math.isfinite(truncation_error)
            else f"{truncation_error} is not a finite truncation error"
        )
        raise RuntimeError(
            f"distributed MPS truncation error exceeded global_error_budget: {detail}"
        )
    # The same reading applies to the exact-gradient policy: `nan > 0` is false,
    # so an unmeasured weight used to satisfy a policy that cannot describe a
    # truncated forward. Only a measured zero is compatible with it.
    if truncation_gradient_policy == "exact" and any(
        not float(record["discarded_weight"]) <= 0 for record in truncation_records
    ):
        raise RuntimeError(
            "exact truncation-gradient policy cannot describe a truncated forward"
        )


__all__ = (
    "MPSForwardLifetimeError",
    "MPSFullMaterializationError",
    "MPSReverseContractError",
    "MPSTrainingError",
    "NonlocalMPSCompilationError",
    "add_exception_note",
)
