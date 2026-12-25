"""Stable exception contracts for the matrix-product-state backend."""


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
    error.__notes__ = notes


__all__ = (
    "MPSForwardLifetimeError",
    "MPSFullMaterializationError",
    "MPSReverseContractError",
    "MPSTrainingError",
    "NonlocalMPSCompilationError",
    "add_exception_note",
)
