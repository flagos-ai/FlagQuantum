"""Request-scoped validation for failure-returning Triton MPS QR kernels.

The kernels publish one invalid flag per matrix because a non-finite input or
factor must select the native factorization. Reading every flag immediately
serializes the host with the device once per QR split. During a complete
forward call the flags can instead be retained and reduced once, after which
the discarded attempt is replayed with the Triton QR routes disabled.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Generic, TypeVar

import torch

_Result = TypeVar("_Result")


@dataclass
class _QRValidation:
    native_only: bool = False
    _invalid_flags: list[torch.Tensor] = field(default_factory=list)

    def record(self, invalid: torch.Tensor) -> bool:
        """Return whether the caller must take the immediate native fallback."""
        if self.native_only:
            return True
        self._invalid_flags.append(invalid)
        return False

    def read_invalid(self) -> bool:
        """Reduce retained flags with one host read and clear the collection."""
        flags = self._invalid_flags
        self._invalid_flags = []
        if not flags:
            return False
        combined = torch.cat([flag.reshape(-1) for flag in flags])
        if combined.numel() <= 64:
            return any(combined.tolist())
        return bool(combined.any())


_CURRENT_VALIDATION: ContextVar[_QRValidation | None] = ContextVar(
    "mps_qr_validation",
    default=None,
)


def _record_qr_invalid(invalid: torch.Tensor) -> bool:
    """Return a failure decision or defer its device read to the active scope."""
    validation = _CURRENT_VALIDATION.get()
    if validation is not None:
        return validation.record(invalid)
    if invalid.numel() <= 64:
        return any(invalid.tolist())
    return bool(invalid.any())


def _native_qr_only() -> bool:
    """Whether the current request must avoid every Triton QR route."""
    validation = _CURRENT_VALIDATION.get()
    return validation is not None and validation.native_only


@contextmanager
def _defer_qr_validation() -> Iterator[_QRValidation]:
    """Retain invalid flags until the enclosing forward attempt completes."""
    validation = _QRValidation()
    token = _CURRENT_VALIDATION.set(validation)
    try:
        yield validation
    finally:
        _CURRENT_VALIDATION.reset(token)


@contextmanager
def _native_qr_only_scope() -> Iterator[None]:
    """Disable Triton QR for the duration of a native replay."""
    token = _CURRENT_VALIDATION.set(_QRValidation(native_only=True))
    try:
        yield
    finally:
        _CURRENT_VALIDATION.reset(token)


def _run_with_native_qr_retry(
    operation: Callable[[], _Result],
    restart: Callable[[], _Result],
    *,
    defer: bool,
) -> _Result:
    """Run a forward attempt, replaying natively only after a recorded failure.

    ``restart`` must build a fresh state. The failed attempt may already have
    published non-finite factors, which is safe only because its result is
    discarded before the replay starts.
    """
    if not defer:
        return operation()
    with _defer_qr_validation() as validation:
        try:
            result = operation()
        except Exception:
            try:
                invalid = validation.read_invalid()
            except Exception:
                # Preserve the operation's original failure if the pending
                # device work cannot be reduced.
                invalid = False
            if not invalid:
                raise
        else:
            if not validation.read_invalid():
                return result
            # Release every tensor from the discarded forward before replay.
            del result
    with _native_qr_only_scope():
        return restart()


__all__ = ()
