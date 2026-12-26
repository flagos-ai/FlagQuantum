"""Request-scoped failure handling for the Triton MPS QR routes."""

from __future__ import annotations

import weakref

import pytest
import torch

from flagquantum.simulation.kernels.triton.mps.qr_validation import (
    _defer_qr_validation,
    _native_qr_only,
    _native_qr_only_scope,
    _QRValidation,
    _record_qr_invalid,
    _run_with_native_qr_retry,
)
from flagquantum.simulation.mps import entrypoints

pytestmark = pytest.mark.unit


def test_deferred_flags_are_recorded_without_an_immediate_decision() -> None:
    with _defer_qr_validation() as validation:
        assert not _record_qr_invalid(torch.tensor([0, 1], dtype=torch.int32))
        assert not _native_qr_only()
        assert validation.read_invalid()
        assert not validation.read_invalid()
    assert _record_qr_invalid(torch.tensor([0, 1], dtype=torch.int32))


def test_native_scope_rejects_qr_before_flag_recording() -> None:
    with _native_qr_only_scope():
        assert _native_qr_only()
        assert _record_qr_invalid(torch.tensor([0], dtype=torch.int32))
    assert not _native_qr_only()


def test_invalid_flag_replays_the_complete_operation_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_read = _QRValidation.read_invalid
    reads = 0

    def read(instance: _QRValidation) -> bool:
        nonlocal reads
        reads += 1
        return original_read(instance)

    monkeypatch.setattr(_QRValidation, "read_invalid", read)
    events: list[str] = []

    def operation() -> str:
        assert not _native_qr_only()
        assert not _record_qr_invalid(torch.tensor([0, 1], dtype=torch.int32))
        events.append("deferred")
        return "discarded"

    def restart() -> str:
        assert _native_qr_only()
        assert _record_qr_invalid(torch.tensor([0], dtype=torch.int32))
        events.append("native")
        return "result"

    result = _run_with_native_qr_retry(operation, restart, defer=True)
    assert result == "result"
    assert events == ["deferred", "native"]
    assert reads == 1


def test_discarded_result_is_released_before_native_replay() -> None:
    class Discarded:
        pass

    discarded: list[weakref.ReferenceType[object]] = []

    def operation() -> object:
        result = Discarded()
        discarded.append(weakref.ref(result))
        assert not _record_qr_invalid(torch.tensor([1], dtype=torch.int32))
        return result

    def restart() -> str:
        assert discarded[0]() is None
        return "result"

    assert _run_with_native_qr_retry(operation, restart, defer=True) == "result"


def test_invalid_flag_before_an_exception_still_replays() -> None:
    events: list[str] = []

    def operation() -> str:
        events.append("deferred")
        assert not _record_qr_invalid(torch.tensor([1], dtype=torch.int32))
        raise RuntimeError("execution stopped after the kernel")

    def restart() -> str:
        assert _native_qr_only()
        events.append("native")
        return "result"

    assert _run_with_native_qr_retry(operation, restart, defer=True) == "result"
    assert events == ["deferred", "native"]


def test_unrelated_exception_is_not_retried() -> None:
    error = RuntimeError("unrelated failure")
    restarted = False

    def operation() -> str:
        raise error

    def restart() -> str:
        nonlocal restarted
        restarted = True
        return "result"

    with pytest.raises(RuntimeError) as raised:
        _run_with_native_qr_retry(operation, restart, defer=True)
    assert raised.value is error
    assert not restarted


def test_failed_flag_read_preserves_the_original_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = ValueError("original failure")
    restarted = False

    def unreadable(instance: _QRValidation) -> bool:
        del instance
        raise RuntimeError("pending device work failed")

    monkeypatch.setattr(_QRValidation, "read_invalid", unreadable)

    def operation() -> str:
        raise error

    def restart() -> str:
        nonlocal restarted
        restarted = True
        return "result"

    with pytest.raises(ValueError) as raised:
        _run_with_native_qr_retry(operation, restart, defer=True)
    assert raised.value is error
    assert not restarted


def test_disabling_deferral_preserves_immediate_failure_semantics() -> None:
    restarted = False

    def operation() -> str:
        assert _record_qr_invalid(torch.tensor([0, 1], dtype=torch.int32))
        return "result"

    def restart() -> str:
        nonlocal restarted
        restarted = True
        return "discarded"

    assert _run_with_native_qr_retry(operation, restart, defer=False) == "result"
    assert not restarted


def test_run_mps_restarts_from_a_fresh_state_after_invalid_qr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flagquantum as fq

    attempts: list[torch.Tensor] = []

    def fake_run_local_mps(
        ir: object,
        mps: object,
        **kwargs: object,
    ) -> object:
        del ir, kwargs
        assert hasattr(mps, "tensors")
        tensors = mps.tensors
        attempts.append(tensors)
        if len(attempts) == 1:
            assert not _native_qr_only()
            assert not _record_qr_invalid(torch.tensor([1], dtype=torch.int32))
            tensors[0].fill_(7)
        else:
            assert _native_qr_only()
            assert bool(tensors[0][:, 0, 0, 0].eq(1).all())
            assert not bool(tensors[0].eq(7).any())
        return mps

    monkeypatch.setattr(entrypoints, "run_local_mps", fake_run_local_mps)
    with torch.no_grad():
        result = entrypoints.run_mps(fq.Circuit(2, device="cpu"), device="cpu")

    assert len(attempts) == 2
    assert result.tensors is attempts[1]
    assert result.tensors is not attempts[0]
    assert bool(attempts[0][0].eq(7).all())


def test_run_mps_keeps_autograd_execution_outside_the_retry_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flagquantum as fq

    attempts = 0

    def fake_run_local_mps(
        ir: object,
        mps: object,
        **kwargs: object,
    ) -> object:
        nonlocal attempts
        del ir, kwargs
        attempts += 1
        assert not _native_qr_only()
        assert _record_qr_invalid(torch.tensor([1], dtype=torch.int32))
        return mps

    monkeypatch.setattr(entrypoints, "run_local_mps", fake_run_local_mps)
    entrypoints.run_mps(fq.Circuit(2, device="cpu"), device="cpu")
    assert attempts == 1
