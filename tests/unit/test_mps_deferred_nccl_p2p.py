"""Deferred-wait NCCL transport contracts and failure handling."""

from __future__ import annotations

import gc
import weakref
from dataclasses import dataclass, field
from datetime import timedelta

import pytest
import torch

import flagquantum.runtime.executors.mps.deferred_nccl_p2p as deferred
from flagquantum.runtime.executors.mps.deferred_nccl_p2p import (
    DeferredNcclMPSTensorTransport,
)

pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class _Operation:
    kind: object
    tensor: torch.Tensor
    peer: int


@dataclass
class _FakeWork:
    outcomes: list[object] = field(default_factory=lambda: [True])
    waits: list[object] = field(default_factory=list)

    def wait(self, *, timeout: object = None) -> bool:
        self.waits.append(timeout)
        outcome = self.outcomes.pop(0) if self.outcomes else True
        if isinstance(outcome, BaseException):
            raise outcome
        return bool(outcome)


def _install_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        deferred.dist,
        "P2POp",
        lambda kind, tensor, peer: _Operation(kind, tensor, peer),
    )


def test_send_enqueues_without_waiting_and_retains_tensor_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)
    works = [_FakeWork(), _FakeWork()]
    references: list[weakref.ReferenceType[torch.Tensor]] = []
    operations: list[tuple[object, int, tuple[int, ...], torch.dtype]] = []

    def enqueue(batch: list[_Operation]) -> list[_FakeWork]:
        operations.extend(
            (item.kind, item.peer, tuple(item.tensor.shape), item.tensor.dtype)
            for item in batch
        )
        references.extend(weakref.ref(item.tensor) for item in batch)
        return works

    monkeypatch.setattr(deferred.dist, "batch_isend_irecv", enqueue)
    transport = DeferredNcclMPSTensorTransport(timeout_seconds=2.5)
    tensor = (
        torch.arange(12, dtype=torch.float32)
        .to(torch.complex64)
        .reshape(3, 4)
        .transpose(0, 1)
    )
    expected_shape = tuple(tensor.shape)
    expected_bytes = tensor.numel() * tensor.element_size()

    transport.send(tensor, dst=3)
    del tensor
    gc.collect()

    assert [work.waits for work in works] == [[], []]
    assert transport.pending_send_count == 1
    assert transport.stats().messages_enqueued == 1
    assert transport.stats().bytes_enqueued == expected_bytes
    assert operations == [
        (deferred.dist.isend, 3, (1 + len(expected_shape),), torch.int64),
        (deferred.dist.isend, 3, (12,), torch.complex64),
    ]
    assert all(reference() is not None for reference in references)

    transport.drain()
    gc.collect()

    assert [work.waits for work in works] == [
        [timedelta(seconds=2.5)],
        [timedelta(seconds=2.5)],
    ]
    assert transport.pending_send_count == 0
    assert transport.stats().messages_drained == 1
    assert transport.stats().drain_count == 1
    assert all(reference() is None for reference in references)


def test_receive_restores_shape_and_dtype_and_joins_on_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)
    expected = (
        torch.arange(6, dtype=torch.float32).to(torch.complex64).reshape(2, 3) + 2j
    )
    operations: list[_Operation] = []
    works: list[_FakeWork] = []

    def enqueue(batch: list[_Operation]) -> list[_FakeWork]:
        operation = batch[0]
        operations.append(operation)
        if operation.kind is deferred.dist.irecv:
            if len(operations) == 1:
                operation.tensor.copy_(torch.tensor([-1, 2, 3], dtype=torch.int64))
            else:
                operation.tensor.copy_(expected.reshape(-1))
        work = _FakeWork()
        works.append(work)
        return [work]

    monkeypatch.setattr(deferred.dist, "batch_isend_irecv", enqueue)
    transport = DeferredNcclMPSTensorTransport(timeout_seconds=4.0)

    received = transport.receive(
        src=1,
        reference=torch.empty((2, 3), dtype=torch.complex64),
    )

    assert torch.equal(received, expected)
    assert received.shape == expected.shape
    assert received.dtype == expected.dtype
    assert [operation.kind for operation in operations] == [
        deferred.dist.irecv,
        deferred.dist.irecv,
    ]
    assert [work.waits for work in works] == [
        [timedelta(seconds=4.0)],
        [timedelta(seconds=4.0)],
    ]
    assert transport.stats().messages_received == 1
    assert (
        transport.stats().bytes_received == expected.numel() * expected.element_size()
    )


def test_drain_is_reusable_and_waits_for_each_send_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)
    works: list[_FakeWork] = []

    def enqueue(batch: list[_Operation]) -> list[_FakeWork]:
        assert len(batch) == 2
        created = [_FakeWork(), _FakeWork()]
        works.extend(created)
        return created

    monkeypatch.setattr(deferred.dist, "batch_isend_irecv", enqueue)
    transport = DeferredNcclMPSTensorTransport()

    transport.send(torch.ones((2,), dtype=torch.complex64), dst=1)
    transport.drain()
    transport.drain()
    transport.send(torch.ones((2,), dtype=torch.complex64), dst=1)
    transport.drain()

    assert all(len(work.waits) == 1 for work in works)
    assert transport.stats().messages_enqueued == 2
    assert transport.stats().messages_drained == 2
    assert transport.stats().drain_count == 3


def test_send_accepts_a_coalesced_work_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)
    work = _FakeWork()
    monkeypatch.setattr(
        deferred.dist,
        "batch_isend_irecv",
        lambda batch: [work],
    )
    transport = DeferredNcclMPSTensorTransport(timeout_seconds=3.0)

    transport.send(torch.ones((2, 3), dtype=torch.complex64), dst=1)
    assert work.waits == []
    transport.drain()

    assert work.waits == [timedelta(seconds=3.0)]
    assert transport.stats().messages_enqueued == 1
    assert transport.stats().messages_drained == 1


def test_drain_translates_timeout_and_wait_failures_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)
    works = [
        [
            _FakeWork(outcomes=[RuntimeError("first wait failed")]),
            _FakeWork(outcomes=[False]),
        ],
        [_FakeWork(outcomes=[False]), _FakeWork()],
    ]
    references: list[weakref.ReferenceType[torch.Tensor]] = []

    def enqueue(batch: list[_Operation]) -> list[_FakeWork]:
        references.extend(weakref.ref(item.tensor) for item in batch)
        return works.pop(0)

    monkeypatch.setattr(deferred.dist, "batch_isend_irecv", enqueue)
    transport = DeferredNcclMPSTensorTransport(timeout_seconds=1.25)
    transport.send(torch.ones((2, 3), dtype=torch.complex64), dst=2)
    transport.send(torch.ones((2, 3), dtype=torch.complex64), dst=2)

    with pytest.raises(RuntimeError, match="first wait failed") as caught:
        transport.drain()

    gc.collect()
    assert all(reference() is not None for reference in references)
    assert any("timeout_seconds=1.25" in note for note in caught.value.__notes__)
    assert transport.stats().drain_count == 1
    assert transport.stats().messages_drained == 0
    with pytest.raises(RuntimeError, match="after a deferred NCCL transport failure"):
        transport.drain()


def test_receive_rejects_an_invalid_descriptor_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)

    def enqueue(batch: list[_Operation]) -> list[_FakeWork]:
        batch[0].tensor.copy_(torch.tensor([0, 2], dtype=torch.int64))
        return [_FakeWork()]

    monkeypatch.setattr(deferred.dist, "batch_isend_irecv", enqueue)
    transport = DeferredNcclMPSTensorTransport()

    with pytest.raises(RuntimeError, match="invalid sequence marker"):
        transport.receive(
            src=1,
            reference=torch.empty((1,), dtype=torch.complex64),
        )

    assert transport.stats().messages_received == 0
    with pytest.raises(RuntimeError, match="after a deferred NCCL transport failure"):
        transport.send(torch.ones((1,), dtype=torch.complex64), dst=1)


def test_empty_send_handle_list_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)
    monkeypatch.setattr(
        deferred.dist,
        "batch_isend_irecv",
        lambda batch: [],
    )
    transport = DeferredNcclMPSTensorTransport()

    with pytest.raises(RuntimeError, match="returned no work handles"):
        transport.send(torch.ones((1,), dtype=torch.complex64), dst=1)

    assert transport.pending_send_count == 0
    assert transport.stats().messages_enqueued == 0
    with pytest.raises(RuntimeError, match="after a deferred NCCL transport failure"):
        transport.receive(
            src=1,
            reference=torch.ones((1,), dtype=torch.complex64),
        )


def test_empty_receive_handle_list_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)
    monkeypatch.setattr(
        deferred.dist,
        "batch_isend_irecv",
        lambda batch: [],
    )
    transport = DeferredNcclMPSTensorTransport()

    with pytest.raises(RuntimeError, match="returned no work handles"):
        transport.receive(
            src=1,
            reference=torch.ones((1,), dtype=torch.complex64),
        )

    assert transport.stats().messages_received == 0
    with pytest.raises(RuntimeError, match="after a deferred NCCL transport failure"):
        transport.send(torch.ones((1,), dtype=torch.complex64), dst=1)


def test_enqueue_errors_are_wrapped_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)

    def fail(batch: list[_Operation]) -> list[_FakeWork]:
        del batch
        raise RuntimeError("injected enqueue failure")

    monkeypatch.setattr(deferred.dist, "batch_isend_irecv", fail)
    transport = DeferredNcclMPSTensorTransport()

    with pytest.raises(RuntimeError, match="send enqueue failed") as caught:
        transport.send(torch.ones((1,), dtype=torch.complex64), dst=1)

    assert "injected enqueue failure" in str(caught.value.__cause__)
    with pytest.raises(RuntimeError, match="after a deferred NCCL transport failure"):
        transport.drain()


def test_cpu_paths_never_touch_cuda_stream_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_operations(monkeypatch)

    def forbidden(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("CPU transport touched CUDA stream state")

    monkeypatch.setattr(deferred.torch.cuda, "Stream", forbidden)
    monkeypatch.setattr(deferred.torch.cuda, "current_stream", forbidden)
    monkeypatch.setattr(
        deferred.dist,
        "batch_isend_irecv",
        lambda batch: [_FakeWork() for _ in batch],
    )
    transport = DeferredNcclMPSTensorTransport()

    transport.send(torch.ones((2,), dtype=torch.complex64), dst=1)
    transport.drain()


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("send", "non-negative rank"),
        ("receive", "non-negative rank"),
    ],
)
@pytest.mark.parametrize("peer", [-1, True])
def test_invalid_peer_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    message: str,
    peer: object,
) -> None:
    _install_operations(monkeypatch)
    monkeypatch.setattr(
        deferred.dist,
        "batch_isend_irecv",
        lambda batch: pytest.fail("invalid peer reached batch enqueue"),
    )
    transport = DeferredNcclMPSTensorTransport()

    with pytest.raises(ValueError, match=message):
        if operation == "send":
            transport.send(torch.ones((1,)), dst=peer)  # type: ignore[arg-type]
        else:
            transport.receive(
                src=peer,  # type: ignore[arg-type]
                reference=torch.ones((1,)),
            )


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan"), True])
def test_invalid_timeout_is_rejected(timeout: object) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        DeferredNcclMPSTensorTransport(timeout_seconds=timeout)  # type: ignore[arg-type]


def test_boundary_batch_eligibility_covers_all_ranks_and_invalid_values() -> None:
    transport = DeferredNcclMPSTensorTransport()

    assert transport.can_pipeline_boundary_batch(
        tensor_bytes=64,
        world_size=16,
        rank=15,
        local_world_size=8,
        include_cross_host=True,
    )
    assert transport.can_pipeline_boundary_batch(
        tensor_bytes=64,
        world_size=2,
        rank=1,
        local_world_size=None,
    )
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=0,
        world_size=16,
        rank=0,
        local_world_size=8,
    )
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=64,
        world_size=1,
        rank=0,
    )
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=64,
        world_size=16,
        rank=16,
        local_world_size=8,
    )
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=64,
        world_size=16,
        rank=0,
        local_world_size=7,
    )
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=True,  # type: ignore[arg-type]
        world_size=16,
        rank=0,
        local_world_size=8,
    )
