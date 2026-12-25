"""Lifecycle and routing tests for the CUDA IPC local exchange."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import torch

from flagquantum.runtime.executors.mps.cuda_ipc_contract import (
    CudaIpcCleanupError,
    CudaIpcDeadlineError,
    CudaIpcExchangeError,
    CudaIpcRuntimeError,
)
from flagquantum.runtime.executors.mps.cuda_ipc_exchange import CudaIpcExchangeStats
from flagquantum.runtime.executors.mps.cuda_ipc_local_exchange import (
    CudaIpcLocalExchange,
)
from flagquantum.runtime.executors.mps.cuda_ipc_p2p import (
    CUDA_IPC_TENSOR_PRIMITIVE,
    CudaIpcMPSTensorTransport,
)
from flagquantum.runtime.executors.mps.cuda_ipc_tensor import (
    CudaIpcTensorExchangeStats,
)

pytestmark = pytest.mark.unit


def _tensor_stats() -> CudaIpcTensorExchangeStats:
    return CudaIpcTensorExchangeStats(
        logical_messages_sent=0,
        logical_messages_received=0,
        payload_bytes_sent=0,
        payload_bytes_received=0,
        chunks_sent=0,
        chunks_received=0,
        maximum_message_bytes=0,
    )


def _exchange_stats() -> CudaIpcExchangeStats:
    return CudaIpcExchangeStats(
        payloads_sent=0,
        payloads_received=0,
        payload_bytes_sent=0,
        payload_bytes_received=0,
        acknowledgements_sent=0,
        acknowledgements_received=0,
        backpressure_waits=0,
        host_wait_seconds=0.0,
    )


@dataclass
class _FakeFallback:
    communication_primitive: str = "test.fallback"
    sent: list[tuple[torch.Tensor, int]] = field(default_factory=list)
    received: list[torch.Tensor] = field(default_factory=list)

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        self.sent.append((tensor, dst))

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        del src
        return self.received.pop(0).to(reference.device)


class _FakeLink:
    def __init__(
        self,
        events: list[str],
        *,
        stream_signals_enabled: bool = False,
        drain_error: Exception | None = None,
        finish_error: Exception | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self.events = events
        self.stream_signals_enabled = stream_signals_enabled
        self.drain_error = drain_error
        self.finish_error = finish_error
        self.close_error = close_error
        self.sent: list[tuple[torch.Tensor, float | None]] = []
        self.received: list[torch.Tensor] = []
        self.receive_calls: list[tuple[torch.device | str, float | None]] = []
        self.drains = 0
        self.finishes = 0
        self.closes = 0

    def send(
        self,
        tensor: torch.Tensor,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self.events.append("send")
        self.sent.append((tensor, timeout_seconds))

    def receive(
        self,
        *,
        device: torch.device | str,
        timeout_seconds: float | None = None,
    ) -> torch.Tensor:
        self.events.append("receive")
        self.receive_calls.append((device, timeout_seconds))
        return self.received.pop(0).to(device)

    def drain(self) -> None:
        self.events.append("drain")
        self.drains += 1
        if self.drain_error is not None:
            raise self.drain_error

    def finish(self) -> None:
        self.events.append("finish")
        self.finishes += 1
        if self.finish_error is not None:
            raise self.finish_error

    def close(self) -> None:
        self.events.append("close")
        self.closes += 1
        if self.close_error is not None:
            raise self.close_error

    def stats(self) -> CudaIpcTensorExchangeStats:
        return _tensor_stats()

    def exchange_stats(self) -> CudaIpcExchangeStats:
        return _exchange_stats()


def test_constructor_validates_links_and_configuration() -> None:
    link = _FakeLink([])

    with pytest.raises(ValueError, match="positive and finite"):
        CudaIpcLocalExchange({1: link}, timeout_seconds=0)
    with pytest.raises(ValueError, match="positive and finite"):
        CudaIpcLocalExchange({1: link}, timeout_seconds=float("nan"))
    with pytest.raises(TypeError, match="mapping"):
        CudaIpcLocalExchange([(1, link)])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        CudaIpcLocalExchange({})
    with pytest.raises(ValueError, match="non-negative integers"):
        CudaIpcLocalExchange({True: link})
    with pytest.raises(ValueError, match="non-negative integers"):
        CudaIpcLocalExchange({-1: link})
    with pytest.raises(TypeError, match="must define send"):
        CudaIpcLocalExchange({1: object()})


def test_transport_routes_local_ipc_and_remote_fallback_with_timeout() -> None:
    events: list[str] = []
    left = _FakeLink(events)
    right = _FakeLink(events, stream_signals_enabled=True)
    fallback = _FakeFallback()
    exchange = CudaIpcLocalExchange(
        {4: right, 1: left},
        timeout_seconds=9.5,
    )
    route = exchange.transport(fallback)
    sent = torch.ones(4, dtype=torch.complex64)
    received = torch.full((4,), 3.0, dtype=torch.complex64)
    right.received.append(received)
    fallback_tensor = torch.full((2,), 2.0, dtype=torch.complex64)
    fallback.received.append(fallback_tensor)

    route.send(sent, dst=1)
    received_ipc = route.receive(src=4, reference=sent)
    route.send(sent, dst=6)
    received_fallback = route.receive(src=7, reference=sent)

    assert isinstance(route, CudaIpcMPSTensorTransport)
    assert route.ipc_peer_ranks == (1, 4)
    assert left.sent == [(sent, 9.5)]
    assert right.receive_calls == [(sent.device, 9.5)]
    assert torch.equal(received_ipc, received)
    assert fallback.sent == [(sent, 6)]
    assert torch.equal(received_fallback, fallback_tensor)
    stats = route.stats()
    assert stats.cuda_ipc_messages_sent == 1
    assert stats.cuda_ipc_messages_received == 1
    assert stats.fallback_messages_sent == 1
    assert stats.fallback_messages_received == 1
    assert stats.drain_count == 0
    assert route.communication_primitive == (
        f"{CUDA_IPC_TENSOR_PRIMITIVE}+{fallback.communication_primitive}"
    )
    snapshot = exchange.stats()
    assert snapshot.peers == (1, 4)
    assert snapshot.state == "open"
    assert snapshot.drain_count == 0
    assert exchange.stream_signals_enabled() == {1: False, 4: True}


def test_transport_is_reused_while_fallback_provider_identity_is_unchanged() -> None:
    exchange = CudaIpcLocalExchange({1: _FakeLink([])})
    first_fallback = _FakeFallback()
    second_fallback = _FakeFallback()

    first = exchange.transport(first_fallback)
    assert exchange.transport(first_fallback) is first
    second = exchange.transport(second_fallback)
    assert second is not first
    assert exchange.stats().state == "open"


def test_drain_is_reusable_and_transport_drain_reaches_each_link() -> None:
    events: list[str] = []
    first = _FakeLink(events)
    second = _FakeLink(events)
    exchange = CudaIpcLocalExchange({2: second, 1: first})

    exchange.drain()
    transport = exchange.transport(_FakeFallback())
    transport.drain()
    transport.drain()

    assert first.drains == second.drains == 3
    assert exchange.stats().drain_count == 1
    assert transport.stats().drain_count == 2
    assert exchange.stats().state == "open"


def test_finish_and_close_are_idempotent_and_reject_later_use() -> None:
    events: list[str] = []
    link = _FakeLink(events)
    exchange = CudaIpcLocalExchange({2: link})
    transport = exchange.transport(_FakeFallback())

    exchange.finish()
    exchange.finish()
    assert exchange.stats().state == "finished"
    assert link.finishes == 1
    with pytest.raises(CudaIpcExchangeError, match="after finish"):
        exchange.transport(_FakeFallback())

    exchange.close()
    exchange.close()
    assert exchange.stats().state == "closed"
    assert link.closes == 1
    with pytest.raises(CudaIpcExchangeError, match="after close"):
        exchange.drain()
    # A transport acquired before shutdown still exposes its own reusable drain.
    transport.drain()


def test_drain_attempts_every_link_and_fails_closed() -> None:
    events: list[str] = []
    first = _FakeLink(
        events,
        drain_error=CudaIpcDeadlineError("first drain timeout"),
    )
    second = _FakeLink(
        events,
        drain_error=RuntimeError("second drain failure"),
    )
    exchange = CudaIpcLocalExchange({1: first, 2: second})

    with pytest.raises(CudaIpcDeadlineError, match="first drain timeout") as caught:
        exchange.drain()

    assert first.drains == second.drains == 1
    assert exchange.stats().state == "failed"
    assert exchange.stats().drain_count == 1
    notes = getattr(caught.value, "__notes__", ())
    assert any("peer=2" in note and "RuntimeError" in note for note in notes)
    with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
        exchange.drain()
    with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
        exchange.finish()


def test_finish_attempts_every_link_and_wraps_primary_failure() -> None:
    events: list[str] = []
    first = _FakeLink(events, finish_error=RuntimeError("first finish"))
    second = _FakeLink(events, finish_error=RuntimeError("second finish"))
    exchange = CudaIpcLocalExchange({1: first, 2: second})

    with pytest.raises(CudaIpcRuntimeError, match="peer=1 finish failed") as caught:
        exchange.finish()

    assert first.finishes == second.finishes == 1
    assert exchange.stats().state == "failed"
    notes = getattr(caught.value, "__notes__", ())
    assert any("peer=2" in note and "second finish" in note for note in notes)


def test_close_attempts_every_link_and_replays_aggregate_cleanup_error() -> None:
    events: list[str] = []
    first = _FakeLink(events, close_error=RuntimeError("first close"))
    second = _FakeLink(events, close_error=RuntimeError("second close"))
    exchange = CudaIpcLocalExchange({1: first, 2: second})

    with pytest.raises(CudaIpcCleanupError) as caught:
        exchange.close()

    assert first.closes == second.closes == 1
    assert len(caught.value.failures) == 2
    assert "peer=1" in caught.value.failures[0]
    assert "peer=2" in caught.value.failures[1]
    with pytest.raises(CudaIpcCleanupError) as repeated:
        exchange.close()
    assert repeated.value is caught.value


def test_context_manager_finishes_on_success_and_keeps_caller_error() -> None:
    events: list[str] = []
    link = _FakeLink(events)
    with CudaIpcLocalExchange({1: link}) as exchange:
        assert exchange.stats().state == "open"
    assert link.finishes == link.closes == 1
    assert exchange.stats().state == "closed"

    cleanup = _FakeLink(
        events,
        close_error=RuntimeError("cleanup failed"),
    )
    failure = RuntimeError("caller failed")
    with pytest.raises(RuntimeError) as caught, CudaIpcLocalExchange({1: cleanup}):
        raise failure
    assert caught.value is failure
    assert cleanup.finishes == 0
    assert cleanup.closes == 1
    assert any("cleanup failed" in note for note in getattr(failure, "__notes__", ()))
