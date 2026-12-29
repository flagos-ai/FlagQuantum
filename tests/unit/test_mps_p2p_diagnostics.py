import datetime
from contextlib import nullcontext

import pytest
import torch

from flagquantum.runtime.executors.mps import reverse_transport, transport

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("fail_work", [False, True])
def test_overlap_joins_communication_after_callback(
    monkeypatch: pytest.MonkeyPatch, fail_work: bool
) -> None:
    events: list[str] = []

    class Stream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_stream(self, other: object) -> None:
            events.append(f"{self.name}:join")

    class Work:
        def wait(self, *, timeout: datetime.timedelta) -> bool:
            events.append("wait")
            return True

    p2p_stream = Stream("p2p")
    current_stream = Stream("current")
    monkeypatch.setattr(transport, "_MPS_P2P_STREAMS", {("cuda", 0): p2p_stream})
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    monkeypatch.setattr(
        transport.torch.cuda, "current_stream", lambda device: current_stream
    )
    monkeypatch.setattr(transport.torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(
        transport.dist, "batch_isend_irecv", lambda operations: [Work(), Work()]
    )

    def local_work() -> None:
        events.append("work")
        if fail_work:
            raise ValueError("local computation failed")

    expected_error = pytest.raises(ValueError, match="local computation failed")
    with expected_error if fail_work else nullcontext():
        transport._run_batched_p2p_with_overlap(
            [],
            torch.device("cuda:0"),
            diagnostic="test overlap",
            overlap_work=local_work,
        )
    assert events == ["p2p:join", "work", "wait", "wait", "current:join"]


@pytest.mark.parametrize("seconds", ["nan", "inf", "-inf", "0", "-1"])
def test_mps_p2p_rejects_invalid_timeout(
    monkeypatch: pytest.MonkeyPatch, seconds: str
) -> None:
    monkeypatch.setenv("FLAGQUANTUM_MPS_P2P_TIMEOUT_SECONDS", seconds)
    prefetch = reverse_transport.ReverseLayerHaloPrefetch(
        requests=(),
        buffers=(),
        received={},
        stream=None,
        message_count=0,
        payload_bytes=0,
        intra_node_payload_bytes=0,
        inter_node_payload_bytes=0,
    )
    with pytest.raises(ValueError, match="must be positive and finite"):
        transport._p2p_timeout()
    with pytest.raises(ValueError, match="must be positive and finite"):
        transport._run_batched_p2p_with_overlap(
            [],
            torch.device("cuda:0"),
            diagnostic="invalid configuration",
            overlap_work=lambda: pytest.fail("invalid timeout must stop before work"),
        )
    with pytest.raises(ValueError, match="must be positive and finite"):
        reverse_transport.finish_reverse_layer_halo_prefetch(prefetch)


class _TimedOutWork:
    def wait(self, *, timeout):
        assert timeout == datetime.timedelta(seconds=0.25)
        return False


def test_mps_p2p_timeout_contains_actionable_context(monkeypatch):
    monkeypatch.setenv("FLAGQUANTUM_MPS_P2P_TIMEOUT_SECONDS", "0.25")
    monkeypatch.setattr(
        transport.dist, "batch_isend_irecv", lambda operations: [_TimedOutWork()]
    )
    monkeypatch.setattr(transport.dist, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError) as caught:
        transport._wait_batched_p2p(
            [object()],
            diagnostic="direction=receive,peer=3,sequence=19,tensor_shape=(2, 4)",
        )

    message = str(caught.value)
    assert "MPS P2P timeout" in message
    assert "peer=3" in message
    assert "sequence=19" in message
    assert "tensor_shape=(2, 4)" in message
    assert "process_group=uninitialized" in message


@pytest.mark.parametrize(
    ("cuda", "backend", "seconds", "ready", "sleeps", "known_shape"),
    [
        (False, "nccl", 120, False, 0, False),
        (True, "gloo", 120, False, 0, False),
        (True, "nccl", 0.001, False, 0, False),
        (True, "nccl", 120, True, 1, False),
        (True, "nccl", 120, False, 2, False),
        (True, "nccl", 120, False, 16, True),
        (True, "nccl", 120, True, 1, True),
        (True, "nccl", 0.025, False, 5, True),
        (True, "nccl", 0.001, False, 0, True),
        (True, "gloo", 120, False, 0, True),
        (False, "nccl", 120, False, 0, True),
    ],
)
def test_short_transfer_probe_retains_timed_wait(
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    backend: str,
    seconds: float,
    ready: bool,
    sleeps: int,
    known_shape: bool,
) -> None:
    pauses: list[float] = []
    waits: list[datetime.timedelta] = []
    group = object()

    class Work:
        def is_completed(self) -> bool:
            return ready and bool(pauses)

        def wait(self, *, timeout: datetime.timedelta) -> bool:
            waits.append(timeout)
            return True

    monkeypatch.setenv("FLAGQUANTUM_MPS_P2P_TIMEOUT_SECONDS", str(seconds))
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    monkeypatch.setattr(transport.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        transport.dist, "get_backend", lambda g: backend if g is group else "unknown"
    )
    monkeypatch.setattr(transport.dist, "batch_isend_irecv", lambda ops: [Work()])
    monkeypatch.setattr(transport.time, "monotonic", lambda: len(pauses) * 0.001)
    monkeypatch.setattr(transport.time, "sleep", pauses.append)
    transport._wait_batched_p2p(
        [], diagnostic="probe", process_group=group, cuda=cuda, known_shape=known_shape
    )
    assert pauses == [0.00001 if known_shape else 0.00005] * sleeps
    assert waits == [datetime.timedelta(seconds=seconds)]


def test_adjacent_cut_batch_uses_cuda_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda = torch.device("cuda")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert not reverse_transport.prefer_ordered_cuda_layers(cuda, 2)
    assert reverse_transport.prefer_ordered_cuda_layers(cuda, 4)
    assert reverse_transport.prefer_ordered_cuda_layers(cuda, 8)
    assert not reverse_transport.prefer_ordered_cuda_layers(cuda, 16)
    assert not reverse_transport.prefer_ordered_cuda_layers(torch.device("cpu"), 8)
    assert reverse_transport.adjacent_cut_batch(2, cuda, 8) is None
    assert reverse_transport.adjacent_cut_batch(2, cuda, 16) is not None
    assert reverse_transport.adjacent_cut_batch(1, cuda, 16) is None
    monkeypatch.delenv("LOCAL_WORLD_SIZE")
    monkeypatch.delenv("NPROC_PER_NODE", raising=False)
    assert reverse_transport.adjacent_cut_batch(2, cuda, 16) is None
    assert reverse_transport.adjacent_cut_batch(2, torch.device("cpu"), 4) is not None


@pytest.mark.parametrize("fail", [True, False])
def test_cpu_prefetch_joins_before_consumption(
    monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    from flagquantum.runtime.executors.mps.p2p_transport import _CappedGateTransport

    events: list[str] = []

    class Request:
        def wait(self, *, timeout: datetime.timedelta) -> bool:
            events.append("wait")
            return True

    def start(operations: list[object]) -> list[Request]:
        assert len(operations) == 1
        events.append("receive")
        return [Request()]

    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    monkeypatch.setattr(transport.dist, "P2POp", lambda *args: args)
    monkeypatch.setattr(transport.dist, "batch_isend_irecv", start)
    route = _CappedGateTransport(0, None, 4, 2, 4)
    route.advance(2, boundary=False)
    route.advance(0, boundary=False)
    reference = torch.empty(2, 1, 2, 1, dtype=torch.complex128)
    expected_error = pytest.raises(ValueError, match="split") if fail else nullcontext()
    with expected_error, route.prefetch(1, 2, reference):
        events.append("split")
        if fail:
            raise ValueError("split")
    assert events == ["receive", "split", "wait"]
    if fail:
        assert route._pending is None
    else:
        route.advance(1, boundary=True)
        received = route.receive(src=1, reference=reference)
        assert received.shape == (2, 1, 2, 2)
        assert received.dtype == reference.dtype
        assert route._pending is None
        assert events == ["receive", "split", "wait"]


@pytest.mark.parametrize("first", [True, False])
def test_split_batch_exchange_counts_only_sent_payloads(
    monkeypatch: pytest.MonkeyPatch, first: bool
) -> None:
    events = []
    group = object()
    monkeypatch.setattr(transport, "_resolve_process_group", lambda value: value)
    monkeypatch.setattr(transport, "_peer_global_rank", lambda _, peer: peer + 6)
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    transport.reset_mps_p2p_stats()
    monkeypatch.setattr(transport.dist, "P2POp", lambda *args: args)
    monkeypatch.setattr(
        transport.dist, "batch_isend_irecv", lambda ops: events.extend(ops) or []
    )
    outgoing = torch.empty(2, 8, dtype=torch.complex64)
    incoming = torch.empty(2, 4, dtype=torch.complex64)
    report = torch.empty(3, dtype=torch.float64)
    for diagnostics in (None, report):
        transport._exchange_split_batch(
            outgoing,
            incoming,
            first=first,
            peer=int(first),
            process_group=group,
            diagnostics=diagnostics,
        )
    send, receive = transport.dist.isend, transport.dist.irecv
    pair = [send, receive] if first else [receive, send]
    assert [event[0] for event in events] == pair * 2 + [pair[1]]
    assert all(event[2:] == (6 + int(first), group) for event in events)
    stats = transport.mps_p2p_stats()
    assert stats["physical_message_count"] == stats["static_payload_message_count"] == 5
    assert stats["logical_tensor_count"] == (2 if first else 3)
    assert stats["logical_payload_bytes"] == 2 * outgoing.nbytes + (
        0 if first else report.nbytes
    )
