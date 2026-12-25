"""CPU integration tests for same-host CUDA IPC bootstrap and routing."""

from __future__ import annotations

import multiprocessing as mp
import socket
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import torch

import flagquantum.runtime.executors.mps.cuda_ipc_bootstrap as cuda_ipc_bootstrap
from flagquantum.runtime.executors.mps.cuda_ipc_bootstrap import (
    CudaIpcBootstrapError,
    CudaIpcSession,
    CudaIpcTransportConfig,
    CudaIpcVisibleDevice,
    _perform_handshake,
    bootstrap_cuda_ipc_local_exchange,
)
from flagquantum.runtime.executors.mps.cuda_ipc_exchange import CudaIpcExchangeStats
from flagquantum.runtime.executors.mps.cuda_ipc_p2p import (
    CudaIpcMPSTensorTransport,
)
from flagquantum.runtime.executors.mps.cuda_ipc_tensor import (
    CudaIpcTensorExchangeStats,
)
from flagquantum.runtime.executors.mps.p2p_transport import TORCH_DISTRIBUTED_P2P

pytestmark = pytest.mark.unit

_EMPTY_STATS = CudaIpcTensorExchangeStats(
    logical_messages_sent=0,
    logical_messages_received=0,
    payload_bytes_sent=0,
    payload_bytes_received=0,
    chunks_sent=0,
    chunks_received=0,
    maximum_message_bytes=0,
)


def _empty_stats() -> CudaIpcTensorExchangeStats:
    return CudaIpcTensorExchangeStats(
        logical_messages_sent=_EMPTY_STATS.logical_messages_sent,
        logical_messages_received=_EMPTY_STATS.logical_messages_received,
        payload_bytes_sent=_EMPTY_STATS.payload_bytes_sent,
        payload_bytes_received=_EMPTY_STATS.payload_bytes_received,
        chunks_sent=_EMPTY_STATS.chunks_sent,
        chunks_received=_EMPTY_STATS.chunks_received,
        maximum_message_bytes=_EMPTY_STATS.maximum_message_bytes,
    )


class _SharedGather:
    """Collective all-gather over shared memory without torch.distributed."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        shared: Any,
        lock: Any,
        barrier: Any,
    ) -> None:
        self._rank = rank
        self._world_size = world_size
        self._shared = shared
        self._lock = lock
        self._barrier = barrier
        self._round = 0

    def __call__(self, payload: Any) -> tuple[Any, ...]:
        round_index = self._round
        with self._lock:
            self._shared[f"{round_index}:{self._rank}"] = payload
        self._barrier.wait(timeout=20)
        with self._lock:
            gathered = tuple(
                self._shared[f"{round_index}:{peer}"]
                for peer in range(self._world_size)
            )
        self._barrier.wait(timeout=20)
        self._round += 1
        return gathered


class _RecordingLink:
    def __init__(
        self, peer: int, peer_device_index: int, control_socket: socket.socket
    ):
        self.peer = peer
        self.peer_device_index = peer_device_index
        self.control_socket = control_socket
        self.drains = 0
        self.finishes = 0
        self.closes = 0
        self.stream_signals_enabled = False

    def send(
        self, tensor: torch.Tensor, *, timeout_seconds: float | None = None
    ) -> None:
        del tensor, timeout_seconds

    def receive(
        self,
        *,
        device: torch.device | str,
        timeout_seconds: float | None = None,
    ) -> torch.Tensor:
        del timeout_seconds
        return torch.zeros((1,), dtype=torch.complex64, device=device)

    def drain(self) -> None:
        self.drains += 1

    def finish(self) -> None:
        self.finishes += 1

    def close(self) -> None:
        self.closes += 1

    def stats(self) -> CudaIpcTensorExchangeStats:
        return _empty_stats()

    def exchange_stats(self) -> CudaIpcExchangeStats:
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


def _bootstrap_worker(
    rank: int,
    world_size: int,
    topology: Mapping[str, Any],
    failing_rank: int | None,
    shared: Any,
    lock: Any,
    barrier: Any,
    result_queue: Any,
) -> None:
    created_links: list[_RecordingLink] = []
    captured_sockets: list[socket.socket] = []
    try:
        visible = tuple(
            CudaIpcVisibleDevice(
                device_index=int(index),
                physical_device_id=str(physical_id),
            )
            for index, physical_id in topology["visible"][rank]
        )
        local_index = int(topology["assigned"][rank])

        def factory(
            local: Any,
            peer: Any,
            control_socket: socket.socket,
        ) -> _RecordingLink:
            del local
            captured_sockets.append(control_socket)
            if failing_rank == rank:
                raise RuntimeError("injected link construction failure")
            link = _RecordingLink(
                peer=int(peer.participant.removeprefix("rank-")),
                peer_device_index=peer.device_index,
                control_socket=control_socket,
            )
            created_links.append(link)
            return link

        try:
            session = bootstrap_cuda_ipc_local_exchange(
                device=local_index,
                visible_devices=visible,
                host_id=str(topology["hosts"][rank]),
                config=CudaIpcTransportConfig(
                    slot_count=1,
                    slot_bytes=64,
                    max_tensor_bytes=64,
                    exchange_timeout_seconds=3.0,
                    setup_timeout_seconds=3.0,
                    poll_interval_seconds=0.001,
                ),
                link_factory=factory,
                gather=_SharedGather(
                    rank,
                    world_size,
                    shared,
                    lock,
                    barrier,
                ),
                rank=rank,
                world_size=world_size,
            )
        except CudaIpcBootstrapError as exc:
            result_queue.put(
                {
                    "rank": rank,
                    "rejected": True,
                    "message": str(exc),
                    "finished": sum(link.finishes for link in created_links),
                    "closed_links": sum(link.closes for link in created_links),
                    "closed_sockets": all(
                        control_socket.fileno() < 0
                        for control_socket in captured_sockets
                    ),
                }
            )
            return

        with session:
            route = session.transport()
            peers = session.ipc_peer_ranks
            peer_devices = {link.peer: link.peer_device_index for link in created_links}
            finishes_before_drain = sum(link.finishes for link in created_links)
            if peers:
                assert isinstance(route, CudaIpcMPSTensorTransport)
                assert route.ipc_peer_ranks == peers
                assert session.transport() is route
                route.drain()
                route.drain()
            else:
                assert route is TORCH_DISTRIBUTED_P2P
            finishes_after_drain = sum(link.finishes for link in created_links)
            drains_after_scopes = sum(link.drains for link in created_links)
            session.drain()
            drains_after_session_drain = sum(link.drains for link in created_links)
            session_drain_count = (
                0 if session.stats() is None else session.stats().drain_count
            )

        result_queue.put(
            {
                "rank": rank,
                "rejected": False,
                "peers": peers,
                "peer_devices": peer_devices,
                "finishes_before_drain": finishes_before_drain,
                "finishes_after_drain": finishes_after_drain,
                "drains_after_scopes": drains_after_scopes,
                "drains_after_session_drain": drains_after_session_drain,
                "session_drain_count": session_drain_count,
                "finished": sum(link.finishes for link in created_links),
                "closed_links": sum(link.closes for link in created_links),
                "closed_sockets": all(
                    control_socket.fileno() < 0 for control_socket in captured_sockets
                ),
            }
        )
    except Exception as exc:
        result_queue.put(
            {
                "rank": rank,
                "rejected": False,
                "worker_error": f"{type(exc).__name__}: {exc}",
            }
        )


def _run_bootstrap_processes(
    topology: Mapping[str, Any],
    *,
    failing_rank: int | None = None,
) -> list[dict[str, Any]]:
    world_size = len(topology["hosts"])
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    with context.Manager() as manager:
        shared = manager.dict()
        lock = context.Lock()
        barrier = context.Barrier(world_size)
        processes = [
            context.Process(
                target=_bootstrap_worker,
                args=(
                    rank,
                    world_size,
                    topology,
                    failing_rank,
                    shared,
                    lock,
                    barrier,
                    result_queue,
                ),
            )
            for rank in range(world_size)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=30)
            assert (
                process.exitcode == 0
            ), f"bootstrap worker {process.pid} failed with exit code {process.exitcode}"
    results = [result_queue.get(timeout=5) for _ in range(world_size)]
    result_queue.close()
    result_queue.join_thread()
    return sorted(results, key=lambda item: int(item["rank"]))


def test_constructor_validates_transport_and_visible_device_configuration() -> None:
    with pytest.raises(ValueError, match="slot_count"):
        CudaIpcTransportConfig(slot_count=0)
    with pytest.raises(ValueError, match="slot_bytes"):
        CudaIpcTransportConfig(slot_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="setup_timeout_seconds"):
        CudaIpcTransportConfig(setup_timeout_seconds=float("inf"))
    with pytest.raises(ValueError, match="piggyback_acknowledgements"):
        CudaIpcTransportConfig(piggyback_acknowledgements=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device_index"):
        CudaIpcVisibleDevice(-1, "gpu-a")
    with pytest.raises(ValueError, match="physical_device_id"):
        CudaIpcVisibleDevice(0, " gpu-a")


def test_transport_config_enables_piggyback_acknowledgements_by_default() -> None:
    assert CudaIpcTransportConfig().piggyback_acknowledgements is True


@pytest.mark.parametrize("enabled", [False, True, None])
def test_transport_config_forwards_piggyback_setting(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool | None,
) -> None:
    captured: dict[str, Any] = {}

    class CapturingExchange:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(cuda_ipc_bootstrap, "CudaIpcExchange", CapturingExchange)
    local_socket, peer_socket = socket.socketpair()
    visible = (CudaIpcVisibleDevice(0, "gpu-a"),)
    records = (
        cuda_ipc_bootstrap._RankRecord(
            rank=0,
            host_id="node",
            device_index=0,
            physical_device_id="gpu-a",
            visible_devices=visible,
        ),
        cuda_ipc_bootstrap._RankRecord(
            rank=1,
            host_id="node",
            device_index=0,
            physical_device_id="gpu-b",
            visible_devices=(CudaIpcVisibleDevice(0, "gpu-b"),),
        ),
    )
    plan = cuda_ipc_bootstrap._PeerPlan(
        rank=1,
        host_id="node",
        physical_device_id="gpu-b",
        local_visible_index=0,
    )
    try:
        links, error, cleanup = cuda_ipc_bootstrap._build_links(
            (plan,),
            0,
            records,
            {1: local_socket},
            config=(
                CudaIpcTransportConfig()
                if enabled is None
                else CudaIpcTransportConfig(
                    piggyback_acknowledgements=enabled,
                )
            ),
            link_factory=None,
            runtime=object(),
            send_stream=object(),
            receive_stream=object(),
        )
    finally:
        local_socket.close()
        peer_socket.close()

    assert set(links) == {1}
    assert error is None
    assert cleanup == []
    expected = True if enabled is None else enabled
    assert captured["kwargs"]["piggyback_acknowledgements"] is expected


def test_handshake_rejects_session_nonce_and_physical_device_mismatch() -> None:
    for right_nonce, right_physical in (
        ("session-wrong", "gpu-b"),
        ("session-shared", "gpu-wrong"),
    ):
        left_socket, right_socket = socket.socketpair()
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                left = executor.submit(
                    _perform_handshake,
                    left_socket,
                    session_nonce="session-shared",
                    local_rank=0,
                    local_host_id="host",
                    local_physical_device_id="gpu-a",
                    peer_rank=1,
                    peer_host_id="host",
                    peer_physical_device_id="gpu-b",
                )
                right = executor.submit(
                    _perform_handshake,
                    right_socket,
                    session_nonce=right_nonce,
                    local_rank=1,
                    local_host_id="host",
                    local_physical_device_id=right_physical,
                    peer_rank=0,
                    peer_host_id="host",
                    peer_physical_device_id="gpu-a",
                )
                with pytest.raises(CudaIpcBootstrapError, match="handshake"):
                    left.result(timeout=3)
                with pytest.raises(CudaIpcBootstrapError, match="handshake"):
                    right.result(timeout=3)
        finally:
            left_socket.close()
            right_socket.close()


def test_session_without_same_host_peers_preserves_optional_route() -> None:
    session = CudaIpcSession(None, ())
    with session:
        assert session.exchange is None
        assert session.ipc_peer_ranks == ()
        assert session.stats() is None
        assert session.exchange_stats() == {}
        assert session.stream_signals_enabled() == {}
        assert session.transport() is TORCH_DISTRIBUTED_P2P
        existing = object()
        assert session.transport(existing) is existing  # type: ignore[arg-type]
    session.close()


def test_multiprocess_bootstrap_translates_rotated_gpu_visibility() -> None:
    visible = {
        0: [(0, "gpu-0"), (1, "gpu-1"), (2, "gpu-2"), (3, "gpu-3")],
        1: [(0, "gpu-3"), (1, "gpu-1"), (2, "gpu-0"), (3, "gpu-2")],
        2: [(0, "gpu-0"), (1, "gpu-1"), (2, "gpu-3"), (3, "gpu-2")],
        3: [(0, "gpu-3"), (1, "gpu-2"), (2, "gpu-1"), (3, "gpu-0")],
    }
    assigned = {0: 0, 1: 1, 2: 3, 3: 0}
    topology = {
        "hosts": ["host-a"] * 4,
        "assigned": assigned,
        "visible": visible,
    }

    results = _run_bootstrap_processes(topology)

    assert all(not result["rejected"] for result in results)
    assert not any("worker_error" in result for result in results)
    expected_physical = {rank: f"gpu-{rank}" for rank in range(4)}
    for result in results:
        rank = int(result["rank"])
        expected_peers = tuple(peer for peer in range(4) if peer != rank)
        assert result["peers"] == expected_peers
        local_indices = {physical_id: index for index, physical_id in visible[rank]}
        expected_devices = {
            peer: local_indices[expected_physical[peer]] for peer in expected_peers
        }
        actual_devices = {
            int(peer): int(index) for peer, index in result["peer_devices"].items()
        }
        assert actual_devices == expected_devices
        assert result["finishes_before_drain"] == 0
        assert result["finishes_after_drain"] == 0
        assert result["drains_after_scopes"] == 2 * len(expected_peers)
        assert result["drains_after_session_drain"] == 3 * len(expected_peers)
        assert result["session_drain_count"] == 1
        assert result["finished"] == len(expected_peers)
        assert result["closed_links"] == len(expected_peers)
        assert result["closed_sockets"] is True


def test_multiprocess_two_host_topology_keeps_only_local_peers_on_ipc() -> None:
    topology = {
        "hosts": ["host-a", "host-a", "host-b", "host-b"],
        "assigned": [0, 1, 0, 1],
        "visible": {
            0: [(0, "a-gpu-0"), (1, "a-gpu-1")],
            1: [(0, "a-gpu-0"), (1, "a-gpu-1")],
            2: [(0, "b-gpu-0"), (1, "b-gpu-1")],
            3: [(0, "b-gpu-0"), (1, "b-gpu-1")],
        },
    }

    results = _run_bootstrap_processes(topology)

    assert [result["peers"] for result in results] == [(1,), (0,), (3,), (2,)]
    assert all(result["closed_sockets"] for result in results)
    assert all(result["closed_links"] == 1 for result in results)


def test_multiprocess_link_failure_closes_every_peer_and_socket() -> None:
    topology = {
        "hosts": ["host-a", "host-a"],
        "assigned": [0, 1],
        "visible": {
            0: [(0, "gpu-0"), (1, "gpu-1")],
            1: [(0, "gpu-0"), (1, "gpu-1")],
        },
    }

    results = _run_bootstrap_processes(topology, failing_rank=0)

    assert all(result["rejected"] for result in results)
    assert all(
        "injected link construction failure" in result["message"] for result in results
    )
    assert all(result["finished"] == 0 for result in results)
    assert all(result["closed_sockets"] for result in results)
    assert all(result["closed_links"] <= 1 for result in results)


def test_multiprocess_without_same_host_peers_returns_empty_session() -> None:
    topology = {
        "hosts": ["host-a", "host-b"],
        "assigned": [0, 0],
        "visible": {
            0: [(0, "a-gpu-0")],
            1: [(0, "b-gpu-0")],
        },
    }

    results = _run_bootstrap_processes(topology)

    assert [result["peers"] for result in results] == [(), ()]
    assert all(result["closed_sockets"] for result in results)
    assert all(result["finished"] == 0 for result in results)
