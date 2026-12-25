"""Contracts for the routed CUDA IPC bootstrap probe."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from benchmarks import mps_cuda_ipc_bootstrap_probe as probe
from flagquantum.runtime.executors.mps.cuda_ipc_p2p import (
    CudaIpcMPSTransportStats,
)

pytestmark = pytest.mark.unit


class _FakeTransport:
    def __init__(self, *, rank: int, local_peers: tuple[int, ...]) -> None:
        self.rank = rank
        self._local_peers = local_peers
        self._stats = {
            "cuda_ipc_messages_sent": 0,
            "cuda_ipc_messages_received": 0,
            "cuda_ipc_bytes_sent": 0,
            "cuda_ipc_bytes_received": 0,
            "fallback_messages_sent": 0,
            "fallback_messages_received": 0,
            "fallback_bytes_sent": 0,
            "fallback_bytes_received": 0,
            "drain_count": 0,
        }
        self.session: _FakeSession | None = None

    @property
    def communication_primitive(self) -> str:
        return "cuda_ipc_tensor+torch.distributed_point_to_point"

    def stats(self) -> CudaIpcMPSTransportStats:
        return CudaIpcMPSTransportStats(**self._stats)

    def drain(self) -> None:
        self._stats["drain_count"] += 1

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        payload_bytes = tensor.numel() * tensor.element_size()
        if dst in self._local_peers:
            self._stats["cuda_ipc_messages_sent"] += 1
            self._stats["cuda_ipc_bytes_sent"] += payload_bytes
            assert self.session is not None
            self.session.record_send(dst, payload_bytes)
        else:
            self._stats["fallback_messages_sent"] += 1
            self._stats["fallback_bytes_sent"] += payload_bytes

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        payload = probe._expected_payload(
            count=reference.numel(),
            source_rank=src,
            destination_rank=self.rank,
            scope_index=self._scope_index,
            device=reference.device,
        )
        payload_bytes = payload.numel() * payload.element_size()
        if src in self._local_peers:
            self._stats["cuda_ipc_messages_received"] += 1
            self._stats["cuda_ipc_bytes_received"] += payload_bytes
            assert self.session is not None
            self.session.record_receive(src, payload_bytes)
        else:
            self._stats["fallback_messages_received"] += 1
            self._stats["fallback_bytes_received"] += payload_bytes
        return payload

    def run_scope(self, *, scope_index: int, rank: int) -> tuple[float, dict[str, Any]]:
        self._scope_index = scope_index
        assert self.session is not None
        return probe._run_transfer_scope(
            scope_index=scope_index,
            rank=rank,
            world_size=3,
            hosts=["node-a", "node-a", "node-b"],
            device=torch.device("cpu"),
            count=8,
            session=self.session,
            transport=self,
        )


class _FakeSession:
    def __init__(self) -> None:
        self._values = {
            1: {
                "payloads_sent": 0,
                "payloads_received": 0,
                "payload_bytes_sent": 0,
                "payload_bytes_received": 0,
            }
        }

    def record_send(self, peer: int, payload_bytes: int) -> None:
        values = self._values[peer]
        values["payloads_sent"] += 1
        values["payload_bytes_sent"] += payload_bytes

    def record_receive(self, peer: int, payload_bytes: int) -> None:
        values = self._values[peer]
        values["payloads_received"] += 1
        values["payload_bytes_received"] += payload_bytes

    def exchange_stats(self) -> dict[int, Any]:
        return {
            peer: SimpleNamespace(**values) for peer, values in self._values.items()
        }


def test_probe_scope_uses_production_transport_accounting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe.dist, "barrier", lambda: None)
    monkeypatch.setattr(
        probe,
        "_transport_stats",
        lambda transport: asdict(transport.stats()),
    )
    session = _FakeSession()
    transport = _FakeTransport(rank=0, local_peers=(1,))
    transport.session = session

    first_elapsed, first = transport.run_scope(scope_index=0, rank=0)
    second_elapsed, second = transport.run_scope(scope_index=1, rank=0)

    assert first_elapsed >= 0.0
    assert second_elapsed >= 0.0
    expected_transport_delta = {
        "cuda_ipc_messages_sent": 1,
        "cuda_ipc_messages_received": 1,
        "cuda_ipc_bytes_sent": 64,
        "cuda_ipc_bytes_received": 64,
        "fallback_messages_sent": 1,
        "fallback_messages_received": 1,
        "fallback_bytes_sent": 64,
        "fallback_bytes_received": 64,
        "drain_count": 1,
    }
    expected_exchange_delta = {
        "payloads_sent": 1,
        "payloads_received": 1,
        "payload_bytes_sent": 64,
        "payload_bytes_received": 64,
    }
    for result in (first, second):
        assert result["transport_delta"] == expected_transport_delta
        assert result["exchange_payload_delta"] == expected_exchange_delta
        assert result["local_messages_sent"] == 1
        assert result["local_messages_received"] == 1
        assert result["remote_messages_sent"] == 1
        assert result["remote_messages_received"] == 1

    assert transport.stats().drain_count == 2


def test_probe_rejects_fallback_for_local_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe.dist, "barrier", lambda: None)
    monkeypatch.setattr(
        probe,
        "_transport_stats",
        lambda transport: asdict(transport.stats()),
    )
    session = _FakeSession()
    transport = _FakeTransport(rank=0, local_peers=())
    transport.session = session

    with pytest.raises(AssertionError, match="CUDA IPC exchange accounting"):
        transport.run_scope(scope_index=0, rank=0)
