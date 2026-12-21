"""Two-host planned MPS traffic on a dedicated FlagCX endpoint pair."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from flagquantum.runtime.executors.mps.metadata_transport import all_gather_json
from flagquantum.runtime.executors.mps.transport import _LocalExchange

PROBE_LENGTHS = (1, 7, 512, 513, 8192, 4095, 32, 2) * 4


class FlagCXBridge:
    """One communicator between the two owners of the unique inter-host cut.

    The installed FlagTree wrapper owns the device handle. Cache borrowed
    stream wrappers until teardown and retain all tensors until the drain.
    """

    def __init__(
        self, fx: Any, comm: Any, peer: int, endpoint: int, device: torch.device
    ) -> None:
        self.fx = fx
        self.comm = comm
        self.peer = peer
        self.endpoint = endpoint
        self.device = device
        self.streams: dict[int, Any] = {}
        self.pending: list[torch.Tensor] = []
        self.counters = [0, 0, 0, 0]

    def submit(self, tensor: torch.Tensor, peer: int, receive: bool) -> None:
        if (
            self.comm is None
            or peer != self.peer
            or tensor.device != self.device
            or tensor.dtype != torch.complex64
            or not tensor.is_contiguous()
            or tensor.is_conj()
            or tensor.is_neg()
            or not 0 < tensor.numel() <= 8192
        ):
            raise ValueError("Invalid FlagCX MPS endpoint or payload")
        stream = torch.cuda.current_stream(self.device)
        key = stream.cuda_stream
        if key not in self.streams:
            self.streams[key] = self.fx.adaptor_stream_copy(stream)
        self.pending.append(tensor)
        transfer = self.fx.flagcxRecv if receive else self.fx.flagcxSend
        # FlagTree 0.7 flagcxUint8. Copy exact complex64 storage bytes.
        transfer(
            tensor.data_ptr(),
            tensor.nbytes,
            1,
            1 - self.endpoint,
            self.comm,
            self.streams[key],
        )
        index = 2 if receive else 0
        self.counters[index] += 1
        self.counters[index + 1] += tensor.nbytes

    def finish(self) -> None:
        if self.pending:
            for stream in self.streams.values():
                self.fx.sync_stream(stream)
            self.pending.clear()

    def close(self) -> None:
        if self.comm is not None:
            self.finish()
            for stream in self.streams.values():
                self.fx.adaptor_stream_free(stream)
            self.streams.clear()
            self.fx.flagcxCommDestroy(self.comm)
            self.comm = None

    def remote_only(self, route: _LocalExchange) -> _LocalExchange:
        """Keep intra-host traffic on NCCL and reuse the same receive stream."""
        return _LocalExchange(
            frozenset({self.peer}),
            self.submit,
            self.finish,
            route.receive_stream,
            frozenset({self.peer}),
        )

    def attach(self, route: _LocalExchange) -> _LocalExchange:
        if self.peer in route.peers:
            raise ValueError("FlagCX bridge overlaps local TLE peers")

        def submit(tensor: torch.Tensor, peer: int, receive: bool) -> None:
            if peer == self.peer:
                self.submit(tensor, peer, receive)
            else:
                route.submit(tensor, peer, receive)

        def finish() -> None:
            try:
                self.finish()
            finally:
                route.finish()

        return route._replace(
            peers=route.peers | {self.peer},
            submit=submit,
            finish=finish,
            remote_peers=frozenset({self.peer}),
        )

    def probe(self) -> bool:
        """Check both directions including repeated sends and full windows."""
        failed = torch.zeros((), device=self.device, dtype=torch.bool)
        for step, length in enumerate(PROBE_LENGTHS):
            expected = torch.arange(length, device=self.device, dtype=torch.float32) * (
                1 + 2j
            ) + 10000 * (1 + step)
            receive = self.endpoint != (step // 2) % 2
            buf = torch.zeros_like(expected) if receive else expected.clone()
            self.submit(buf, self.peer, receive)
            self.finish()
            failed.logical_or_((buf != expected).any())
        self.counters = [0, 0, 0, 0]
        return not failed.item()


def open_bridge(fx: Any, width: int, device: torch.device) -> FlagCXBridge | None:
    """All ranks participate in ID exchange and probe consensus."""
    if width not in (2, 4, 8) or dist.get_world_size() != 2 * width:
        raise ValueError("Expected two equal-sized hosts")
    rank = dist.get_rank()
    left = width - 1
    raw = bytes(fx.flagcxGetUniqueId().internal).hex() if rank == left else ""
    uid = bytes.fromhex(all_gather_json(raw)[left])
    if len(uid) != 256:
        raise RuntimeError("Unexpected FlagCX ID length")
    bridge = None
    try:
        if rank in (left, width):
            comm = fx.flagcxCommInitRank(2, fx.unique_id_from_bytes(uid), rank - left)
            bridge = FlagCXBridge(fx, comm, left + width - rank, rank - left, device)
        passed = bridge is None or bridge.probe()
        if not all(all_gather_json(passed)):
            raise RuntimeError("Cross-host FlagCX probe failed")
        return bridge
    except BaseException:
        if bridge is not None:
            bridge.close()
        raise
