"""Software controller using the existing realtime messaging contract."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from flagquantum.compute import realtime as rt


class Transport(Protocol):
    """Adapter boundary for controller-side batch replay."""

    @property
    def slot_size(self) -> int: ...

    def exchange(self, frames: Sequence[bytes]) -> list[bytes]: ...


class Controller:
    """Replay complete slots or issue a single correlated RPC."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    def replay(self, frames: Sequence[bytes]) -> list[bytes]:
        requests = [rt.read_request(frame)[0] for frame in frames]
        results = []
        replies = self._transport.exchange(frames)
        for request, slot in zip(requests, replies, strict=True):
            response, result = rt.read_response(slot)
            if (response.request_id, response.ptp_timestamp) != (
                request.request_id,
                request.ptp_timestamp,
            ):
                raise rt.RealtimeProtocolError("response does not match request")
            if not response.succeeded:
                raise rt.RealtimeCallError(f"handler status {response.status}")
            results.append(result)
        return results

    def call(
        self, name: str, payload: bytes, *, request_id: int, timestamp: int = 0
    ) -> bytes:
        header = rt.RPCHeader(rt.function_id(name), len(payload), request_id, timestamp)
        frame = rt.frame_request(header, payload, slot_size=self._transport.slot_size)
        return self.replay([frame])[0]
