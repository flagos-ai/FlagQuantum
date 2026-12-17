"""Source checkout integration tests. CUDA is opt-in and never falls back."""

import os
from multiprocessing.connection import Connection

import pytest

from flagquantum.compute import realtime as rt
from flagquantum.compute.local.fqlink import Controller, Server

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    os.getenv("FQLINK_TEST_CUDA") != "1",
                    reason="requires CUDA toolkit and GPU",
                ),
            ],
        ),
    ],
)
def test_native_dispatch_and_wrap(device: str) -> None:
    server = Server(device=device, slot_size=25, slot_count=3)
    server.register("echo", "echo")
    server.register("majority_decode", "majority_vote")
    controller = Controller(server)
    with server:
        with pytest.raises(RuntimeError, match="already running"):
            server.start()
        with pytest.raises(RuntimeError, match="closed"):
            server.register("fail", "echo")
        request = bytes.fromhex("52515543d10627f60100000078563412080706050403020107")
        response = bytes.fromhex("53515543000000000100000078563412080706050403020101")
        assert server.exchange([request]) == [response]
        for start in range(0, 32, 2):
            frames = [request[:-1] + bytes([value]) for value in (start, start + 1)]
            assert controller.replay(frames) == [
                bytes([value.bit_count() >= 3]) for value in (start, start + 1)
            ]
        with pytest.raises(ValueError, match="fit"):
            server.exchange([request] * 4)
        with pytest.raises(ValueError, match="full"):
            server.exchange([b""])
        for malformed in (bytes(25), request[:8] + b"\x02" + request[9:]):
            with pytest.raises(rt.RealtimeProtocolError, match="malformed"):
                server.exchange([request, malformed])
        with pytest.raises(rt.RealtimeCallError, match="-1"):
            controller.call("unknown", b"", request_id=0)
        with pytest.raises(rt.RealtimeCallError, match="-2"):
            controller.call("majority_decode", b"", request_id=0)
        assert (
            controller.call("echo", b"\xff", request_id=2**32 - 1, timestamp=2**64 - 1)
            == b"\xff"
        )
        assert controller.call("echo", b"", request_id=0) == b""
    server.close()


def test_timeout_invalidates_ring_and_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server(slot_count=1)
    server.register("binary", "echo")
    controller = Controller(server)
    with server:
        with monkeypatch.context() as patch:
            patch.setattr(Connection, "poll", lambda self, timeout: False)
            with pytest.raises(TimeoutError):
                controller.call("binary", b"late", request_id=42)
        with pytest.raises(RuntimeError, match="stopped"):
            controller.call("binary", b"", request_id=42)
    with server:
        assert controller.call("binary", b"new\x00", request_id=42) == b"new\x00"
