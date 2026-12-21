"""Exercise the native endpoint control protocol without CUDA or SSH."""

import shlex
import struct
import subprocess
from io import BytesIO
from ipaddress import IPv6Address

import pytest

from flagquantum.compute import realtime as rt
from flagquantum.compute.fqlink import (
    Controller,
    FpgaEndpoint,
    GpuEndpoint,
    GpuReceiver,
    GpuSender,
    RoceAddress,
)

pytestmark = pytest.mark.unit

GPU = GpuEndpoint("/opt/fqlink/peer", "mlx5_1", 0, 3)
ADDRESS = RoceAddress(IPv6Address("::ffff:192.0.2.1"), 7)
HELLO = b"::ffff:192.0.2.1 7\nconnected\n"


class Worker:
    def __init__(self, data: bytes):
        self.stdout = BytesIO(data)
        self.stdin = BytesIO()
        self.closed = False

    def wait(self, timeout: int) -> None:
        self.closed = True


def workers(monkeypatch: pytest.MonkeyPatch, *data: bytes) -> list[Worker]:
    peers = [Worker(x) for x in data]
    pending = iter(peers)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: next(pending))
    return peers


def record(slot: bytes, start: int = 10, end: int = 30) -> bytes:
    return struct.pack("<QQ64s", start, end, slot)


def test_command() -> None:
    assert GPU.command("send")[-1] == "endpoint"
    remote = GpuEndpoint("/opt/fq test/peer", "mlx5_1", 0, 3, "node")
    assert shlex.split(remote.command("send")[-1])[8] == remote.executable
    with pytest.raises(ValueError):
        GpuEndpoint("/peer", "mlx5_1", 0, 3, "-oProxyCommand").command("rpc")
    with pytest.raises(ValueError):
        GpuEndpoint("/peer", "mlx5_1", 0, 256).command("send")


@pytest.mark.parametrize(
    "gid,qpn",
    [("::", 1), ("ff02::1", 1), ("fe80::1%eth0", 1), ("::1", 0), ("::1", 2**24)],
)
def test_address(gid: str, qpn: int) -> None:
    with pytest.raises(ValueError):
        RoceAddress(IPv6Address(gid), qpn)


def test_sender_framing(monkeypatch: pytest.MonkeyPatch) -> None:
    slots = [
        rt.frame_request(
            rt.RPCHeader(rt.function_id("echo"), 1, i), bytes([i]), slot_size=64
        )
        for i in range(2)
    ]
    stream = HELLO + b"".join(b"ready\n" + record(slot) for slot in slots)
    a, b = workers(monkeypatch, stream, stream)
    with GpuSender(GPU, GPU) as sender:
        with pytest.raises(ValueError):
            sender.exchange(slots)
        for invalid in ([], [b"x"], [slots[0]] * 65537):
            with pytest.raises(ValueError):
                sender.send_slots(invalid)
        with pytest.raises(rt.RealtimeProtocolError):
            sender.send(bytes(41))
        for i in range(2):
            sender.send(bytes([i]))
            assert sender.peer_samples[0].slot == slots[i]
        assert a.stdin.getvalue().endswith(
            b"".join(b"1\n" + s + b"go\n" for s in slots)
        )
        assert b.stdin.getvalue().endswith(b"1\ngo\n1\ngo\n")
        assert sender.statistics()["p99_ns"] == 20
        assert sender.completed == 2
    assert a.closed and b.closed
    with pytest.raises(RuntimeError):
        sender.send(b"")


def test_board_hooks_and_role(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = [bytes([i]) * 64 for i in (1, 2)]
    (worker,) = workers(
        monkeypatch, HELLO + b"ready\n" + record(frames[0]) + record(frames[1], 40, 80)
    )
    calls = []

    def connect(local: RoceAddress) -> RoceAddress:
        assert local == ADDRESS
        return ADDRESS

    def trigger(n: int) -> None:
        assert worker.stdin.getvalue().endswith(b"2\ngo\n")
        calls.append(n)

    peer = FpgaEndpoint("send", connect, trigger)
    with pytest.raises(ValueError):
        GpuSender(GPU, peer)
    with GpuReceiver(GPU, peer) as rx:
        assert rx.receive(2) == frames
        assert calls == [2]
        assert rx.statistics()["p50_ns"] == 20
        assert rx.statistics()["p100_ns"] == 40


@pytest.mark.parametrize("report", [b"", record(b"", 40, 10)])
def test_bad_completion_closes_session(
    monkeypatch: pytest.MonkeyPatch, report: bytes
) -> None:
    (worker,) = workers(monkeypatch, HELLO + b"ready\n" + report)
    peer = FpgaEndpoint("receive", lambda _: ADDRESS, lambda _: None)
    with GpuSender(GPU, peer) as tx:
        with pytest.raises(RuntimeError):
            tx.send(b"hello")
        assert tx.completed == 0 and worker.closed
        with pytest.raises(RuntimeError, match="closed"):
            tx.send(b"hello")


def test_emulator_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = HELLO + b"ready\n" + record(b"x")
    a, b = workers(monkeypatch, stream, stream)
    with GpuSender(GPU, GPU) as tx:
        with pytest.raises(RuntimeError, match="payload mismatch"):
            tx.send(b"hello")
        assert a.closed and b.closed


def test_correlated_rpc(monkeypatch: pytest.MonkeyPatch) -> None:
    request = rt.frame_request(
        rt.RPCHeader(rt.function_id("echo"), 1, 9), b"x", slot_size=64
    )
    response = struct.pack("<IIIIQ", 0x43555153, 0, 1, 9, 0) + b"x"
    workers(
        monkeypatch,
        HELLO + b"ready\n" + record(response),
        HELLO + b"ready\n" + record(request),
    )
    with GpuSender(GPU, GPU, rpc=True) as tx:
        assert Controller(tx).call("echo", b"x", request_id=9) == b"x"
        with pytest.raises(ValueError):
            tx.send(b"x")


def test_control_failure_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    (worker,) = workers(monkeypatch, HELLO + b"ready\n")

    def fail(count: int) -> None:
        raise TimeoutError("board did not arm")

    board = FpgaEndpoint("receive", lambda _: ADDRESS, fail)
    with pytest.raises(TimeoutError), GpuSender(GPU, board) as tx:
        tx.send(b"x")
    assert worker.closed


def test_uc_defaults_and_overrides() -> None:
    board = FpgaEndpoint("receive", lambda _: ADDRESS, lambda _: None)
    assert GpuSender(GPU, board).statistics()["qp_type"] == "uc"
    assert GpuSender(GPU, board, qp_type="rc").qp_type == "rc"
    assert GpuSender(GPU, GPU).qp_type == "rc"
    assert GpuSender(GPU, GPU, rpc=True).qp_type == "rc"
    assert GPU.command("send", "uc")[-1] == "endpoint_uc"
    with pytest.raises(ValueError, match="one-way"):
        GpuSender(GPU, GPU, rpc=True, qp_type="uc")
    with pytest.raises(ValueError, match="one-way"):
        GPU.command("serve", "uc")


def test_uc_batch_limit_before_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    board = FpgaEndpoint("receive", lambda _: ADDRESS, calls.append)
    workers(monkeypatch, HELLO + b"ready\n" + record(bytes(64)))
    with GpuSender(GPU, board) as tx:
        with pytest.raises(ValueError, match="256"):
            tx.send_slots([bytes(64)] * 257)
        assert not calls
        tx.send_slots([bytes(64)])
        assert calls == [1]
        assert not tx.peer_samples
