"""Two real GPU queues. No FPGA, firmware or physical feedback is assumed."""

import os
import shlex
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Barrier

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

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("FQLINK_TEST_ENDPOINT") != "1",
        reason="requires two trusted mlx5 peers",
    ),
]


def _endpoint(role: str) -> GpuEndpoint:
    host, path, device, gpu, gid = shlex.split(os.environ["FQLINK_RDMA_" + role])
    return GpuEndpoint(path, device, int(gpu), int(gid), host)


def test_sender_wrap_and_payload() -> None:
    with GpuSender(_endpoint("CLIENT"), _endpoint("SERVER")) as tx:
        tx.send(b"\x00\xff")
        assert rt.read_request(tx.peer_samples[0].slot)[1] == b"\x00\xff"
        slots = [i.to_bytes(4, "little") + bytes(range(60)) for i in range(65536)]
        tx.send_slots(slots)
        assert [r.slot for r in tx.peer_samples] == slots
        assert tx.completed == 65537
        assert all(
            a.end_ns <= b.start_ns
            for a, b in zip(tx.samples, tx.samples[1:], strict=False)
        )
        tx.send(b"after wrap")
        assert rt.read_request(tx.peer_samples[0].slot)[0].request_id == 65537


def test_rpc_reuse_and_status() -> None:
    with GpuSender(_endpoint("CLIENT"), _endpoint("SERVER"), rpc=True) as tx:
        client = Controller(tx)
        with pytest.raises(rt.RealtimeCallError):
            client.call("unknown", b"", request_id=0)
        frames = [
            rt.frame_request(
                rt.RPCHeader(rt.function_id("echo"), 40, i, i + 7),
                i.to_bytes(40, "little"),
                slot_size=64,
            )
            for i in range(1024)
        ]
        assert client.replay(frames) == [i.to_bytes(40, "little") for i in range(1024)]
        assert client.call("majority_decode", b"\x07", request_id=1025) == b"\x01"


@pytest.mark.parametrize("rpc", [False, True])
def test_external_control_hooks_with_gpu_stand_in(rpc: bool) -> None:
    addresses: list[Queue[RoceAddress]] = [Queue(), Queue()]
    ready = Barrier(2, timeout=30)

    def connect(rank: int, local: RoceAddress) -> RoceAddress:
        addresses[rank].put(local)
        return addresses[1 - rank].get(timeout=60)

    def start(count: int) -> None:
        assert count == 1
        ready.wait()

    def receive() -> bytes:
        peer = FpgaEndpoint(
            "rpc" if rpc else "send", lambda addr: connect(1, addr), start
        )
        with GpuReceiver(_endpoint("SERVER"), peer, serve=rpc) as rx:
            return rx.receive(1)[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(receive)
        peer = FpgaEndpoint(
            "serve" if rpc else "receive", lambda addr: connect(0, addr), start
        )
        with GpuSender(_endpoint("CLIENT"), peer, rpc=rpc) as tx:
            if rpc:
                assert Controller(tx).call("echo", b"test", request_id=0) == b"test"
            else:
                tx.send(b"test")
            assert rt.read_request(result.result())[1] == b"test"


def test_uc_preposted_batches() -> None:
    with GpuSender(_endpoint("CLIENT"), _endpoint("SERVER"), qp_type="uc") as tx:
        for count in (5, 256, 1, 251, 17):
            slots = [(tx.completed + i).to_bytes(64, "little") for i in range(count)]
            tx.send_slots(slots)
            assert [row.slot for row in tx.peer_samples] == slots
        assert tx.completed == 530
