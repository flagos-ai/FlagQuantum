"""Packed headers emitted by CUDA-Q 41ad9d18815e212204330a03545199ed40098a29."""

import subprocess
import sys
from pathlib import Path

import pytest

from flagquantum.compute import realtime as rt
from flagquantum.compute.fqlink import Controller, Server

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("name", "wire"),
    [
        ("echo", "5251554384d49dd401000000785634120807060504030201"),
        ("majority_decode", "52515543d10627f601000000785634120807060504030201"),
    ],
)
def test_cudaq_wire_headers(name: str, wire: str) -> None:
    header = rt.RPCHeader(rt.function_id(name), 1, 0x12345678, 0x0102030405060708)
    assert header.encode() == bytes.fromhex(wire)
    assert rt.RPCHeader.decode(bytes.fromhex(wire)) == header
    reply = bytes.fromhex("535155430000000001000000785634120807060504030201")
    assert rt.RPCResponse.decode(reply) == rt.RPCResponse(
        0, 1, header.request_id, header.ptp_timestamp
    )


def test_invalid_settings_and_conflicting_handlers() -> None:
    with pytest.raises(ValueError):
        Server(slot_size=23)
    with pytest.raises(ValueError):
        Server(slot_count=0)
    with pytest.raises(ValueError):
        Server(timeout=float("nan"))
    with pytest.raises(ValueError):
        Server(device="bogus")
    server = Server()
    server.register("name", "echo")
    with pytest.raises(ValueError, match="duplicate"):
        server.register("name", "majority_vote")
    with pytest.raises(ValueError, match="duplicate"):
        server.register("other", "echo")
    with pytest.raises(ValueError, match="unknown"):
        server.register("other", "python")
    with pytest.raises(RuntimeError, match="stopped"):
        server.exchange([])


@pytest.mark.parametrize(("request_id", "timestamp"), [(0, 9), (1, 0)])
def test_controller_rejects_stale_results(request_id: int, timestamp: int) -> None:
    class Stale:
        slot_size = 24

        def exchange(self, frames):
            return [rt.RPCResponse(0, 0, request_id, timestamp).encode()]

    with pytest.raises(rt.RealtimeProtocolError, match="does not match"):
        Controller(Stale()).call("echo", b"", request_id=1, timestamp=9)


def test_fqlink_import_without_optional_packages() -> None:
    """Exercise the real package initializers without site packages or PYTHONPATH."""
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
import sys
sys.path.insert(0, sys.argv[1])
from flagquantum.compute.fqlink import Controller, Server

server = Server()
server.register("echo", "echo")
Controller(server)
for package in ("torch", "cudaq", "flagquantum.compute.local", "flagquantum.simulation"):
    if package in sys.modules:
        raise RuntimeError(f"FQLink unexpectedly imported {package}")
""",
            str(Path(__file__).resolve().parents[2]),
        ],
        check=True,
        timeout=30,
    )
