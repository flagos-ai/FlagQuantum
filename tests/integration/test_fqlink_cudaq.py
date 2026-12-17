"""Optional real host runtime exchange, pinned to CUDA-Q Realtime 0.17.0."""

import os
import subprocess
from pathlib import Path

import pytest

from flagquantum.compute import realtime as rt
from flagquantum.compute.fqlink import Server

pytestmark = pytest.mark.integration


@pytest.mark.skipif(
    not os.getenv("FQLINK_CUDAQ_ROOT"), reason="requires CUDA-Q Realtime SDK"
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    os.getenv("FQLINK_TEST_CUDA") != "1", reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_bidirectional_host_echo(tmp_path: Path, device: str) -> None:
    sdk = Path(os.environ["FQLINK_CUDAQ_ROOT"]).resolve()
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    peer = tmp_path / "peer"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            str(Path(__file__).with_name("fqlink_cudaq.cpp")),
            f"-I{sdk}/include",
            f"-I{cuda}/include",
            f"-L{sdk}/lib",
            f"-Wl,-rpath,{sdk}/lib",
            "-lcudaq-realtime",
            "-o",
            str(peer),
        ],
        check=True,
        timeout=60,
    )
    request = subprocess.check_output([peer], timeout=10)
    assert len(request) == 64
    server = Server(slot_size=64, device=device)
    server.register("echo", "echo")
    with server:
        (reply,) = server.exchange([request])
    payload = bytes(range(40))
    header = rt.RPCHeader(rt.function_id("echo"), len(payload), 456, 2**64 - 1)
    outgoing = rt.frame_request(header, payload, slot_size=64)
    returned = subprocess.check_output(
        [peer, "serve"], input=reply + outgoing, timeout=10
    )
    assert rt.read_response(returned) == (
        rt.RPCResponse(0, 40, 456, 2**64 - 1),
        payload,
    )
