"""Offline checks for the two-peer measurement control plane."""

import shlex
from io import StringIO

import pytest

from benchmarks.fqlink.bench_rdma import (
    Peer,
    _endpoint,
    _report,
    _verify_completion,
    measure,
)
from flagquantum.compute import realtime as rt

pytestmark = pytest.mark.unit


def test_remote_command_preserves_arguments() -> None:
    peer = Peer("worker-b", "/tmp/test run/peer", "mlx5_0", 2, 3)
    command = peer.command("server", "gpu", 500)
    assert command[-2] == "worker-b"
    args = shlex.split(command[-1])
    assert "MLX5_SCATTER_TO_CQE=0" in args
    assert "CUDA_VISIBLE_DEVICES=2" in args
    assert args[-8:] == [
        peer.executable,
        "server",
        "gpu",
        "mlx5_0",
        "3",
        "500",
        str(rt.function_id("echo")),
        str(rt.function_id("majority_decode")),
    ]


@pytest.mark.parametrize("alias", ["-oProxyCommand=bad", "two words", ""])
def test_invalid_alias(alias: str) -> None:
    with pytest.raises(ValueError, match="alias"):
        Peer(alias, "/tmp/peer", "nic", 0, 3).command("client", "host", 1)


def test_validate_before_ssh() -> None:
    peer = Peer("one", "/tmp/peer", "nic", 0, 3)
    other = Peer("two", "/tmp/peer", "nic", 0, 3)
    for remote, mode, count in [
        (peer, "host", 1),
        (other, "host", 0),
        (other, "auto", 1),
    ]:
        with pytest.raises(ValueError, match="distinct"):
            measure(peer, remote, mode, count)


def test_control_exchange() -> None:
    assert _endpoint(StringIO("2001:db8::1 1024\n")) == "2001:db8::1 1024"
    for line in ("", "broken 42", "::1 0", "::1 16777216", "::1 1 extra"):
        with pytest.raises(ValueError):
            _endpoint(StringIO(line))


def test_report_preserves_alternating_handlers() -> None:
    result = _report("gpu", 4, [10, 30, 8, 20])
    assert result["handler_median_ns"] == {"echo": 9, "majority_vote": 25}
    assert result["gpu_memory_registered"] is True
    assert result["host_posts_and_polls"] is True
    assert result["hardware_feedback"] is False
    assert _report("host", 1, [3])["gpu_memory_registered"] is False
    for values in ([0], [], [1, 2]):
        with pytest.raises(ValueError, match="RTT"):
            _report("host", 1, values)


@pytest.mark.parametrize(
    "mode,storage,other", [("device", "mapped_host", "vram"), ("vram", "gpu", "device")]
)
def test_device_path_requires_both_completion_counts(
    mode: str, storage: str, other: str
) -> None:
    _verify_completion(f"ok {mode} 70000 70064 70064", mode, 70000)
    for line in (
        "ok gpu 70000",
        f"ok {other} 70000 70064 70064",
        f"ok {mode} 70000",
        f"ok {mode} 70000 70064 70063",
        f"ok {mode} 70000 4528 4528",
    ):
        with pytest.raises(RuntimeError, match="completion"):
            _verify_completion(line, mode, 70000)
    result = _report(mode, 2, [200, 210])
    assert result["queue_storage"] == storage
    assert result["queue_owner"] == "gpu"
    assert result["memory"] == "gpu"
    assert result["host_posts_and_polls"] is False
    assert result["clock"] == "gpu_globaltimer"
