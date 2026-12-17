"""Opt-in exchange between two provisioned, trusted RoCE endpoints."""

import os
import shlex

import pytest

from benchmarks.fqlink.bench_rdma import Peer, measure

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("FQLINK_TEST_RDMA") != "1", reason="requires two prepared RoCE peers"
    ),
]


def _peer(role: str) -> Peer:
    alias, path, nic, gpu, gid = shlex.split(os.environ["FQLINK_RDMA_" + role])
    return Peer(alias, path, nic, int(gpu), int(gid))


@pytest.mark.parametrize("memory", ["host", "gpu"])
def test_two_peer_echo_and_vote(memory: str) -> None:
    result = measure(_peer("CLIENT"), _peer("SERVER"), memory, 128)
    assert result["samples"] == 128
    assert result["gpu_memory_registered"] == (memory == "gpu")
    assert result["host_posts_and_polls"] is True
    assert result["hardware_feedback"] is False
    assert set(result["handler_median_ns"]) == {"echo", "majority_vote"}
