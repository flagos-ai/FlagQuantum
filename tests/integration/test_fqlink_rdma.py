"""Opt-in exchange between two provisioned, trusted RoCE endpoints."""

import os
import shlex

import pytest

from benchmarks.fqlink.bench_rdma import Peer, measure
from benchmarks.fqlink.session import open_session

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


@pytest.mark.skipif(
    os.getenv("FQLINK_TEST_MLX5") != "1", reason="requires mlx5 device peers"
)
@pytest.mark.parametrize(
    "mode,storage",
    [
        ("device", "mapped_host"),
        pytest.param(
            "vram",
            "gpu",
            marks=pytest.mark.skipif(
                os.getenv("FQLINK_TEST_VRAM") != "1", reason="requires DevX GPU UMEM"
            ),
        ),
    ],
)
def test_device_owned_queues_wrap(mode: str, storage: str) -> None:
    result = measure(_peer("CLIENT"), _peer("SERVER"), mode, 70000)
    assert result["queue_storage"] == storage
    assert result["verified_device_completions_per_peer"] == {
        "send": 70064,
        "receive": 70064,
    }
    assert result["host_posts_and_polls"] is False
    assert result["gpu_memory_registered"] is True
    assert result["hardware_feedback"] is False


@pytest.mark.skipif(
    os.getenv("FQLINK_TEST_VRAM") != "1", reason="requires DevX GPU UMEM"
)
@pytest.mark.parametrize(
    "benchmark",
    [
        "loopback",
        "breakdown",
        "doorbell",
        pytest.param(
            "write",
            marks=pytest.mark.skipif(
                os.getenv("FQLINK_TEST_WRITE") != "1",
                reason="requires explicit remote write opt-in",
            ),
        ),
    ],
)
def test_vram_diagnostics(benchmark: str) -> None:
    samples = 70000 if benchmark == "write" else 128
    report = measure(_peer("CLIENT"), _peer("SERVER"), "vram", samples, benchmark)
    assert report["benchmark"] == benchmark
    assert report["verified_device_completions_per_peer"] == {
        "send": samples + 64,
        "receive": 0 if benchmark == "write" else samples + 64,
    }
    if benchmark == "write":
        assert report["verified_inbox_updates_per_peer"] == samples + 64
    if benchmark in ("breakdown", "doorbell"):
        assert "client_mmio_and_fence" in report["stages_ns"]
        assert "server_mmio_and_fence" in report["stages_ns"]


@pytest.mark.skipif(
    os.getenv("FQLINK_TEST_VRAM") != "1", reason="requires DevX GPU UMEM"
)
@pytest.mark.parametrize(
    "benchmark",
    [
        "inline_rpc",
        *(
            pytest.param(
                name,
                marks=pytest.mark.skipif(
                    os.getenv("FQLINK_TEST_WRITE") != "1",
                    reason="requires explicit remote write opt-in",
                ),
            )
            for name in ("write_rpc", "poll_rpc", "staged_rpc")
        ),
        *(
            pytest.param(
                name,
                marks=pytest.mark.skipif(
                    os.getenv("FQLINK_TEST_WRITE") != "1"
                    or os.getenv("FQLINK_TEST_COLLAPSED") != "1",
                    reason="requires collapsed CQ and explicit write opt-in",
                ),
            )
            for name in ("collapsed_rpc", "early_rpc", "gpu_fence_rpc")
        ),
        *(
            pytest.param(
                name,
                marks=pytest.mark.skipif(
                    os.getenv("FQLINK_TEST_WRITE") != "1"
                    or os.getenv("FQLINK_TEST_PUSH") != "1",
                    reason="requires SM90, BlueFlame and explicit write opt-in",
                ),
            )
            for name in ("packed_rpc", "bf_rpc", "bf_profile")
        ),
        pytest.param(
            "doca_rpc",
            marks=pytest.mark.skipif(
                os.getenv("FQLINK_TEST_WRITE") != "1"
                or os.getenv("FQLINK_TEST_DOCA") != "1",
                reason="requires GPUNetIO peers and explicit write opt-in",
            ),
        ),
    ],
)
def test_batched_rpc_wrap_and_partial_batch(benchmark: str) -> None:
    report = measure(_peer("CLIENT"), _peer("SERVER"), "vram", 70001, benchmark)
    packed = benchmark in ("packed_rpc", "bf_rpc", "bf_profile")
    collapsed = packed or benchmark in (
        "collapsed_rpc",
        "early_rpc",
        "gpu_fence_rpc",
        "doca_rpc",
    )
    polling = collapsed or benchmark in ("poll_rpc", "staged_rpc")
    assert report["implementation"] == (
        "nvidia_doca_gpunetio" if benchmark == "doca_rpc" else "fqlink"
    )
    assert report["verified_device_completions_per_peer"] == {
        "send": 4380,
        "receive": 0 if polling else 70065,
    }
    clocks = report["effective_sm_mhz"]
    assert isinstance(clocks, dict) and min(clocks["client"], clocks["server"]) > 0
    if benchmark == "bf_profile":
        stages = report["stages_ns"]
        assert isinstance(stages, dict) and len(stages) == 7
        assert stages["client_wait_reply"]["p50"] > 0
        assert stages["server_service"]["p50"] > 0
    if polling:
        assert report["blueflame"] == (benchmark in ("bf_rpc", "bf_profile"))
        assert report["packed_frame_io"] == packed
        assert report["collapsed_cq"] == collapsed
        assert report["early_doorbell"] == (
            packed or benchmark in ("early_rpc", "gpu_fence_rpc", "doca_rpc")
        )
        assert report["submission_fence_scope"] == (
            "gpu" if packed or benchmark in ("gpu_fence_rpc", "doca_rpc") else "system"
        )
        assert report["verified_inbox_updates_per_peer"] == 70065
    assert report["scope"] == "two_peer_rpc"
    assert set(report["handler_median_ns"]) == {"echo", "majority_vote"}
    assert report["hardware_feedback"] is False


@pytest.mark.skipif(
    os.getenv("FQLINK_TEST_WRITE") != "1",
    reason="requires trusted peers with explicit write opt-in",
)
@pytest.mark.parametrize(
    "memory,mode",
    [
        ("host", "host_write"),
        pytest.param(
            "vram",
            "bf_loopback",
            marks=pytest.mark.skipif(
                os.getenv("FQLINK_TEST_PUSH") != "1"
                or os.getenv("FQLINK_TEST_VRAM") != "1",
                reason="requires SM90 and BlueFlame",
            ),
        ),
    ],
)
def test_tagged_write_loopback(memory: str, mode: str) -> None:
    report = measure(_peer("CLIENT"), _peer("SERVER"), memory, 70001, mode)
    owner = "host" if memory == "host" else "device"
    assert report[f"verified_{owner}_completions_per_peer"] == {
        "send": 4380,
        "receive": 0,
    }
    assert report["verified_inbox_updates_per_peer"] == 70065
    assert report["scope"] == "two_peer_loopback"
    assert report["handler_median_ns"] == {}
    assert report["host_posts_and_polls"] == (memory == "host")
    assert report["gpu_memory_registered"] == (memory == "vram")
    if memory == "vram":
        assert report["blueflame"] is True


@pytest.mark.skipif(
    any(os.getenv("FQLINK_TEST_" + key) != "1" for key in ("WRITE", "PUSH", "VRAM")),
    reason="requires trusted write peers and a BlueFlame GPU server",
)
@pytest.mark.parametrize("mode", ["bf_loopback", "bf_rpc"])
def test_host_to_vram(mode: str) -> None:
    report = measure(_peer("CLIENT"), _peer("SERVER"), "host_to_vram", 70001, mode)
    assert report["clock"] == "client_steady_clock"
    assert report["verified_inbox_updates_per_peer"] == 70065
    for role in ("client_host", "server_device"):
        assert report[f"verified_{role}_completions"] == {"send": 4380, "receive": 0}
    clocks = report["effective_sm_mhz"]
    assert (
        isinstance(clocks, dict) and set(clocks) == {"server"} and clocks["server"] > 0
    )
    assert report["blueflame"] is True
    assert bool(report["handler_median_ns"]) == (mode == "bf_rpc")


@pytest.mark.skipif(
    any(os.getenv("FQLINK_TEST_" + key) != "1" for key in ("WRITE", "PUSH", "VRAM")),
    reason="requires trusted mlx5 peers and a BlueFlame server",
)
@pytest.mark.parametrize("size", [1, 4])
def test_selected_qp_continues_through_wrap(size: int) -> None:
    report = measure(
        _peer("CLIENT"),
        _peer("SERVER"),
        "host_to_vram",
        70001,
        "bf_rpc",
        qp_candidates=size,
        probe_samples=128,
    )
    timing = report["qp_selection"]
    assert isinstance(timing, dict)
    assert timing["candidate_count"] == size
    assert 0 <= timing["selected_index"] < size
    assert timing["total_probe_calls"] == (0 if size == 1 else 192 * size)
    assert (
        timing["startup_ns"]
        < timing["first_verified_request_ns"]
        <= timing["client_total_ns"]
    )
    assert timing["client_total_ns"] <= timing["coordinator_wall_ns"]
    assert timing["client_amortized_ns"] == timing["client_total_ns"] / 70001
    assert report["verified_inbox_updates_per_peer"] == 70065
    for role in ("client_host", "server_device"):
        assert report[f"verified_{role}_completions"] == {"send": 4380, "receive": 0}


@pytest.mark.skipif(
    any(os.getenv("FQLINK_TEST_" + key) != "1" for key in ("WRITE", "PUSH", "VRAM")),
    reason="requires two trusted mlx5 peers and a BlueFlame server",
)
@pytest.mark.parametrize("parallel", [False, True])
def test_session_reuses_winner_across_tasks(parallel: bool) -> None:
    with open_session(_peer("CLIENT"), _peer("SERVER"), 4, 128, parallel=parallel) as (
        session,
        info,
    ):
        assert info["total_probe_calls"] == 4 * 192
        assert info["mode"] == ("parallel" if parallel else "serial")
        offset = 192 + 80
        for n in (16, 100016, 32):
            task = session.run(n)
            assert task["first_sequence"] == offset
            assert task["selected_index"] == info["selected_index"]
            offset += n + 64
            assert task["next_sequence"] == offset
            assert task["verified_arrivals_per_peer"] == n + 64
            assert task["send_completions_per_peer"] == (n + 64) // 16
            assert 0 <= task["deadline_miss_rate"] <= 1
    with pytest.raises(RuntimeError, match="unavailable"):
        session.run(16)


@pytest.mark.skipif(
    any(os.getenv("FQLINK_TEST_" + key) != "1" for key in ("WRITE", "PUSH", "VRAM")),
    reason="requires two trusted mlx5 peers and a BlueFlame server",
)
def test_adaptive_returns_to_drained_qp_without_replaying() -> None:
    with open_session(
        _peer("CLIENT"), _peer("SERVER"), 2, 128, adaptive=True, trace=True
    ) as (session, info):
        a = info["selected_index"]
        b = 1 - a
        offsets = [192, 192]
        offsets[a] += 80
        for index, n in zip(
            [a, a, b, b, b, b, a], [4112, 32, 16, 32, 16, 32, 16], strict=True
        ):
            task = session.run(n, test_delay_us=20)
            assert task["selected_index"] == index
            assert task["qp_numbers"] == info["qp_numbers"][index]
            assert task["first_sequence"] == offsets[index]
            assert task["verified_arrivals_per_peer"] == n + 64
            assert task["send_completions_per_peer"] == (n + 64) // 16
            assert task["latency_ns"]["above_10us"] == n
            assert task["trace"]["dropped"] == max(0, n - 4096)
            assert all(
                e["gpu_reply_interval_ns"] >= e["gpu_service_ns"] >= 0
                and e["gpu_interval_cycles"] > 0
                for e in task["trace"]["events"]
            )
            assert [e["sequence"] for e in task["trace"]["events"]] == list(
                range(offsets[index] + 64, offsets[index] + 64 + min(4096, n))
            )
            offsets[index] += n + 64
            assert task["next_sequence"] == offsets[index]


@pytest.mark.skipif(
    any(os.getenv("FQLINK_TEST_" + key) != "1" for key in ("WRITE", "PUSH", "VRAM")),
    reason="requires two trusted mlx5 peers and a BlueFlame server",
)
def test_hint_poll_wrap_and_late_arrival_accounting() -> None:
    with open_session(_peer("CLIENT"), _peer("SERVER"), 2, 128, trace=True) as (
        session,
        _,
    ):
        baseline = session.run(16)
        wrapped = session.run(100016, hint_poll=True)
        delayed = session.run(32, hint_poll=True, test_delay_us=60)
        final = session.run(16)
        for left, right in ((baseline, wrapped), (wrapped, delayed), (delayed, final)):
            assert left["qp_numbers"] == right["qp_numbers"]
            assert left["next_sequence"] == right["first_sequence"]
        assert wrapped["hint_poll"] and not final["hint_poll"]
        assert delayed["latency_ns"]["above_50us"] == 32
        assert len(delayed["trace"]["events"]) == 32
        for event in delayed["trace"]["events"]:
            assert (
                0
                <= event["max_poll_gap_ns"]
                <= event["receive_ns"] - event["send_return_ns"]
            )


@pytest.mark.skipif(
    any(os.getenv("FQLINK_TEST_" + key) != "1" for key in ("WRITE", "PUSH", "VRAM")),
    reason="requires trusted mlx5 and SM90 peers",
)
def test_pin_client_for_one_task_and_restore_launch_mask() -> None:
    with open_session(_peer("CLIENT"), _peer("SERVER"), 1) as (session, _):
        trial = session.run(1024, client_cpu=-1)
        cpu = trial["client_cpu"]["end_cpu"]
        pinned = session.run(1024, client_cpu=cpu)
        resumed = session.run(1024)
        assert (
            pinned["client_cpu"]["start_cpu"] == pinned["client_cpu"]["end_cpu"] == cpu
        )
        assert resumed["first_sequence"] == pinned["next_sequence"]
        assert trial["qp_numbers"] == pinned["qp_numbers"] == resumed["qp_numbers"]
        assert "client_cpu" not in resumed


@pytest.mark.skipif(
    any(os.getenv("FQLINK_TEST_" + key) != "1" for key in ("WRITE", "PUSH", "VRAM")),
    reason="requires trusted mlx5 and SM90 peers",
)
def test_gpu_initiated_long_windows_and_partial_batch() -> None:
    report = measure(_peer("CLIENT"), _peer("SERVER"), "vram", 100017, "bf_rpc")
    assert report["host_posts_and_polls"] is False
    assert report["verified_inbox_updates_per_peer"] == 100081
    assert report["verified_device_completions_per_peer"]["send"] == 6256
    assert [w["samples"] for w in report["windows_ns"]] == [100000, 17]
    assert report["latency_ns"]["samples"] == 100017
    assert report["coordinator_wall_ns"] > 0
