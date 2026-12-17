"""Offline checks for the two-peer measurement control plane."""

import shlex
from io import StringIO

import pytest

from benchmarks.fqlink.bench_rdma import (
    Peer,
    _clock_mhz,
    _endpoint,
    _inbox,
    _profile,
    _report,
    _selection,
    _verify_completion,
    measure,
)
from benchmarks.fqlink.bench_topology import paths, read_costs
from benchmarks.fqlink.cpu import interrupts
from benchmarks.fqlink.session import (
    Session,
    _correlate,
    _cpu_trial,
    _read_task,
    _Routes,
    _trace,
    open_session,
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


def test_topology_matches_nic_legend() -> None:
    matrix = "\033[4mGPU0 GPU1 NIC0 NIC1 CPU Affinity\033[0m\nGPU0 X NV8 SYS PIX 0-3\nNIC1: local\nNIC0: distant"
    assert paths(matrix, 0) == {"local": "PIX", "distant": "SYS"}
    for bad in (matrix.split("NIC1:")[0], "", matrix.replace("GPU0 X", "GPU2 X")):
        with pytest.raises(ValueError):
            paths(bad, 0)


def test_write_validates_inbox_and_completion_semantics() -> None:
    assert _inbox(StringIO("4096 32\n")) == "4096 32"
    for line in ("0 1", "63 1", "64 -1", "64 4294967296", "64 1 extra", "bad"):
        with pytest.raises(ValueError, match="inbox"):
            _inbox(StringIO(line))
    _verify_completion("ok vram 1 write 65 0", "vram", 1, "write")
    for bad in ("ok vram 1 65 65", "ok vram 1 write 65 65", "ok vram 1 write 64 0"):
        with pytest.raises(RuntimeError):
            _verify_completion(bad, "vram", 1, "write")
    for name in ("loopback", "write"):
        report = _report("vram", 1, [35], name)
        assert report["scope"] == "two_peer_loopback"
        assert report["handler_median_ns"] == {}
        assert report["payload_bytes"] == 64
    with pytest.raises(ValueError, match="require vram"):
        measure(
            Peer("a", "/peer", "nic", 0, 3),
            Peer("b", "/peer", "nic", 0, 3),
            "device",
            1,
            "write",
        )


def test_profile_separates_peer_clocks() -> None:
    for mode in ("doorbell", "breakdown"):
        times, stages = _profile(
            [StringIO("30 4 3 23\n"), StringIO("5 6 7 8\n")], 1, mode
        )
        assert times == [30]
        assert stages["client_mmio_and_fence"]["p50"] == 3
        assert stages["server_mmio_and_fence"]["p50"] == 8
        assert len(stages) == (2 if mode == "doorbell" else 7)
    for bad in ("31 4 3 23", "30 4 3", "30 -1 1 30", ""):
        with pytest.raises(ValueError):
            _profile([StringIO(bad), StringIO("")], 1, "breakdown")


@pytest.mark.parametrize("mode", ["inline_rpc", "write_rpc"])
@pytest.mark.parametrize("samples,signaled", [(1, 5), (16, 5), (17, 6), (70001, 4380)])
def test_inline_rpc_requires_final_send_and_every_reply(
    mode: str, samples: int, signaled: int
) -> None:
    prefix = f"ok vram {samples} {mode}"
    total = samples + 64
    _verify_completion(f"{prefix} {signaled} {total}", "vram", samples, mode)
    for sent, received in [
        (signaled - 1, total),
        (signaled, total - 1),
        (total, total),
    ]:
        with pytest.raises(RuntimeError, match="completion"):
            _verify_completion(f"{prefix} {sent} {received}", "vram", samples, mode)
    result = _report("vram", 2, [29, 31], mode)
    assert result["inline_payload"] is True
    assert result["send_signal_interval"] == 16
    assert result["handler_median_ns"] == {"echo": 29, "majority_vote": 31}
    assert result["transport"] == (
        "rc_rdma_write_imm" if mode == "write_rpc" else "verbs_rc_send_recv"
    )


@pytest.mark.parametrize(
    "mode",
    [
        "poll_rpc",
        "doca_rpc",
        "staged_rpc",
        "collapsed_rpc",
        "early_rpc",
        "gpu_fence_rpc",
        "packed_rpc",
        "bf_rpc",
        "bf_profile",
    ],
)
def test_poll_rpc_requires_arrivals_without_receive_cqes(mode: str) -> None:
    _verify_completion(f"ok vram 70001 {mode} 4380 0", "vram", 70001, mode)
    with pytest.raises(RuntimeError):
        _verify_completion(f"ok vram 70001 {mode} 4380 70065", "vram", 70001, mode)
    assert _clock_mhz(StringIO("345 1000 70065"), mode, 70001) == 345
    for line in ("345 1000 70064", "0 1 70065", "1 0 70065", ""):
        with pytest.raises(ValueError):
            _clock_mhz(StringIO(line), mode, 70001)
    with pytest.raises(ValueError):
        _clock_mhz(StringIO("1 2 3"), "write_rpc", 1)


def test_dependent_load_probe() -> None:
    assert read_costs("8192 16384 4096") == {"device": 2, "mapped_host": 4}
    for line in ("1 1 0", "1 1 4095", "0 2 4096", "1 2"):
        with pytest.raises(ValueError):
            read_costs(line)


def test_vendor_peer_is_explicit_and_distinct() -> None:
    vendor = _report("vram", 2, [10, 12], "doca_rpc")
    staged = _report("vram", 2, [10, 12], "staged_rpc")
    assert vendor["implementation"] == "nvidia_doca_gpunetio"
    assert staged["implementation"] == "fqlink"
    assert vendor["transport"] == staged["transport"] == "rc_rdma_write"
    assert vendor["inline_payload"] is staged["inline_payload"] is False
    assert vendor["send_signal_interval"] == staged["send_signal_interval"] == 16
    with pytest.raises(RuntimeError):
        _verify_completion("ok vram 1 staged_rpc 5 0", "vram", 1, "doca_rpc")


@pytest.mark.parametrize(
    "mode",
    [
        "collapsed_rpc",
        "early_rpc",
        "gpu_fence_rpc",
        "packed_rpc",
        "bf_rpc",
        "bf_profile",
    ],
)
def test_collapsed_rpc_does_not_accept_baseline(mode: str) -> None:
    report = _report("vram", 2, [10, 15], mode)
    assert report["transport"] == "rc_rdma_write"
    assert report["inline_payload"] is True
    assert report["implementation"] == "fqlink"
    with pytest.raises(RuntimeError):
        _verify_completion("ok vram 1 poll_rpc 5 0", "vram", 1, mode)
    with pytest.raises(ValueError, match="require vram"):
        measure(
            Peer("a", "/peer", "nic", 0, 3),
            Peer("b", "/peer", "nic", 0, 3),
            "device",
            1,
            mode,
        )


def test_blueflame_rejects_packed_fallback() -> None:
    with pytest.raises(RuntimeError, match="completion"):
        _verify_completion("ok vram 129 packed_rpc 13 0", "vram", 129, "bf_rpc")
    _verify_completion("ok vram 129 bf_rpc 13 0", "vram", 129, "bf_rpc")


def test_blueflame_profile_accounts_for_both_local_intervals() -> None:
    client = "30 4 3 23\n"
    server = "19 5 6 8\n"
    times, stages = _profile([StringIO(client), StringIO(server)], 1, "bf_profile")
    assert times == [30]
    assert {name: data["p50"] for name, data in stages.items()} == {
        "client_prepare_send": 4,
        "client_push_and_notify": 3,
        "client_wait_reply": 23,
        "server_service": 19,
        "server_dispatch": 5,
        "server_prepare_send": 6,
        "server_push_and_notify": 8,
    }
    for left, right in (("31 4 3 23", server), (client, "18 5 6 8")):
        with pytest.raises(ValueError, match="inconsistent"):
            _profile([StringIO(left), StringIO(right)], 1, "bf_profile")
    with pytest.raises(RuntimeError, match="completion"):
        _verify_completion("ok vram 129 bf_rpc 13 0", "vram", 129, "bf_profile")


@pytest.mark.parametrize(
    "memory,mode", [("host", "host_write"), ("vram", "bf_loopback")]
)
def test_tagged_loopback_requires_matching_transport(memory: str, mode: str) -> None:
    result = _report(memory, 1, [9], mode)
    assert result["scope"] == "two_peer_loopback"
    assert result["handler_median_ns"] == {}
    assert result["transport"] == "rc_rdma_write"
    assert result["inline_payload"] is True
    assert result["send_signal_interval"] == 16
    assert result["slot_bytes"] == 64 and result["payload_bytes"] == 32
    assert result["host_posts_and_polls"] == (memory == "host")
    wrong = "host" if memory == "vram" else "vram"
    with pytest.raises(ValueError, match="require"):
        measure(
            Peer("a", "/peer", "nic", 0, 3),
            Peer("b", "/peer", "nic", 0, 3),
            wrong,
            1,
            mode,
        )
    prefix = f"ok {memory} 17 {mode}"
    suffix = " 81" if mode == "host_write" else ""
    _verify_completion(prefix + " 6 0" + suffix, memory, 17, mode)
    for bad in (" 5 0" + suffix, " 6 1" + suffix, " 6 0 80", ""):
        with pytest.raises(RuntimeError, match="completion"):
            _verify_completion(prefix + bad, memory, 17, mode)


@pytest.mark.parametrize(
    "mode,native", [("bf_loopback", "host_write"), ("bf_rpc", "host_rpc")]
)
def test_host_to_vram_preserves_peer_roles(mode: str, native: str) -> None:
    result = _report("host_to_vram", 2, [11, 13], mode)
    assert result["client_benchmark"] == native
    assert result["clock"] == "client_steady_clock"
    assert result["queue_owner"] == {"client": "cpu", "server": "gpu"}
    assert result["memory"] == {"client": "host", "server": "gpu"}
    assert result["host_posts_and_polls"] is True
    assert result["gpu_memory_registered"] is True
    assert result["hardware_feedback"] is False
    assert bool(result["handler_median_ns"]) == (mode == "bf_rpc")
    _verify_completion(f"ok host 17 {native} 6 0 81", "host", 17, native)
    with pytest.raises(RuntimeError, match="completion"):
        _verify_completion(f"ok host 17 {native} 6 0 80", "host", 17, native)


def test_host_rpc_cannot_accept_an_echoed_request() -> None:
    with pytest.raises(RuntimeError, match="completion"):
        _verify_completion("ok host 17 host_write 6 0 81", "host", 17, "host_rpc")
    for mode in ("rpc", "host_write", "bf_profile", "doca_rpc"):
        with pytest.raises(ValueError, match="host_to_vram"):
            measure(
                Peer("a", "/peer", "nic", 0, 3),
                Peer("b", "/peer", "nic", 0, 3),
                "host_to_vram",
                17,
                mode,
            )


def test_qp_cost_includes_probes_and_warmup() -> None:
    report = _selection(
        StringIO("selected 1 100 500 50 660 1000\n10 21 200\n10 19 180\n"),
        StringIO("selected 1\n"),
        2,
        16,
        10,
    )
    assert report["total_probe_calls"] == 160
    assert report["startup_ns"] == 650
    assert report["first_verified_request_ns"] == 660
    assert report["measured_loop_ns"] == 350
    assert report["client_amortized_ns"] == 100
    assert report["startup_per_request_ns"] == 65
    baseline = _selection(
        StringIO("selected 0 100 0 40 150 180\n"), StringIO("selected 0\n"), 1, 256, 2
    )
    assert baseline["total_probe_calls"] == 0
    assert baseline["scores"] == []


@pytest.mark.parametrize(
    "winner,peer,search,scores",
    [
        (0, 1, 500, "10 20 160\n12 21 180"),
        (1, 1, 500, "10 20 160\n12 21 180"),
        (1, 1, 500, "10 20 160\n10 20 160"),
        (0, 0, 100, "10 20 160\n12 21 180"),
        (0, 0, 500, "10 9 160\n12 21 180"),
        (0, 0, 0, "10 20 160\n12 21 180"),
        (0, 0, 1000, "10 20 160\n12 21 180"),
    ],
)
def test_qp_rejects_invalid_accounting(
    winner: int, peer: int, search: int, scores: str
) -> None:
    with pytest.raises(ValueError):
        _selection(
            StringIO(f"selected {winner} 100 {search} 50 660 1000\n{scores}\n"),
            StringIO(f"selected {peer}\n"),
            2,
            16,
            10,
        )


@pytest.mark.parametrize(
    "size,probes", [(0, 16), (9, 16), (2, 0), (2, 17), (2, 4112), (None, 32)]
)
def test_qp_limits_before_ssh(size: int | None, probes: int) -> None:
    with pytest.raises(ValueError):
        measure(
            Peer("a", "/peer", "nic", 0, 3),
            Peer("b", "/peer", "nic", 0, 3),
            "host_to_vram",
            17,
            "bf_rpc",
            qp_candidates=size,
            probe_samples=probes,
        )


def test_pool_validates_tails_and_windows() -> None:
    rows = "elapsed 12 321\n100000 6000 7000 8000 10000 14000 3 0\n16 6000 7000 7000 7000 7000 0 0\n100016 6000 7000 8000 10000 14000 3 0\n"
    result = _read_task(StringIO(rows), 100016)
    assert result["deadline_miss_rate"] == 3 / 100016
    for bad in (
        rows.replace("14000 3", "14000 1", 1),
        rows.replace("14000 3", "9000 3"),
        rows.replace("100000 ", "99999 "),
        rows.replace("14000 3", "14000 0"),
        rows.replace("14000 3 0", "50001 3 0"),
        rows.replace("14000 3 0", "50001 3 4"),
        rows.replace("14000 3 0", "50001 3 1").replace("50001 3 1", "50001 3 2", 1),
        rows[:-10],
    ):
        with pytest.raises(ValueError):
            _read_task(StringIO(bad), 100016)


def test_pool_rejects_changed_queue_and_invalidates_session() -> None:
    times = "16 100 120 120 120 120 0 0\n"
    client = StringIO("elapsed 1 2000\n" + times * 2 + "done 1 91 480\n")
    server = StringIO("ok vram 16 bf_rpc 5 0\n200 100 80\ndone 1 93 480\n")
    session = Session([StringIO(), StringIO()], [client, server], 1, [91, 92], 400)
    for n in (0, 17, 10000016):
        with pytest.raises(ValueError):
            session.run(n)
    with pytest.raises(RuntimeError, match="identity"):
        session.run(16)
    with pytest.raises(RuntimeError, match="unavailable"):
        session.run(16)


def test_pool_rejects_invalid_options_before_launch() -> None:
    a, b = Peer("a", "/peer", "nic", 0, 3), Peer("b", "/peer", "nic", 0, 3)
    for size, probes in ((0, 16), (9, 16), (4, 17)):
        with pytest.raises(ValueError), open_session(a, b, size, probes):
            pytest.fail("invalid pool opened")


def test_adaptive_requires_sustained_slow_windows_and_holds_standby() -> None:
    slow, good = {"p99": 7001}, {"p99": 7000}
    routes = _Routes([2, 0, 1])
    assert routes.observe([slow, good, slow]) == 2
    assert routes.observe([slow]) == 0
    for _ in range(3):
        assert routes.observe([slow, slow]) == 0
    assert routes.observe([good]) == 0
    assert routes.observe([slow, slow]) == 1
    assert _Routes([0]).observe([slow, slow]) == 0


def test_spike_trace_checks_misses_sequence_and_clock_order() -> None:
    event = "64 100 200 10101 1 2 0 1 9000\n"
    assert _trace(StringIO("trace 1 0\n" + event), 64, 16, 1)["dropped"] == 0
    for line in (
        "trace 0 1\n",
        "trace 1 0\n" + event.replace("9000", "9902"),
        "trace 1 0\n" + event.replace("64", "80"),
        "trace 1 0\n" + event.replace("200", "20"),
        "trace 1 0\n" + event.replace("10101", "10100"),
    ):
        with pytest.raises(ValueError):
            _trace(StringIO(line), 64, 16, 1)
    with pytest.raises(ValueError):
        _trace(StringIO("trace 2 0\n" + event * 2), 64, 16, 2)


def test_gpu_trace_requires_matching_sequences_and_durations() -> None:
    trace = {"events": [{"sequence": 77}]}
    control = StringIO()
    _correlate(control, StringIO("77 250 6500 12870\n"), trace)
    assert control.getvalue() == "1 77\n"
    assert trace["events"][0]["gpu_service_ns"] == 250
    for line in ("78 250 6500 12870", "77 6501 6500 12870", "77 250 6500 0"):
        with pytest.raises(ValueError):
            _correlate(StringIO(), StringIO(line), trace)
    empty = StringIO()
    _correlate(empty, StringIO(), {"events": []})
    assert empty.getvalue() == "0\n"


def test_adaptive_rejects_bad_standby_counter_without_retry() -> None:
    commands = [StringIO(), StringIO()]
    # The standby starts at 320 and should retire at 400.
    client, server = StringIO(), StringIO()
    for index, end in [(0, 480), (0, 560), (1, 401)]:
        times = "16 7050 7050 7050 7050 7050 0 0\n"
        client.write(
            "elapsed 1 2000\n" + times * 2 + f"done {index} {91+index} {end}\n"
        )
        server.write(
            f"ok vram 16 bf_rpc 5 0\n200 100 80\ndone {index} {81+index} {end}\n"
        )
    client.seek(0)
    server.seek(0)
    session = Session(
        commands,
        [client, server],
        0,
        [91, 81],
        400,
        queues=[[91, 81], [92, 82]],
        routes=_Routes([0, 1]),
    )
    with pytest.raises(ValueError):
        session.run(16, test_delay_us=101)
    assert session.run(16)["next_index"] == 0
    assert session.run(16)["next_index"] == 1
    with pytest.raises(RuntimeError, match="sequence"):
        session.run(16)
    with pytest.raises(RuntimeError, match="unavailable"):
        session.run(16)
    for stream in commands:
        assert stream.getvalue().splitlines() == [
            "route 0 400 0 0 16",
            "route 0 480 0 0 16",
            "route 1 320 0 0 16",
        ]


def test_interrupt_counts_follow_sparse_cpu_headers() -> None:
    table = (
        "CPU0 CPU3\n 2: 3 4 controller 9\n 11: 2 1 device\n LOC: 20 21 timer\n ERR: 0"
    )
    assert interrupts(table, devices=True) == {0: 5, 3: 5}
    assert interrupts("CPU1 CPU4\n NET_RX: 77 22\n TIMER: 3 4", devices=False) == {
        1: 80,
        4: 26,
    }
    for malformed in ("", "CPU0 CPU0", "CPU0 CPU1\n 2: 5"):
        with pytest.raises(ValueError):
            interrupts(malformed, devices=True)


def test_cpu_trial_validates_pin_and_switch_counters() -> None:
    row = "cpu 3 3 3 2000 1900 0 1"
    assert _cpu_trial(StringIO(row), 3)["involuntary_switches"] == 1
    assert _cpu_trial(StringIO("cpu -1 4 2 900 800 0 1"), -1)["end_cpu"] == 2
    for bad in (
        row.replace("3 3 3", "3 3 4"),
        row.replace("0 1", "0 -1"),
        row.replace("cpu 3", "cpu 4"),
    ):
        with pytest.raises(ValueError):
            _cpu_trial(StringIO(bad), 3)
    session = Session([], [], 0, [1, 2], 80)
    for cpu in (-2, 1024, True):
        with pytest.raises(ValueError, match="CPU"):
            session.run(16, client_cpu=cpu)


def test_long_gpu_run_is_limited_to_vram_blueflame() -> None:
    a, b = Peer("a", "/peer", "nic", 0, 3), Peer("b", "/peer", "nic", 0, 3)
    for memory, mode, n in (
        ("host_to_vram", "bf_rpc", 100001),
        ("vram", "bf_profile", 100001),
        ("vram", "bf_rpc", 10000001),
    ):
        with pytest.raises(ValueError):
            measure(a, b, memory, n, mode)
    assert shlex.split(a.command("client", "vram", 100001, "bf_rpc")[-1])[:2] == [
        "timeout",
        "300",
    ]
