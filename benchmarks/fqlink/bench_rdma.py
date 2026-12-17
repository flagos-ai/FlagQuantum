"""Run the native FQLink peer on two explicitly selected SSH hosts."""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import statistics
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass
from ipaddress import IPv6Address
from time import perf_counter_ns
from typing import IO

from flagquantum.compute.realtime import function_id

BLUEFLAME_MODES = ("bf_rpc", "bf_profile", "bf_loopback")
PACKED_MODES = ("packed_rpc", *BLUEFLAME_MODES)
EARLY_MODES = ("early_rpc", "gpu_fence_rpc", *PACKED_MODES)
COLLAPSED_MODES = ("collapsed_rpc", *EARLY_MODES)
INLINE_MODES = ("inline_rpc", "write_rpc", "poll_rpc", *COLLAPSED_MODES)
BATCHED_MODES = (*INLINE_MODES, "staged_rpc", "doca_rpc")
POLL_MODES = ("poll_rpc", "staged_rpc", "doca_rpc", *COLLAPSED_MODES)
WRITE_MODES = ("write", "host_write", *POLL_MODES)
BENCHMARKS = (
    "rpc",
    "host_write",
    *BATCHED_MODES,
    "loopback",
    "write",
    "doorbell",
    "breakdown",
)
PROFILE = ("doorbell", "breakdown", "bf_profile")
MIXED = "host_to_vram"
DEVICE_MODES = ("device", "vram")


@dataclass(frozen=True)
class Peer:
    host: str
    executable: str
    device: str
    gpu: int
    gid_index: int

    def command(
        self,
        role: str,
        memory: str,
        samples: int,
        benchmark: str = "rpc",
        qp_candidates: int | None = None,
        probe_samples: int = 256,
        pool_mode: str | None = None,
    ) -> list[str]:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.host):
            raise ValueError("expected an SSH config alias")
        if (
            not self.executable.startswith("/")
            or self.gpu < 0
            or not 0 <= self.gid_index <= 255
        ):
            raise ValueError("invalid executable, GPU or GID index")
        remote = shlex.join(
            [
                "timeout",
                ("300" if samples > 100000 else "90") if pool_mode is None else "0",
                "env",
                "CUDA_DEVICE_ORDER=PCI_BUS_ID",
                "MLX5_SCATTER_TO_CQE=0",
                f"CUDA_VISIBLE_DEVICES={self.gpu}",
                self.executable,
                role,
                memory,
                self.device,
                str(self.gid_index),
                str(samples),
                str(function_id("echo")),
                str(function_id("majority_decode")),
                *([] if benchmark == "rpc" else [benchmark]),
                *(
                    []
                    if qp_candidates is None
                    else [str(qp_candidates), str(probe_samples)]
                ),
                *([] if pool_mode is None else [pool_mode]),
            ]
        )
        return [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=2",
            self.host,
            remote,
        ]


def _endpoint(stream: IO[str]) -> str:
    parts = stream.readline(128).split()
    if len(parts) != 2 or not 0 < int(parts[1]) <= 0xFFFFFF:
        raise ValueError("invalid or missing queue pair")
    return f"{IPv6Address(parts[0])} {int(parts[1])}"


def _inbox(stream: IO[str]) -> str:
    fields = stream.readline(96).split()
    if len(fields) == 2 and all(x.isascii() and x.isdecimal() for x in fields):
        address, key = map(int, fields)
        if 0 < address < 2**64 and address % 64 == 0 and key < 2**32:
            return f"{address} {key}"
    raise ValueError("invalid remote inbox")


def _completion_counts(benchmark: str, samples: int) -> dict[str, int]:
    total = samples + 64
    return {
        "send": (
            (total + 15) // 16
            if benchmark in ("host_write", "host_rpc", *BATCHED_MODES)
            else total
        ),
        "receive": 0 if benchmark in ("host_rpc", *WRITE_MODES) else total,
    }


def _verify_completion(
    line: str, memory: str, samples: int, benchmark: str = "rpc"
) -> None:
    expected = f"ok {memory} {samples}"
    if benchmark != "rpc":
        expected += " " + benchmark
    if memory in DEVICE_MODES:
        counts = _completion_counts(benchmark, samples)
        expected += f" {counts['send']} {counts['receive']}"
    if benchmark in ("host_write", "host_rpc"):
        counts = _completion_counts(benchmark, samples)
        expected += f" {counts['send']} 0 {samples + 64}"
    if line.strip() != expected:
        raise RuntimeError("peer failed RPC verification or completion")


def _clock_mhz(stream: IO[str], benchmark: str, samples: int) -> float:
    fields = stream.readline(128).split()
    if len(fields) != 3:
        raise ValueError("missing GPU timing or slot counts")
    cycles, elapsed_ns, updates = map(int, fields)
    if min(cycles, elapsed_ns) <= 0 or updates != (
        samples + 64 if benchmark in POLL_MODES else 0
    ):
        raise ValueError("invalid GPU timing or slot counts")
    return 1000 * cycles / elapsed_ns


def _percentiles(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    return {
        f"p{p}": ordered[math.ceil(p * len(values) / 100) - 1]
        for p in (50, 99, 99.9, 100)
    }


def _profile(
    outputs: list[IO[str]], samples: int, benchmark: str
) -> tuple[list[int], dict[str, dict[str, int]]]:
    stages = {}
    times = []
    for peer, stream in zip(("client", "server"), outputs, strict=True):
        rows = []
        for _ in range(samples):
            row = [int(x) for x in stream.readline(128).split()]
            if len(row) != 4 or min(row) < 0:
                raise ValueError("invalid timing row")
            if (peer == "client" or benchmark == "bf_profile") and row[0] != sum(
                row[1:]
            ):
                raise ValueError(f"inconsistent {peer} timing")
            if peer == "client":
                times.append(row[0])
            rows.append(row)
        names = (
            ("rtt", "prepare_send", "mmio_and_fence", "wait_both_cqes")
            if peer == "client"
            else ("dispatch", "rearm", "prepare_send", "mmio_and_fence")
        )
        if benchmark == "bf_profile":
            names = (
                ("rtt", "prepare_send", "push_and_notify", "wait_reply")
                if peer == "client"
                else ("service", "dispatch", "prepare_send", "push_and_notify")
            )
        for index, stage in enumerate(names):
            if stage != "rtt" and (
                benchmark != "doorbell" or stage == "mmio_and_fence"
            ):
                stages[f"{peer}_{stage}"] = _percentiles([row[index] for row in rows])
    return times, stages


def _latency(stream: IO[str], count: int) -> dict[str, int]:
    n, p50, p99, p999, p9999, maximum, misses, severe = map(
        int, stream.readline(192).split()
    )
    if (
        n != count
        or not 0 < p50 <= p99 <= p999 <= p9999 <= maximum
        or not 0 <= severe <= misses <= n
        or (maximum > 50000) != bool(severe)
        or (maximum > 10000) != bool(misses)
    ):
        raise ValueError("invalid latency summary")
    return dict(
        samples=n,
        p50=p50,
        p99=p99,
        **{"p99.9": p999, "p99.99": p9999},
        p100=maximum,
        above_10us=misses,
        above_50us=severe,
    )


def _windows(
    stream: IO[str], count: int
) -> tuple[list[dict[str, int]], dict[str, int]]:
    windows = [
        _latency(stream, min(100000, count - i)) for i in range(0, count, 100000)
    ]
    total = _latency(stream, count)
    if (
        sum(w["above_10us"] for w in windows) != total["above_10us"]
        or sum(w["above_50us"] for w in windows) != total["above_50us"]
        or max(w["p100"] for w in windows) != total["p100"]
    ):
        raise ValueError("window totals disagree")
    return windows, total


def _metadata(memory: str, samples: int, benchmark: str) -> dict[str, object]:
    tagged = benchmark in ("host_write", "bf_loopback")
    raw = tagged or benchmark in ("loopback", "write")
    transport = "verbs_rc_send_recv"
    if benchmark in WRITE_MODES:
        transport = "rc_rdma_write"
    elif benchmark == "write_rpc":
        transport = "rc_rdma_write_imm"
    report: dict[str, object] = {
        "benchmark": benchmark,
        "implementation": (
            "nvidia_doca_gpunetio" if benchmark == "doca_rpc" else "fqlink"
        ),
        "world_size": 2,
        "local_world_size": 1,
        "node_count": 2,
        "rank_ownership": {"0": "client", "1": "server"},
        "distribution_semantics": "point_to_point",
        "scalability_claim_allowed": False,
        "blockers": ["single outstanding request", "no quantum controller"],
        "scope": "two_peer_loopback" if raw else "two_peer_rpc",
        "transport": transport,
        "inline_payload": benchmark in ("host_write", *INLINE_MODES),
        "send_signal_interval": (
            16 if benchmark in ("host_write", "host_rpc", *BATCHED_MODES) else 1
        ),
        "communication": "64-byte request and reply",
        "memory": "gpu" if memory in DEVICE_MODES else memory,
        "mode": memory,
        "queue_storage": {"vram": "gpu", "device": "mapped_host"}.get(memory, "host"),
        "queue_owner": "gpu" if memory in DEVICE_MODES else "cpu",
        "gpu_memory_registered": memory in ("gpu", *DEVICE_MODES),
        "host_posts_and_polls": memory not in DEVICE_MODES,
        "hardware_feedback": False,
        "slot_bytes": 64,
        "clock": "gpu_globaltimer" if memory in DEVICE_MODES else "client_steady_clock",
        "payload_bytes": 32 if tagged else (64 if raw else 1),
        "samples": samples,
        "warmup": 64,
    }
    if memory == MIXED:
        report.update(
            memory={"client": "host", "server": "gpu"},
            queue_storage={"client": "host", "server": "gpu"},
            queue_owner={"client": "cpu", "server": "gpu"},
            gpu_memory_registered=True,
            gpu_peer="server",
            client_benchmark="host_rpc" if benchmark == "bf_rpc" else "host_write",
        )
    return report


def _report(
    memory: str, samples: int, times: list[int], benchmark: str = "rpc"
) -> dict[str, object]:
    if len(times) != samples or not times or min(times) <= 0:
        raise ValueError("incomplete or invalid RTT data")
    handlers = {
        name: statistics.median(times[i::2])
        for i, name in enumerate(("echo", "majority_vote"))
        if i < samples
    }
    report = _metadata(memory, samples, benchmark)
    report.update(
        handler_median_ns={} if report["scope"] == "two_peer_loopback" else handlers,
        jitter_stddev_ns=statistics.pstdev(times),
        latency_ns=_percentiles(times),
    )
    return report


def _selection(
    client: IO[str], server: IO[str], size: int, probes: int, samples: int
) -> dict[str, object]:
    fields = client.readline(256).split()
    if len(fields) != 7 or fields[0] != "selected":
        raise ValueError("missing QP selection timing")
    best, setup, search, warm, first, total = map(int, fields[1:])
    if not 0 <= best < size or server.readline(64).split() != ["selected", str(best)]:
        raise ValueError("peers disagree on selected QP")
    startup = setup + search + warm
    if (
        min(setup, warm) <= 0
        or search < 0
        or (size == 1) != (search == 0)
        or not startup < first <= total
    ):
        raise ValueError("invalid QP startup timing")
    scores = []
    for index in range(size if size > 1 else 0):
        p50, p99, cost = map(int, client.readline(128).split())
        if not 0 < p50 <= p99 <= cost:
            raise ValueError("invalid QP probe timing")
        scores.append(dict(index=index, p50_ns=p50, p99_ns=p99, rtt_sum_ns=cost))
    if scores and best != min(
        range(size), key=lambda i: (scores[i]["p50_ns"], scores[i]["p99_ns"])
    ):
        raise ValueError("incorrect QP selection")
    if sum(score["rtt_sum_ns"] for score in scores) > search:
        raise ValueError("probe time exceeds selection duration")
    return {
        "candidate_count": size,
        "selected_index": best,
        "scores": scores,
        "probes_per_candidate": probes if scores else 0,
        "probe_warmups_per_candidate": 64 if scores else 0,
        "total_probe_calls": len(scores) * (64 + probes),
        "setup_and_barrier_ns": setup,
        "probe_and_rank_ns": search,
        "winner_warmup_ns": warm,
        "startup_ns": startup,
        "first_verified_request_ns": first,
        "measured_loop_ns": total - startup,
        "client_total_ns": total,
        "startup_per_request_ns": startup / samples,
        "client_amortized_ns": total / samples,
    }


def measure(
    client: Peer,
    server: Peer,
    memory: str,
    samples: int,
    benchmark: str = "rpc",
    *,
    qp_candidates: int | None = None,
    probe_samples: int = 256,
) -> dict[str, object]:
    """Exchange only QP setup, barriers and final timing data over SSH."""
    started = perf_counter_ns()
    mixed = memory == MIXED
    limit = 10000000 if memory == "vram" and benchmark == "bf_rpc" else 100000
    if qp_candidates is not None:
        if not mixed or benchmark != "bf_rpc" or not 1 <= qp_candidates <= 8:
            raise ValueError(
                "QP selection requires host_to_vram bf_rpc and 1..8 candidates"
            )
        if not 16 <= probe_samples <= 4096 or probe_samples % 16:
            raise ValueError("probe samples must be a multiple of 16 in 16..4096")
    elif probe_samples != 256:
        raise ValueError("probe samples require QP selection")
    if mixed:
        if benchmark not in ("bf_loopback", "bf_rpc"):
            raise ValueError("host_to_vram requires bf_loopback or bf_rpc")
    elif benchmark == "host_write":
        if memory != "host":
            raise ValueError("host_write requires host memory")
    elif benchmark not in BENCHMARKS or (benchmark != "rpc" and memory != "vram"):
        raise ValueError("diagnostic benchmarks require vram")
    if (
        client.host == server.host
        or memory not in ("host", "gpu", MIXED, *DEVICE_MODES)
        or not 1 <= samples <= limit
    ):
        raise ValueError(
            f"require distinct hosts, valid memory mode and 1..{limit} samples"
        )
    endpoints_modes = ((memory, benchmark), (memory, benchmark))
    if mixed:
        client_mode = "host_rpc" if benchmark == "bf_rpc" else "host_write"
        endpoints_modes = (("host", client_mode), ("vram", benchmark))
    with ExitStack() as stack:
        workers = []
        outputs: list[IO[str]] = []
        for (role, peer), (storage, mode) in zip(
            (("client", client), ("server", server)), endpoints_modes, strict=True
        ):
            proc = stack.enter_context(
                subprocess.Popen(
                    peer.command(
                        role, storage, samples, mode, qp_candidates, probe_samples
                    ),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            stack.callback(proc.terminate)
            if proc.stdout is None or proc.stdin is None:
                raise RuntimeError("missing peer control pipe")
            workers.append(proc)
            outputs.append(proc.stdout)
        descriptors: list[list[str]] = [[], []]
        for _ in range(qp_candidates or 1):
            for lines, stream in zip(descriptors, outputs, strict=True):
                lines.append(_endpoint(stream))
                if qp_candidates is not None:
                    lines.append(_inbox(stream))
        for worker, lines in zip(workers, reversed(descriptors), strict=True):
            print("\n".join(lines), file=worker.stdin, flush=True)
        if qp_candidates is None and benchmark in ("write_rpc", *WRITE_MODES):
            slots = [_inbox(stream) for stream in outputs]
            for worker, slot in zip(workers, reversed(slots), strict=True):
                print(slot, file=worker.stdin, flush=True)
        if any(stream.readline().strip() != "ready" for stream in outputs):
            raise RuntimeError("peer setup failed")
        for worker in reversed(workers):
            print("go", file=worker.stdin, flush=True)
        if qp_candidates is not None:
            selection = _selection(
                outputs[0], outputs[1], qp_candidates, probe_samples, samples
            )
        for stream, (storage, mode) in zip(outputs, endpoints_modes, strict=True):
            _verify_completion(stream.readline(), storage, samples, mode)
        if benchmark in BATCHED_MODES:
            clocks = {
                role: _clock_mhz(stream, mode, samples)
                for role, stream, (_, mode) in zip(
                    ("client", "server"), outputs, endpoints_modes, strict=True
                )
                if mode in BATCHED_MODES
            }
        if samples > 100000:
            windows, total = _windows(outputs[0], samples)
            report = _metadata(memory, samples, benchmark)
            report.update(
                latency_ns=total,
                windows_ns=windows,
                deadline_miss_rate=total["above_10us"] / samples,
            )
        else:
            if benchmark in PROFILE:
                times, stages = _profile(outputs, samples, benchmark)
            else:
                times = [int(outputs[0].readline()) for _ in range(samples)]
            report = _report(memory, samples, times, benchmark)
        if any(worker.wait(timeout=10) for worker in workers):
            raise RuntimeError("peer exited unsuccessfully")
        if benchmark in PROFILE:
            report["stages_ns"] = stages
        if benchmark in BATCHED_MODES:
            report["effective_sm_mhz"] = clocks
        if benchmark in POLL_MODES:
            report["blueflame"] = benchmark in BLUEFLAME_MODES
            report["packed_frame_io"] = benchmark in PACKED_MODES
            report["collapsed_cq"] = benchmark in (*COLLAPSED_MODES, "doca_rpc")
            report["early_doorbell"] = benchmark in (*EARLY_MODES, "doca_rpc")
            report["submission_fence_scope"] = (
                "gpu"
                if benchmark in ("gpu_fence_rpc", "doca_rpc", *PACKED_MODES)
                else "system"
            )
        if benchmark in ("host_write", *POLL_MODES):
            report["frame_encoding"] = "16 tagged halfwords, 32 logical bytes"
        if benchmark in WRITE_MODES:
            report["verified_inbox_updates_per_peer"] = samples + 64
        if benchmark == "host_write":
            report["verified_host_completions_per_peer"] = _completion_counts(
                benchmark, samples
            )
        if memory in DEVICE_MODES:
            report["verified_device_completions_per_peer"] = _completion_counts(
                benchmark, samples
            )
        if mixed:
            counts = _completion_counts(benchmark, samples)
            report["verified_client_host_completions"] = counts
            report["verified_server_device_completions"] = counts
        if samples > 100000:
            wall = perf_counter_ns() - started
            report.update(
                coordinator_wall_ns=wall, coordinator_amortized_ns=wall / samples
            )
        if qp_candidates is not None:
            wall = perf_counter_ns() - started
            selection.update(
                coordinator_wall_ns=wall, coordinator_amortized_ns=wall / samples
            )
            report["qp_selection"] = selection
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("client", "server"):
        parser.add_argument(
            "--" + role,
            required=True,
            nargs=5,
            metavar=("SSH", "BINARY", "NIC", "GPU", "GID"),
        )
    parser.add_argument(
        "--memory", choices=("host", "gpu", MIXED, *DEVICE_MODES), required=True
    )
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="rpc")
    parser.add_argument("--qp-candidates", type=int)
    parser.add_argument("--probe-samples", type=int, default=256)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()

    def peer(values: list[str]) -> Peer:
        host, path, device, gpu, index = values
        return Peer(host, path, device, int(gpu), int(index))

    print(
        json.dumps(
            measure(
                peer(args.client),
                peer(args.server),
                args.memory,
                args.samples,
                args.benchmark,
                qp_candidates=args.qp_candidates,
                probe_samples=args.probe_samples,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
