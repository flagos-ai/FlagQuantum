"""Keep host-to-GPU RPC queues alive across independent benchmark tasks."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from typing import IO

from .bench_rdma import (
    Peer,
    _clock_mhz,
    _endpoint,
    _inbox,
    _selection,
    _verify_completion,
)


def _latency(stream: IO[str], count: int) -> dict[str, int]:
    n, p50, p99, p999, p9999, maximum, misses = map(int, stream.readline(192).split())
    if (
        n != count
        or not 0 < p50 <= p99 <= p999 <= p9999 <= maximum
        or not 0 <= misses <= n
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
    )


def _read_task(stream: IO[str], count: int) -> dict[str, object]:
    label, warm, elapsed = stream.readline(128).split()
    if label != "elapsed" or min(int(warm), int(elapsed)) <= 0:
        raise ValueError("invalid task timing")
    windows = [
        _latency(stream, min(100000, count - i)) for i in range(0, count, 100000)
    ]
    total = _latency(stream, count)
    if (
        sum(w["above_10us"] for w in windows) != total["above_10us"]
        or max(w["p100"] for w in windows) != total["p100"]
    ):
        raise ValueError("window totals disagree")
    return dict(
        samples=count,
        warmup=64,
        warmup_ns=int(warm),
        measured_loop_ns=int(elapsed),
        latency_ns=total,
        windows_ns=windows,
        deadline_miss_rate=total["above_10us"] / count,
    )


class Session:
    """One sequential owner. Failed commands invalidate this session."""

    def __init__(
        self,
        inputs: list[IO[str]],
        outputs: list[IO[str]],
        index: int,
        ids: list[int],
        first: int,
    ):
        self._inputs = inputs
        self._outputs = outputs
        self._index = index
        self._ids = ids
        self._first = first
        self._ready = True

    def run(self, samples: int) -> dict[str, object]:
        if not self._ready:
            raise RuntimeError("session unavailable")
        if not 16 <= samples <= 10000000 or samples % 16:
            raise ValueError("expected 16..10000000 samples in complete batches of 16")
        end = self._first + samples + 64
        if end > 0x7FFFFFFF:
            raise ValueError("session counter limit reached")
        self._ready = False
        start = perf_counter_ns()
        for stream in reversed(self._inputs):
            print("run", samples, file=stream, flush=True)
        client, server = self._outputs
        result = _read_task(client, samples)
        _verify_completion(server.readline(128), "vram", samples, "bf_rpc")
        mhz = _clock_mhz(server, "bf_rpc", samples)
        for output, number in zip(self._outputs, self._ids, strict=True):
            if output.readline(128).strip() != f"done {self._index} {number} {end}":
                raise RuntimeError("queue identity or sequence changed")
        result.update(
            first_sequence=self._first,
            next_sequence=end,
            selected_index=self._index,
            verified_arrivals_per_peer=samples + 64,
            send_completions_per_peer=(samples + 64) // 16,
            server_sm_mhz=mhz,
            coordinator_task_ns=perf_counter_ns() - start,
        )
        self._first = end
        self._ready = True
        return result


@contextmanager
def open_session(
    client: Peer,
    server: Peer,
    candidates: int = 8,
    probes: int = 256,
    *,
    parallel: bool = True,
) -> Iterator[tuple[Session, dict[str, object]]]:
    """Create the pool once and validate a short continuation before handing it out."""
    if (
        client.host == server.host
        or not 1 <= candidates <= 8
        or not 16 <= probes <= 4096
        or probes % 16
    ):
        raise ValueError("invalid peers, candidate count or probe batch")
    started = perf_counter_ns()
    mode = "parallel" if parallel else "serial"
    with ExitStack() as stack:
        inputs: list[IO[str]] = []
        outputs: list[IO[str]] = []
        workers: list[subprocess.Popen[str]] = []
        for role, peer, memory, bench in (
            ("client", client, "host", "host_rpc"),
            ("server", server, "vram", "bf_rpc"),
        ):
            command = peer.command(role, memory, 16, bench, candidates, probes, mode)
            worker = stack.enter_context(
                subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
                )
            )
            workers.append(worker)
            stack.callback(worker.terminate)
            if worker.stdin is None or worker.stdout is None:
                raise RuntimeError("missing control pipe")
            inputs.append(worker.stdin)
            outputs.append(worker.stdout)
        descriptors: list[list[str]] = [[], []]
        for _ in range(candidates):
            for lines, stream in zip(descriptors, outputs, strict=True):
                lines.extend((_endpoint(stream), _inbox(stream)))
        for stream, lines in zip(inputs, reversed(descriptors), strict=True):
            print("\n".join(lines), file=stream, flush=True)
        if any(s.readline(64).strip() != "ready" for s in outputs):
            raise RuntimeError("pool setup failed")
        for stream in reversed(inputs):
            print("go", file=stream, flush=True)
        info = _selection(outputs[0], outputs[1], candidates, probes, 16)
        _verify_completion(outputs[0].readline(128), "host", 16, "host_rpc")
        _verify_completion(outputs[1].readline(128), "vram", 16, "bf_rpc")
        _clock_mhz(outputs[1], "bf_rpc", 16)
        if min(int(outputs[0].readline(64)) for _ in range(16)) <= 0:
            raise ValueError("invalid startup sample")
        first = 80 + (probes + 64 if candidates > 1 else 0)
        chosen = info["selected_index"]
        assert isinstance(chosen, int)
        ids = []
        for role, stream, lines in zip(
            ("client", "server"), outputs, descriptors, strict=True
        ):
            label, index, number, offset, create, connect = stream.readline(160).split()
            if (
                label != "pool"
                or int(index) != chosen
                or number != lines[2 * chosen].split()[1]
                or int(offset) != first
                or min(int(create), int(connect)) <= 0
            ):
                raise RuntimeError("invalid pool identity or counters")
            ids.append(int(number))
            info[role + "_create_ns"] = int(create)
            info[role + "_connect_ns"] = int(connect)
        info.update(mode=mode, coordinator_open_ns=perf_counter_ns() - started)
        session = Session(inputs, outputs, chosen, ids, first)
        try:
            yield session, info
            for stream in inputs:
                print("close", file=stream, flush=True)
            if any(w.wait(timeout=30) for w in workers):
                raise RuntimeError("pool teardown failed")
        finally:
            session._ready = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("client", "server"):
        parser.add_argument(
            "--" + name,
            required=True,
            nargs=5,
            metavar=("SSH", "BINARY", "NIC", "GPU", "GID"),
        )
    parser.add_argument("--tasks", required=True, nargs="+", type=int)
    parser.add_argument("--qp-candidates", type=int, default=8)
    parser.add_argument("--probe-samples", type=int, default=256)
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()

    def peer(v: list[str]) -> Peer:
        return Peer(v[0], v[1], v[2], int(v[3]), int(v[4]))

    start = perf_counter_ns()
    with open_session(
        peer(args.client),
        peer(args.server),
        args.qp_candidates,
        args.probe_samples,
        parallel=not args.serial,
    ) as (session, info):
        tasks = [session.run(n) for n in args.tasks]
    wall = perf_counter_ns() - start
    print(
        json.dumps(
            dict(
                benchmark="bf_rpc",
                mode="host_to_vram",
                world_size=2,
                local_world_size=1,
                node_count=2,
                rank_ownership={"0": "client", "1": "server"},
                memory={"client": "host", "server": "gpu"},
                communication="64-byte request and reply",
                distribution_semantics="point_to_point",
                scalability_claim_allowed=False,
                blockers=["single outstanding request", "no quantum controller"],
                hardware_feedback=False,
                clock="client_steady_clock",
                initialization=info,
                tasks=tasks,
                coordinator_wall_ns=wall,
                coordinator_amortized_ns=wall / sum(args.tasks),
            )
        )
    )


if __name__ == "__main__":
    main()
