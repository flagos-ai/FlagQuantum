"""Keep host-to-GPU RPC queues alive across independent benchmark tasks."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from typing import IO, cast

from .bench_rdma import (
    Peer,
    _clock_mhz,
    _endpoint,
    _inbox,
    _selection,
    _verify_completion,
    _windows,
)


def _read_task(stream: IO[str], count: int) -> dict[str, object]:
    label, warm, elapsed = stream.readline(128).split()
    if label != "elapsed" or min(int(warm), int(elapsed)) <= 0:
        raise ValueError("invalid task timing")
    windows, total = _windows(stream, count)
    return dict(
        samples=count,
        warmup=64,
        warmup_ns=int(warm),
        measured_loop_ns=int(elapsed),
        latency_ns=total,
        windows_ns=windows,
        deadline_miss_rate=total["above_10us"] / count,
    )


class _Routes:
    """Use two trailing windows and hold a replacement for three tasks."""

    def __init__(self, order: list[int]):
        self.order = order.copy()
        self.slow = 0
        self.cooldown = 0

    def observe(self, windows: list[dict[str, int]]) -> int:
        for window in windows:
            self.slow = min(2, self.slow + 1) if window["p99"] > 7000 else 0
        if self.cooldown:
            self.cooldown -= 1
        elif self.slow == 2 and len(self.order) > 1:
            self.order.append(self.order.pop(0))
            self.cooldown = 3
            self.slow = 0
        return self.order[0]


def _trace(stream: IO[str], first: int, count: int, misses: int) -> dict[str, object]:
    label, size, dropped = stream.readline(64).split()
    if (
        label != "trace"
        or int(size) != min(misses, 4096)
        or int(dropped) != misses - int(size)
    ):
        raise ValueError("invalid trace counts")
    events = []
    previous = first - 1
    for _ in range(int(size)):
        seq, start, sent, end, before, after, voluntary, forced, gap = map(
            int, stream.readline(256).split()
        )
        if not (
            previous < seq < first + count
            and 0 < start <= sent <= end
            and end - start > 10000
            and 0 <= gap <= end - sent
            and min(voluntary, forced) >= 0
        ):
            raise ValueError("invalid spike trace")
        events.append(
            dict(
                sequence=seq,
                start_ns=start,
                send_return_ns=sent,
                receive_ns=end,
                cpu_before=before,
                cpu_after=after,
                voluntary_delta=voluntary,
                involuntary_delta=forced,
                max_poll_gap_ns=gap,
            )
        )
        previous = seq
    return dict(events=events, dropped=int(dropped))


def _correlate(control: IO[str], server: IO[str], trace: dict[str, object]) -> None:
    events = cast(list[dict[str, int]], trace["events"])
    print(
        len(events), *(event["sequence"] for event in events), file=control, flush=True
    )
    for event in events:
        seq, service, interval, cycles = map(int, server.readline(128).split())
        if (
            seq != event["sequence"]
            or not 0 <= service <= interval
            or min(interval, cycles) <= 0
        ):
            raise ValueError("invalid GPU trace")
        event.update(
            gpu_service_ns=service,
            gpu_reply_interval_ns=interval,
            gpu_interval_cycles=cycles,
        )


def _cpu_trial(stream: IO[str], requested: int) -> dict[str, int]:
    label, *fields = stream.readline(192).split()
    cpu, start, end, wall, active, voluntary, forced = map(int, fields)
    if (
        label != "cpu"
        or cpu != requested
        or min(start, end, voluntary, forced) < 0
        or min(wall, active) <= 0
        or (cpu != -1 and (start != cpu or end != cpu))
    ):
        raise ValueError("invalid client CPU trial")
    return dict(
        requested=cpu,
        start_cpu=start,
        end_cpu=end,
        wall_ns=wall,
        thread_cpu_ns=active,
        voluntary_switches=voluntary,
        involuntary_switches=forced,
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
        *,
        queues: list[list[int]] | None = None,
        routes: _Routes | None = None,
        trace: bool = False,
    ):
        self._inputs = inputs
        self._outputs = outputs
        self._index = index
        if routes and (queues is None or routes.order[0] != index):
            raise ValueError("adaptive routing requires a ranked queue pool")
        self._queues = queues or [ids] * (index + 1)
        self._offsets = [first - 80] * len(self._queues)
        self._offsets[index] = first
        self._routes = routes
        self._trace = trace
        self._ready = True

    def run(
        self,
        samples: int,
        *,
        test_delay_us: int = 0,
        hint_poll: bool = False,
        client_cpu: int | None = None,
    ) -> dict[str, object]:
        if not self._ready:
            raise RuntimeError("session unavailable")
        if type(samples) is not int or not 16 <= samples <= 10000000 or samples % 16:
            raise ValueError("expected 16..10000000 samples in complete batches of 16")
        if type(test_delay_us) is not int or not 0 <= test_delay_us <= 100:
            raise ValueError("invalid test delay")
        if client_cpu is not None and (
            type(client_cpu) is not int or not -1 <= client_cpu < 1024
        ):
            raise ValueError("invalid client CPU")
        first = self._offsets[self._index]
        ids = self._queues[self._index]
        end = first + samples + 64
        if end > 0x7FFFFFFF:
            raise ValueError("session counter limit reached")
        self._ready = False
        start = perf_counter_ns()
        for stream in reversed(self._inputs):
            if client_cpu is not None and stream is self._inputs[0]:
                print("cpu", client_cpu, end=" ", file=stream)
            if hint_poll or self._routes or self._trace or test_delay_us:
                print(
                    "hint" if hint_poll else "route",
                    self._index,
                    first,
                    int(self._trace),
                    test_delay_us,
                    samples,
                    file=stream,
                    flush=True,
                )
            else:
                print("run", samples, file=stream, flush=True)
        client, server = self._outputs
        result = _read_task(client, samples)
        if client_cpu is not None:
            result["client_cpu"] = _cpu_trial(client, client_cpu)
        if self._trace:
            summary = cast(dict[str, int], result["latency_ns"])
            result["trace"] = _trace(client, first + 64, samples, summary["above_10us"])
        _verify_completion(server.readline(128), "vram", samples, "bf_rpc")
        mhz = _clock_mhz(server, "bf_rpc", samples)
        if self._trace:
            _correlate(
                self._inputs[1], server, cast(dict[str, object], result["trace"])
            )
        for output, number in zip(self._outputs, ids, strict=True):
            if output.readline(128).strip() != f"done {self._index} {number} {end}":
                raise RuntimeError("queue identity or sequence changed")
        result.update(
            first_sequence=first,
            qp_numbers=ids.copy(),
            test_delay_us=test_delay_us,
            hint_poll=hint_poll,
            next_sequence=end,
            selected_index=self._index,
            verified_arrivals_per_peer=samples + 64,
            send_completions_per_peer=(samples + 64) // 16,
            server_sm_mhz=mhz,
        )
        self._offsets[self._index] = end
        if self._routes:
            windows = cast(list[dict[str, int]], result["windows_ns"])
            self._index = self._routes.observe(windows)
            result.update(
                next_index=self._index,
                cooldown_tasks=self._routes.cooldown,
                slow_windows=self._routes.slow,
            )
        result["coordinator_task_ns"] = perf_counter_ns() - start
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
    adaptive: bool = False,
    trace: bool = False,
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
        queues = [
            [int(lines[2 * i].split()[1]) for lines in descriptors]
            for i in range(candidates)
        ]
        if any(len(set(side)) != candidates for side in zip(*queues, strict=True)):
            raise RuntimeError("duplicate queue identity")
        scores = cast(list[dict[str, int]], info["scores"])
        order = [
            item["index"]
            for item in sorted(scores, key=lambda x: (x["p50_ns"], x["p99_ns"]))
        ] or [chosen]
        info.update(adaptive=adaptive, trace=trace, qp_numbers=queues)
        session = Session(
            inputs,
            outputs,
            chosen,
            ids,
            first,
            queues=queues,
            routes=_Routes(order) if adaptive else None,
            trace=trace,
        )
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
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--hint-poll", action="store_true")
    parser.add_argument(
        "--client-cpus",
        nargs="+",
        type=int,
        help="one CPU per task, -1 keeps launch affinity",
    )
    args = parser.parse_args()
    if args.client_cpus is not None and (
        len(args.client_cpus) != len(args.tasks)
        or any(not -1 <= cpu < 1024 for cpu in args.client_cpus)
    ):
        parser.error("provide one client CPU in -1..1023 per task")

    def peer(v: list[str]) -> Peer:
        return Peer(v[0], v[1], v[2], int(v[3]), int(v[4]))

    start = perf_counter_ns()
    with open_session(
        peer(args.client),
        peer(args.server),
        args.qp_candidates,
        args.probe_samples,
        parallel=not args.serial,
        adaptive=args.adaptive,
        trace=args.trace,
    ) as (session, info):
        tasks = [
            session.run(
                n,
                hint_poll=args.hint_poll,
                client_cpu=None if args.client_cpus is None else args.client_cpus[i],
            )
            for i, n in enumerate(args.tasks)
        ]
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
