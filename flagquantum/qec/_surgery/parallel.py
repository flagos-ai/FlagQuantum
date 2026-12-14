"""Schedule independent detector histories on a shared logical clock."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from typing import Any

import numpy as np

from flagquantum.qec._surgery.continuous import _Continuous
from flagquantum.qec._surgery.probe import _Program
from flagquantum.qec._surgery.vm import _Machine, _Row


class _Parallel(_Continuous):
    """Workers decode local histories. Only the dispatcher mutates the logical state."""

    def __init__(self, plan: _Row, *args: Any, **kwargs: Any) -> None:
        super().__init__(plan, *args, **kwargs)
        # Stim initializes its NumPy binding lazily on the first array read.
        # Do this on the dispatcher to avoid concurrent native import locks.
        import stim

        init = stim.FlipSimulator(batch_size=1, seed=0)
        init.do(stim.Circuit("DETECTOR"))
        init.get_detector_flips(detector_index=0)
        self._templates: dict[tuple[Any, ...], _Program] = {}
        self._template_lock = Lock()
        self.end = plan["cycles"]
        self.peak = plan["peak_parallel"]
        self.covered = [0] * self.n
        self.until = [0] * self.n
        self.lanes: list[list[_Row]] = [[] for _ in self.until]
        self.jobs: dict[int, tuple[tuple[int, ...], Any, Future]] = {}
        self.pool: ThreadPoolExecutor

    def _compile(self, events: list[_Row], wire: int | None, width: int) -> _Program:
        # Repeated lanes share only immutable circuits and decoding graphs.
        # Absolute addresses, sampled flips and decoder state stay per probe.
        if self.hybrid is None:
            return super()._compile(events, wire, width)
        key = (
            width,
            wire,
            tuple(
                (
                    e["op"],
                    tuple(e["wires"]),
                    e.get("stage"),
                    e.get("patch"),
                    e.get("steps"),
                    e["end"] - e["start"],
                )
                for e in events
            ),
        )
        with self._template_lock:
            if key not in self._templates:
                if len(self._templates) >= (4 if self.d >= 9 else 12):
                    self._templates.pop(next(iter(self._templates)))
                program = super()._compile(events, wire, width)
                program.backend = self.matching_backend
                self._templates[key] = program
            return self._templates[key]

    def _submit(
        self,
        wires: tuple[int, ...],
        events: list[_Row],
        rows: Any,
        inject: bool = False,
    ) -> Future | None:
        if not events or not len(rows):
            return None
        # A branch may partition the shots, but each resulting probe must
        # span a contiguous time interval.
        cursor = events[0]["start"]
        for event in events:
            if event["start"] != cursor:
                raise RuntimeError("discontinuous decoder lane")
            cursor = event["end"]
        for q in wires:
            self.covered[q] += (cursor - events[0]["start"]) * len(rows)
        local = [
            dict(e, wires=[wires.index(q) for q in e.get("wires", ())]) for e in events
        ]
        self.counts["probes"] += 1
        job = self.pool.submit(
            self._decode,
            local,
            wires,
            0 if inject else None,
            len(rows),
            self.counts["probes"],
        )
        if not inject:
            self.jobs[self.counts["probes"]] = (wires, rows, job)
        return job

    def _collect(self, wires: tuple[int, ...], job: Future) -> Any:
        decoded, counts, history = job.result()
        counts["wire_shot_cycles"] = counts.pop("extraction_shot_cycles") * len(wires)
        for record in history:
            record["wires"] = list(wires)
        self._merge_stats(counts, history)
        return decoded

    def _drain(self, wires: tuple[int, ...]) -> None:
        for key, (group, rows, job) in list(self.jobs.items()):
            if not set(group).isdisjoint(wires):
                decoded = self._collect(group, job)
                for k, q in enumerate(group):
                    self._correct(dict(rows=rows, decoded=decoded), q, 2 * k)
                del self.jobs[key]

    def _pad(self, q: int, start: int) -> None:
        if self.until[q] > start:
            raise ValueError("overlapping operations on a data patch")
        if self.until[q] < start:
            self.lanes[q].append(dict(op="idle", start=self.until[q], end=start))
            self.counts["idle_wire_cycles"] += start - self.until[q]
            self.until[q] = start

    def _syndrome(self, e: _Row, ctx: _Row) -> None:
        q = e["wires"][0]
        self.counts["syndrome_rounds"] += len(ctx["rows"]) * e["rounds"]
        self.lanes[q].append(e)
        if len(e["wires"]) == 1 and e["stage"] == "split_xx":
            ctx["injection"] = self._submit((q,), self.lanes[q], ctx["rows"], True)
            self.lanes[q] = []

    def _read(self, e: _Row, ctx: _Row, q: int) -> None:
        ctx["decoded"] = self._collect((q,), ctx.pop("injection"))
        _Machine._read(self, e, ctx, q)

    def _decode_cx(self, ctx: _Row, q: int, target: int) -> None:
        self._drain((q, target))
        self._cx(q, target)

    def dispatch(self, e: _Row) -> None:
        wires = tuple(e["wires"])
        q = wires[0]
        start, end = e["start"], e["end"]
        name = e["op"]
        if name in (
            "transversal_h_rotate",
            "pauli_frame",
            "take_magic",
            "prepare_y",
            "move",
        ):
            self._drain(wires)
        if end > start:
            for t in wires:
                self._pad(t, start)
                self.until[t] = end
        if name == "move" and e["patch"] == "control" and e["direction"] == "out":
            # Close both independent prefixes before the joint channel.
            for t in wires:
                self._submit((t,), self.lanes[t], self.rows)
                self.lanes[t] = []
        if name == "prepare_y" and e["guard"]:
            ctx = self.contexts[e["slot"]]
            active = ctx[e["guard"]]
            skipped = np.setdiff1d(self.rows, active, assume_unique=True)
            duration = 5 * self.d
            idle = dict(op="skipped_y", start=start, end=start + duration)
            self._submit((q,), [*self.lanes[q], idle], skipped)
            self.counts["skipped_y_shot_cycles"] += duration * len(skipped)
            if not len(active):
                self.lanes[q] = []
        _Machine.dispatch(self, e)
        if end > start and name in ("move", "feedback", "pauli_frame"):
            self.lanes[q].append(e)
            self.counts[name + "_cycles"] += end - start
            if name == "move" and e["direction"] == "back":
                self._submit(wires, self.lanes[q], self.rows)
                self.lanes[q] = []

    def execute(self, events: Iterable[_Row], workers: int) -> _Row:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            self.pool = pool
            result = super().execute(events, workers)
        return dict(result, workers=workers, peak_parallel=self.peak)

    def result(self) -> _Row:
        for q in range(self.n):
            self._pad(q, self.end)
            self._submit((q,), self.lanes[q], self.rows)
        self._drain(tuple(range(self.n)))
        if any(total != self.end * self.shots for total in self.covered) or (
            self.counts["wire_shot_cycles"] != self.n * self.end * self.shots
        ):
            raise RuntimeError("incomplete parallel history")
        self.counts["extraction_shot_cycles"] = self.end * self.shots
        self.history.sort(key=lambda e: (e["start"], e["probe"]))
        return _Machine.result(self)
