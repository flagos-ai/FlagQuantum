"""Classical reservations for feedback on injected resources."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

from flagquantum.qec._surgery._types import _Row


@dataclass(frozen=True)
class _Timing:
    latency: int
    rate: int | None
    deadline: int | None
    decoders: int = 1
    streaming: bool = False
    profile: _Row | None = None
    window: int = 9
    commit: int = 3

    def validate(self, elastic: bool) -> None:
        for name, value, minimum in (
            ("controller_latency", self.latency, 0),
            ("decoder_rounds_per_cycle", self.rate, 1),
            ("feedback_deadline", self.deadline, 0),
        ):
            if value is None and name != "controller_latency":
                continue
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {name}")
        if (
            type(self.decoders) is not int
            or self.decoders < 1
            or type(self.streaming) is not bool
        ):
            raise ValueError("invalid decoder_count or streaming flag")
        if self.profile is not None:
            p = self.profile
            if (
                self.rate is not None
                or not isinstance(p, dict)
                or p.get("format") != "surgery.decoder.v1"
                or p.get("window") != self.window
                or p.get("commit") != self.commit
                or type(p.get("cycle_ns")) is not int
                or p["cycle_ns"] < 1
                or not isinstance(p.get("distances"), dict)
            ):
                raise ValueError(
                    "decoder_profile requires matching window and commit and replaces throughput"
                )
        if (
            (self.streaming or self.decoders != 1)
            and self.rate is None
            and self.profile is None
        ):
            raise ValueError(
                "decoder pool or streaming requires throughput or decoder_profile"
            )
        if self.enabled and not elastic:
            raise ValueError("controller timing requires elastic execution")

    @property
    def enabled(self) -> bool:
        return bool(
            self.latency
            or self.rate
            or self.profile is not None
            or self.deadline is not None
        )

    def segments(self, d: int) -> list[tuple[int, int]]:
        """Return cumulative release rounds and non-overlapping service costs."""
        work = 5 * d
        if self.profile is not None:
            row = self.profile["distances"].get(str(d))
            if not isinstance(row, dict):
                raise ValueError(f"decoder_profile missing distance {d}")
            ends = row.get("ends")
            costs = row.get("service_ns")
            if (
                not isinstance(ends, list)
                or not isinstance(costs, list)
                or not ends
                or len(ends) != len(costs)
                or any(type(x) is not int or x < 1 for x in ends + costs)
                or ends != sorted(set(ends))
                or ends[-1] != work
                or any(x < self.window for x in ends[:-1])
            ):
                raise ValueError("invalid decoder_profile segments")
            unit = self.profile["cycle_ns"]
            if not self.streaming:
                ends, costs = [work], [sum(costs)]
        else:
            ends = list(range(self.window, work, self.commit)) if self.streaming else []
            ends.append(work)
            costs = [
                b - a if self.rate else 0
                for a, b in zip([0] + ends[:-1], ends, strict=True)
            ]
            unit = self.rate or 1
        return [
            (end, (cost + unit - 1) // unit)
            for end, cost in zip(ends, costs, strict=True)
        ]

    def settings(self) -> _Row:
        if not self.streaming and self.decoders == 1 and self.profile is None:
            return {}
        return dict(
            decoder_count=self.decoders,
            streaming=self.streaming,
            decoder_profile=self.profile,
        )


class _Controller:
    """Pin incremental jobs to a decoder until their final frame decision."""

    def __init__(self, plan: _Row, timing: _Timing):
        self.timing = timing
        self.templates = plan["templates"]
        self.pending: list[tuple[int, int, int, _Row, _Row]] = []
        if timing.profile is not None and plan.get("cycle_ns") not in (
            None,
            timing.profile["cycle_ns"],
        ):
            raise ValueError("decoder_profile cycle_ns differs from the plan")
        self.segments = timing.segments(plan["distance"])
        self.free = [0] * timing.decoders
        self.busy = [0] * timing.decoders
        self.jobs: list[_Row] = []
        self.missed = False

    def submit(self, op: _Row, offset: int = 0, shift: int = 0) -> None:
        template = self.templates[op["template"]]
        for i in range(offset, len(template)):
            if template[i]["op"] == "feedback":
                at = op["start"] + template[i]["start"] + shift
                work = self.segments[-1][0]
                first = at - work + self.segments[0][0]
                job = dict(
                    gate=op["index"],
                    frame=template[i]["frame"],
                    readout=at,
                    rounds=work,
                    queue_cycles=0,
                    service_cycles=0,
                )
                heapq.heappush(self.pending, (first, op["index"], i, op, job))
                break

    def process(
        self, now: int, slots: list[int], wire: list[int], corridor: dict[int, int]
    ) -> None:
        while self.pending and self.pending[0][0] == now:
            _, index, i, op, job = heapq.heappop(self.pending)
            event = self.templates[op["template"]][i]
            if "decoder" not in job:
                job["decoder"] = min(range(len(self.free)), key=self.free.__getitem__)
                job["segments"] = []
            lane = job["decoder"]
            parts = job["segments"]
            end, service = self.segments[len(parts)]
            start = max(now, self.free[lane])
            self.free[lane] = start + service
            self.busy[lane] += service
            job["queue_cycles"] += start - now
            job["service_cycles"] += service
            parts.append(
                dict(round_end=end, arrival=now, start=start, end=self.free[lane])
            )
            if len(parts) < len(self.segments):
                release = now + self.segments[len(parts)][0] - end
                heapq.heappush(self.pending, (release, index, i, op, job))
                continue
            response = self.free[lane] + self.timing.latency - now
            extra = max(0, response - (event["end"] - event["start"]))
            limit = self.timing.deadline
            self.missed = limit is not None and response > limit
            if not self.timing.settings():
                del job["segments"], job["decoder"]
            job.update(response_cycles=response, extra_cycles=extra, missed=self.missed)
            self.jobs.append(job)
            if self.missed:
                return
            if extra:
                op.setdefault("feedback_extension", {})[event["frame"]] = extra
                op["end"] += extra
                slots[op["slot"]] = op["end"]
                for q in op["wires"]:
                    wire[q] = op["end"]
                for cell in op["corridor"]:
                    corridor[cell] = op["end"]
            self.submit(op, i + 1, now - op["start"] - event["start"] + extra)
