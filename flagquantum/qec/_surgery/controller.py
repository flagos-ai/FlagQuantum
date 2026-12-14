"""Classical reservations for feedback on injected resources."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

_Row = dict[str, Any]


@dataclass(frozen=True)
class _Timing:
    latency: int
    rate: int | None
    deadline: int | None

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
        if self.enabled and not elastic:
            raise ValueError("controller timing requires elastic execution")

    @property
    def enabled(self) -> bool:
        return bool(self.latency or self.rate or self.deadline is not None)


class _Controller:
    """One FIFO decoder. Post-decode communication can overlap the next job."""

    def __init__(self, plan: _Row, timing: _Timing):
        self.timing = timing
        self.templates = plan["templates"]
        self.pending: list[tuple[int, int, int, _Row]] = []
        self.free = 0
        self.jobs: list[_Row] = []
        self.missed = False

    def submit(self, op: _Row, offset: int = 0, shift: int = 0) -> None:
        template = self.templates[op["template"]]
        for i in range(offset, len(template)):
            if template[i]["op"] == "feedback":
                at = op["start"] + template[i]["start"] + shift
                heapq.heappush(self.pending, (at, op["index"], i, op))
                break

    def process(
        self, now: int, slots: list[int], wire: list[int], corridor: dict[int, int]
    ) -> None:
        while self.pending and self.pending[0][0] == now:
            _, index, i, op = heapq.heappop(self.pending)
            template = self.templates[op["template"]]
            event = template[i]
            # Reserve a complete five-block injection, including guarded Y.
            work = sum(
                e["rounds"]
                for e in template
                if e["op"] == "syndrome"
                and e["register"].startswith(event["frame"] + ".")
            )
            rate = self.timing.rate
            service = (work + rate - 1) // rate if rate else 0
            start = max(now, self.free)
            self.free = start + service
            response = self.free + self.timing.latency - now
            extra = max(0, response - (event["end"] - event["start"]))
            limit = self.timing.deadline
            self.missed = limit is not None and response > limit
            self.jobs.append(
                dict(
                    gate=index,
                    frame=event["frame"],
                    readout=now,
                    rounds=work,
                    queue_cycles=start - now,
                    service_cycles=service,
                    response_cycles=response,
                    extra_cycles=extra,
                    missed=self.missed,
                )
            )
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
