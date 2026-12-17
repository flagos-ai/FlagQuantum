"""Choose a measured decoder configuration for a specific FIFO workload."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from flagquantum.errors import CapabilityError


@dataclass(frozen=True)
class Workload:
    """Use a unique identity for the graph, decoder settings and arrival pattern."""

    identity: str
    shots_per_second: int
    deadline_ns: int

    def __post_init__(self) -> None:
        if not self.identity or any(
            type(v) is not int or v < 1
            for v in (self.shots_per_second, self.deadline_ns)
        ):
            raise ValueError("expected a workload identity, positive rate and deadline")


@dataclass(frozen=True)
class RouteSample:
    """End-to-end timings including queueing, delivery and any host fallback."""

    workload: Workload
    route: str
    shots: int
    misses: int
    p999_ns: int
    mismatches: int

    def __post_init__(self) -> None:
        if (
            not self.route
            or any(
                type(v) is not int or v < 0
                for v in (self.shots, self.misses, self.p999_ns, self.mismatches)
            )
            or not self.shots
            or not self.p999_ns
            or self.misses > self.shots
        ):
            raise ValueError("invalid route measurement")

    @property
    def meets_target(self) -> bool:
        return (
            self.mismatches == 0
            and self.misses * 1000 <= self.shots
            and self.p999_ns <= self.workload.deadline_ns
        )


def choose_route(
    workload: Workload, samples: Iterable[RouteSample], *, allow_overload: bool = False
) -> RouteSample:
    """Choose among available routes, without extrapolating to unmeasured loads.

    Pass one aggregate per deployment configuration. Prefer the shortest
    measured tail among compliant routes. If explicitly requested, choose the
    lowest miss fraction when no correct route meets the latency target.
    """
    if type(allow_overload) is not bool:
        raise ValueError("expected boolean allow_overload")
    eligible = {}
    for sample in samples:
        if sample.workload != workload:
            continue
        if sample.route in eligible:
            raise ValueError("aggregate repeated measurements per route first")
        eligible[sample.route] = sample
    correct = [s for s in eligible.values() if not s.mismatches]
    qualified = [s for s in correct if s.meets_target]
    if qualified:
        return min(
            qualified, key=lambda s: (s.p999_ns, Fraction(s.misses, s.shots), s.route)
        )
    if allow_overload and correct:
        return min(
            correct, key=lambda s: (Fraction(s.misses, s.shots), s.p999_ns, s.route)
        )
    raise CapabilityError(
        "no matching verified route meets the requested service level"
    )
