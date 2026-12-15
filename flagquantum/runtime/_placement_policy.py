"""Choose a local launch width using comparable complete process timings."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median

from flagquantum.errors import ValidationError


@dataclass(frozen=True)
class DeviceLoad:
    uuid: str
    model: str
    driver: str
    free_mib: int
    utilization: int


Samples = tuple[Sequence[float], Sequence[float]]


@dataclass(frozen=True)
class Anchor:
    shots: int
    single_seconds: float
    dual_seconds: float


@dataclass(frozen=True)
class Placement:
    devices: tuple[str, ...]
    reason: str
    single_seconds: float | None
    dual_seconds: float | None
    anchors: tuple[Anchor, ...] = ()


def _valid(t: float) -> bool:
    return type(t) in (int, float) and 0 < t <= 86400 and math.isfinite(t)


def _estimate(samples: Sequence[float]) -> float | None:
    recent = samples[-5:]
    if len(recent) < 2 or any(not _valid(t) for t in recent):
        return None
    return float(median(recent))


def _bracket(shots: int, history: Mapping[int, Samples]) -> tuple[Anchor, ...]:
    """Use the nearest two jointly measured sizes. Do not extrapolate."""
    lower = upper = None
    for size, (singles, duals) in history.items():
        if type(size) is not int or not 64 < size <= 65536 or size == shots:
            continue
        a, b = _estimate(singles), _estimate(duals)
        if a is None or b is None:
            continue
        if size < shots and (lower is None or size > lower.shots):
            lower = Anchor(size, a, b)
        if size > shots and (upper is None or size < upper.shots):
            upper = Anchor(size, a, b)
    if lower is None or upper is None:
        return ()
    if (
        lower.single_seconds > upper.single_seconds
        or lower.dual_seconds > upper.dual_seconds
    ):
        return ()
    return lower, upper


def _predict(
    samples: Sequence[float], low: float, high: float, fraction: float
) -> float | None:
    if len(samples) >= 2:
        return _estimate(samples)
    estimate = low + fraction * (high - low)
    # Treat the two endpoints as two observations until a local median exists.
    if samples:
        observation = samples[0]
        if not _valid(observation):
            return None
        return (2 * estimate + observation) / 3
    return estimate


def choose_placement(
    devices: Sequence[DeviceLoad],
    *,
    workspace_mib: int,
    shots: int,
    single: Sequence[float] = (),
    dual: Sequence[float] = (),
    cards: str = "auto",
    history: Mapping[int, Samples] | None = None,
) -> Placement:
    """Use timings for this exact workload in chronological order.

    Require headroom for framework allocations and a material latency benefit
    before starting a second worker. Never override live pressure for a trial.
    """
    if (
        cards not in ("auto", "1", "2")
        or type(shots) is not int
        or shots < 1
        or type(workspace_mib) is not int
        or workspace_mib < 1
        or not 1 <= len(devices) <= 2
        or len({d.uuid for d in devices}) != len(devices)
    ):
        raise ValidationError("invalid launch request or duplicated device")
    ready = sorted(
        (
            d
            for d in devices
            if d.free_mib >= workspace_mib + 2048 and 0 <= d.utilization <= 20
        ),
        key=lambda d: (d.utilization, -d.free_mib, d.uuid),
    )
    if not ready:
        raise ValidationError("no eligible device within utilization and memory limits")
    a, b = _estimate(single), _estimate(dual)
    anchors: tuple[Anchor, ...] = ()
    if (a is None or b is None) and history and shots > 64:
        anchors = _bracket(shots, history)
        if anchors:
            lo, hi = anchors
            fraction = (shots - lo.shots) / (hi.shots - lo.shots)
            a = _predict(single, lo.single_seconds, hi.single_seconds, fraction)
            b = _predict(dual, lo.dual_seconds, hi.dual_seconds, fraction)
    pair = len(ready) == 2 and ready[0].model == ready[1].model
    width = 1
    if cards != "auto":
        if cards == "2" and not pair:
            raise ValidationError("dual trial requires two eligible matching devices")
        width = int(cards)
        reason = "explicit_trial"
    elif not pair:
        reason = "no_eligible_pair"
    elif shots <= 64:
        reason = "one_sparse_block"
    elif a is None or b is None:
        reason = "insufficient_history"
    elif b <= 0.92 * a:
        width = 2
        reason = "predicted_dual_advantage" if anchors else "measured_dual_advantage"
    else:
        reason = (
            "predicted_single_preferred" if anchors else "insufficient_dual_advantage"
        )
    return Placement(tuple(d.uuid for d in ready[:width]), reason, a, b, anchors)
