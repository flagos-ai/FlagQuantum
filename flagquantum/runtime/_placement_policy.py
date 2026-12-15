"""Choose a local launch width using comparable complete process timings."""

from __future__ import annotations

import math
from collections.abc import Sequence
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


@dataclass(frozen=True)
class Placement:
    devices: tuple[str, ...]
    reason: str
    single_seconds: float | None
    dual_seconds: float | None


def _estimate(samples: Sequence[float]) -> float | None:
    recent = samples[-5:]
    if len(recent) < 2 or any(
        type(t) not in (int, float) or not 0 < t <= 86400 or not math.isfinite(t)
        for t in recent
    ):
        return None
    return float(median(recent))


def choose_placement(
    devices: Sequence[DeviceLoad],
    *,
    workspace_mib: int,
    shots: int,
    single: Sequence[float] = (),
    dual: Sequence[float] = (),
    cards: str = "auto",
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
        reason = "measured_dual_advantage"
    else:
        reason = "insufficient_dual_advantage"
    return Placement(tuple(d.uuid for d in ready[:width]), reason, a, b)
