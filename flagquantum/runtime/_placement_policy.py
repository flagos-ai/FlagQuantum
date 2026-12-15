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


@dataclass(frozen=True, order=True)
class Workload:
    distance: int
    rounds: int
    batch_size: int
    workspace_mib: int

    def __post_init__(self) -> None:
        if (
            any(type(v) is not int for v in self.coordinates())
            or self.distance not in (3, 5, 7, 9, 11)
            or not 2 <= self.rounds <= 7
            or not 1 <= self.batch_size <= 256
            or not 1 <= self.workspace_mib <= 2**20
        ):
            raise ValidationError("invalid fixed-batch sparse workload")

    def coordinates(self) -> tuple[int, ...]:
        return self.distance, self.rounds, self.batch_size, self.workspace_mib

    @property
    def volume(self) -> int:
        return (self.distance**2 - 1) * self.rounds


@dataclass(frozen=True)
class Neighbor:
    workload: Workload
    weight: float
    sources: tuple[Anchor, ...]


@dataclass(frozen=True)
class Placement:
    devices: tuple[str, ...]
    reason: str
    single_seconds: float | None
    dual_seconds: float | None
    anchors: tuple[Anchor, ...] = ()
    neighbors: tuple[Neighbor, ...] = ()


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


def _update(samples: Sequence[float], estimate: float) -> float | None:
    if len(samples) >= 2:
        return _estimate(samples)
    # Treat the prediction as two observations until a local median exists.
    if samples:
        observation = samples[0]
        if not _valid(observation):
            return None
        return (2 * estimate + observation) / 3
    return estimate


def _neighbors(
    target: Workload, shots: int, profiles: Mapping[Workload, Mapping[int, Samples]]
) -> tuple[Neighbor, ...]:
    """Find nearby measured workloads without chaining inferred timings."""
    candidates = []
    for shape, samples in profiles.items():
        if shape == target:
            continue
        singles, duals = samples.get(shots, ((), ()))
        a, b = _estimate(singles), _estimate(duals)
        sources = (
            (Anchor(shots, a, b),)
            if a is not None and b is not None
            else _bracket(shots, samples)
        )
        if not sources:
            continue
        # Log ratios put MiB, rounds and batch size on comparable scales.
        offsets = [
            math.log2(x / y)
            for x, y in zip(shape.coordinates(), target.coordinates(), strict=True)
        ]
        if max(map(abs, offsets)) > 1:
            continue
        candidates.append((sum(d * d for d in offsets), shape, sources))
    closest = sorted(candidates, key=lambda row: (row[0], row[1]))[:4]
    if len(closest) < 2:
        return ()
    # Bound each input and the joint spacetime check count.
    points = [(*shape.coordinates(), shape.volume) for _, shape, _ in closest]
    for j, x in enumerate((*target.coordinates(), target.volume)):
        values = [point[j] for point in points]
        if not min(values) <= x <= max(values):
            return ()
    total = sum(1 / d for d, _, _ in closest)
    return tuple(
        Neighbor(shape, 1 / d / total, sources) for d, shape, sources in closest
    )


def _transfer(shots: int, neighbors: tuple[Neighbor, ...]) -> tuple[float, float]:
    single = dual = 0.0
    for neighbor in neighbors:
        low, high = neighbor.sources[0], neighbor.sources[-1]
        t = (
            0.0
            if low.shots == high.shots
            else (shots - low.shots) / (high.shots - low.shots)
        )
        single += neighbor.weight * (
            (1 - t) * low.single_seconds + t * high.single_seconds
        )
        dual += neighbor.weight * ((1 - t) * low.dual_seconds + t * high.dual_seconds)
    return single, dual


def choose_placement(
    devices: Sequence[DeviceLoad],
    *,
    workspace_mib: int,
    shots: int,
    single: Sequence[float] = (),
    dual: Sequence[float] = (),
    cards: str = "auto",
    history: Mapping[int, Samples] | None = None,
    workload: Workload | None = None,
    profiles: Mapping[Workload, Mapping[int, Samples]] | None = None,
    calibration: tuple[float, float] | None = None,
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
            a = _update(
                single,
                lo.single_seconds + fraction * (hi.single_seconds - lo.single_seconds),
            )
            b = _update(
                dual, lo.dual_seconds + fraction * (hi.dual_seconds - lo.dual_seconds)
            )
    neighbors: tuple[Neighbor, ...] = ()
    if (
        (a is None or b is None)
        and not anchors
        and workload
        and profiles
        and shots > 64
    ):
        if workspace_mib != workload.workspace_mib:
            raise ValidationError("workspace differs from requested workload")
        neighbors = _neighbors(workload, shots, profiles)
        if neighbors:
            x, y = (
                calibration if calibration is not None else _transfer(shots, neighbors)
            )
            a = _update(single, x)
            b = _update(dual, y)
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
        reason = (
            "predicted_dual_advantage"
            if anchors or neighbors
            else "measured_dual_advantage"
        )
    else:
        reason = (
            "predicted_single_preferred"
            if anchors or neighbors
            else "insufficient_dual_advantage"
        )
    return Placement(
        tuple(d.uuid for d in ready[:width]), reason, a, b, anchors, neighbors
    )


PROBE_SHOTS = 1024


def probe_reason(plan: Placement, target: Workload | None, shots: int) -> str:
    """Classify decision risk without assigning a statistical probability."""
    if plan.reason in (
        "explicit_trial",
        "no_eligible_pair",
        "one_sparse_block",
        "insufficient_history",
    ):
        return plan.reason
    if not plan.neighbors or target is None:
        return "local_evidence"
    if shots < 32 * PROBE_SHOTS:
        return "small_request"
    a, b = plan.single_seconds, plan.dual_seconds
    if not a or not b or abs(b / a - 0.92) > 0.08:
        return "clear_margin"
    votes = set()
    for neighbor in plan.neighbors:
        one, two = _transfer(
            shots, (Neighbor(neighbor.workload, 1.0, neighbor.sources),)
        )
        votes.add(two <= 0.92 * one)
    if len(votes) < 2:
        return "consistent_neighbors"
    ref = plan.neighbors[0].workload
    if ref.workspace_mib > target.workspace_mib:
        return "reference_over_budget"
    if (
        max(
            target.volume / ref.volume,
            ref.volume / target.volume,
            target.batch_size / ref.batch_size,
            ref.batch_size / target.batch_size,
        )
        < 1.2
    ):
        return "close_reference"
    return "uncertain_transfer"


def calibrated_times(
    plan: Placement, shots: int, pairs: Sequence[Sequence[float]]
) -> tuple[float, float]:
    """Adjust measured reference times by the per-shot sampling and decode gap."""
    if (
        not plan.neighbors
        or len(pairs) != 4
        or any(len(row) != 2 or not all(_valid(t) for t in row) for row in pairs)
    ):
        raise ValidationError("invalid paired probe")
    ref = plan.neighbors[0]
    a, b = _transfer(shots, (Neighbor(ref.workload, 1.0, ref.sources),))
    differences = [(target - source) * shots / PROBE_SHOTS for target, source in pairs]
    delta = median(differences)
    mad = median(abs(x - delta) for x in differences)
    if mad > 0.05 * a or abs(delta) > 0.5 * a:
        raise ValidationError("unstable sparse probe")
    # Only the data-parallel part scales with the number of workers.
    return a + delta, b + delta / 2


@dataclass(frozen=True)
class ProbeBudget:
    """Wall-time estimate for buying new evidence, excluding free cache hits."""

    expected_runs: int
    cost_seconds: float
    cost_source: str
    opportunity_per_run: float
    projected_savings_seconds: float
    projected_net_seconds: float
    minimum_runs: int | None
    allow_new: bool
    feedback_limits: tuple[int | None, ...]
    raw_opportunity_per_run: float
    gain_multiplier: float
    paired_shot_counts: int
    cost_samples: int


def _feedback_limit(
    width: int,
    prior: tuple[float, float],
    scenario: tuple[float, float],
    single: Sequence[float],
    dual: Sequence[float],
) -> int | None:
    """Count launches before ordinary feedback removes a probe's initial edge.

    Only the chosen width gets observations. Five repetitions replace the
    entire local median window, after which the decision is stationary.
    """
    index = width - 1
    samples = [list(single[-5:]), list(dual[-5:])]
    for count in range(1, 6):
        samples[index].append(scenario[index])
        if min(map(len, samples)) >= 2:
            return count  # Neither width uses a transferable estimate anymore.
        a = _update(samples[0], prior[0])
        b = _update(samples[1], prior[1])
        if a is None or b is None or (b <= 0.92 * a) != (width == 2):
            return count
    return None


def probe_budget(
    plan: Placement,
    shots: int,
    *,
    expected_runs: int,
    single: Sequence[float] = (),
    dual: Sequence[float] = (),
    costs: Sequence[float] = (),
    cost_hint: float | None = None,
    matched_costs: Sequence[float] = (),
    ratios: Sequence[float] = (),
    transfer_factor: float = 1.0,
) -> ProbeBudget:
    """Estimate the benefit of correcting the current choice across nearby workloads.

    For each reference, count only the time recoverable by moving to
    the other eligible width under the existing 8% rule. Similarity weights
    are a planning heuristic. They are not calibrated probabilities.
    """
    if type(expected_runs) is not int or not 1 <= expected_runs <= 1_000_000:
        raise ValidationError("expected runs must be an integer in 1..1000000")
    if cost_hint is not None and not _valid(cost_hint):
        raise ValidationError("probe cost must be finite and in (0, 86400]")
    recent = [t for t in costs if _valid(t)][-5:]
    paired = [t for t in matched_costs if _valid(t)][-5:]
    if cost_hint is not None:
        cost, source = float(cost_hint), "explicit"
    elif paired:
        cost, source = float(median(paired)), "reference_median"
    elif recent:
        cost, source = float(median(recent)), "recent_median"
    else:
        cost, source = 60.0, "timeout_fallback"

    prior = _transfer(shots, plan.neighbors)
    width = len(plan.devices)
    gains: list[float] = []
    limits: list[int | None] = []
    for neighbor in plan.neighbors:
        a, b = _transfer(shots, (Neighbor(neighbor.workload, 1.0, neighbor.sources),))
        # Even an ideal reference cannot override two local observations.
        x, y = _update(single, a), _update(dual, b)
        if (
            x is None
            or y is None
            or (y <= 0.92 * x) == (width == 2)
            or not (b <= 0.92 * a if width == 1 else a < b)
        ):
            gains.append(0.0)
            limits.append(0)
            continue
        gains.append(neighbor.weight * abs(a - b))
        limits.append(_feedback_limit(width, prior, (a, b), single, dual))

    # Two neutral observations damp the influence of sparse validation data.
    valid = [r for r in ratios if type(r) in (int, float) and 0 <= r <= 2][-5:]
    count = len(valid)
    if type(transfer_factor) not in (float, int) or not 0.75 <= transfer_factor <= 1.25:
        raise ValidationError("transfer factor must be in [0.75, 1.25]")
    factor = (
        (2 + count * median(valid)) / (2 + count)
        if valid
        else (1.0 if single or dual else transfer_factor)
    )

    def savings(runs: int) -> float:
        return factor * sum(
            gain * (runs if limit is None else min(limit, runs))
            for gain, limit in zip(gains, limits, strict=True)
        )

    projected = savings(expected_runs)
    # Monotone, piecewise linear savings. Search only supported horizons.
    minimum = None
    low, high = 1, 1_000_000
    if savings(high) > cost:
        while low < high:
            mid = (low + high) // 2
            if savings(mid) > cost:
                high = mid
            else:
                low = mid + 1
        minimum = low
    return ProbeBudget(
        expected_runs,
        cost,
        source,
        savings(1),
        projected,
        projected - cost,
        minimum,
        projected > cost,
        tuple(limits),
        sum(gains),
        factor,
        count,
        0 if cost_hint is not None else len(paired or recent),
    )
