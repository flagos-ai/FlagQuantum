"""Audit paired placement traces without starting workers or requiring CUDA."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

from examples.training.scheduled_runtime import (
    OBJECTIVES,
    objective_score,
    prefer_dual,
    verify,
)


@dataclass(frozen=True)
class Launch:
    cards: int
    wall: float
    worker: float
    probe: float
    transferred: bool
    objective: str = "latency"


def seconds(value: Any, *, zero: bool = False) -> float:
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (not zero and value == 0)
    ):
        raise ValueError("invalid duration")
    return float(value)


@dataclass(frozen=True)
class Limits:
    min_saved_percent: float = 0.0
    min_accuracy: float = 0.9
    max_probe_fraction: float = 0.1

    def __post_init__(self) -> None:
        if not (
            0 <= self.min_saved_percent <= 100
            and 0 <= self.min_accuracy <= 1
            and 0 <= self.max_probe_fraction <= 1
        ):
            raise ValueError("invalid placement limits")


def score(
    candidate: list[Launch], baseline: list[Launch], limits: Limits
) -> dict[str, Any]:
    """Use full wall time for cost, worker medians for the placement oracle."""
    if len(candidate) != len(baseline) or len(candidate) < 2:
        raise ValueError("need at least two complete pairs")
    objective = candidate[0].objective
    if (
        objective not in OBJECTIVES
        or any(r.objective != objective for r in candidate)
        or any(r.objective != "latency" for r in baseline)
    ):
        raise ValueError("use one candidate objective and a latency baseline")
    workers: dict[int, list[float]] = {1: [], 2: []}
    for run in candidate + baseline:
        if type(run.cards) is not int or run.cards not in workers:
            raise ValueError("invalid worker count")
        if (
            seconds(run.worker) + seconds(run.probe, zero=True)
            > seconds(run.wall) + 1e-8
        ):
            raise ValueError("wall time omits worker or probe time")
        workers[run.cards].append(run.worker)
    if min(map(len, workers.values())) < 2:
        raise ValueError("need at least two observations at each width")
    one, two = median(workers[1]), median(workers[2])
    preferred = 2 if prefer_dual(objective, one, two) else 1
    new = sum(r.wall for r in candidate)
    old = sum(r.wall for r in baseline)
    probes = sum(r.probe for r in candidate)
    accuracy = sum(r.cards == preferred for r in candidate) / len(candidate)
    saved = 100 * (old - new) / old
    transferred = any(r.transferred for r in candidate)
    metrics = {}
    gain = saved
    if objective != "latency":
        candidate_cost = sum(r.cards * r.worker + r.probe for r in candidate)
        baseline_cost = sum(r.cards * r.worker + r.probe for r in baseline)
        gain = 100 * (
            1
            - objective_score(objective, new, candidate_cost)
            / objective_score(objective, old, baseline_cost)
        )
        metrics = dict(
            objective=objective,
            objective_saved_percent=gain,
            candidate_card_seconds=candidate_cost,
            baseline_card_seconds=baseline_cost,
        )
    failures = []
    if gain < limits.min_saved_percent:
        failures.append("net_time" if objective == "latency" else "objective")
    if accuracy < limits.min_accuracy:
        failures.append("placement_accuracy")
    if probes / new > limits.max_probe_fraction:
        failures.append("probe_cost")
    if transferred and new > old:
        failures.append("negative_transfer")
    return dict(
        **metrics,
        pairs=len(candidate),
        candidate_seconds=new,
        baseline_seconds=old,
        saved_percent=saved,
        preferred_cards=preferred,
        accuracy=accuracy,
        probe_seconds=probes,
        probe_fraction=probes / new,
        transferred=transferred,
        failures=failures,
    )


def audit(root: Path, candidate: str, baseline: str, limits: Limits) -> dict[str, Any]:
    """Read one paired experiment with an independent directory for each arm."""
    arms = (candidate, baseline)
    if candidate == baseline or any(not name.isidentifier() for name in arms):
        raise ValueError("use distinct arm names")
    times = json.loads((root / "times.json").read_text())
    if not isinstance(times, list) or len(times) % 2:
        raise ValueError("incomplete pairs")
    count = len(times) // 2
    for i in range(count):
        pair = times[2 * i : 2 * i + 2]
        if [row[0] for row in pair] != list(arms if i % 2 == 0 else arms[::-1]) or any(
            type(row[1]) is not int or row[1] != count - i for row in pair
        ):
            raise ValueError("expected alternating pairs with decreasing horizons")
    launches: dict[str, list[Launch]] = {arm: [] for arm in arms}
    signatures = set()
    profiles = set()
    ids = set()
    energies = []
    sequence = []
    histories = []

    for arm in arms:
        histories.append(
            {
                hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (root / arm).glob("*/receipt.json")
                if not (path.parent / "report.json").exists()
            }
        )
        records = sorted(
            (
                (json.loads((f.parent / "receipt.json").read_text()), f.parent)
                for f in (root / arm).glob("*/report.json")
            ),
            key=lambda item: item[0]["finished"],
        )
        arm_times = [row for row in times if row[0] == arm]
        for (rec, folder), (_, _, cards, wall) in zip(records, arm_times, strict=True):
            if (
                folder.name in ids
                or rec["status"] != "verified"
                or rec["width"] != cards
            ):
                raise ValueError("duplicate or unverified launch or width mismatch")
            ids.add(folder.name)
            sequence.append((seconds(rec["finished"]), arm))
            profiles.add(json.dumps(rec["profile"], sort_keys=True, allow_nan=False))
            shots = rec["profile"]["workflow"]["sparse_shots"]
            if type(shots) is not int or shots < 1:
                raise ValueError("invalid shot count")
            verify(folder, 1, cards, shots)
            report = json.loads((folder / "report.json").read_text())
            energies.append(float(report["verification"]["energy"]))
            for basis, entry in report["sparse_memory"]["bases"].items():
                if (
                    basis not in ("x", "z")
                    or hashlib.sha256(
                        (folder / f"sparse_{basis}.stim").read_bytes()
                    ).hexdigest()
                    != entry["sha256"]
                    or sum(p["shots"] for p in entry["placements"]) != shots
                ):
                    raise ValueError("invalid shot accounting")
                signatures.add(
                    (
                        basis,
                        entry["sha256"],
                        entry["input_sha256"],
                        entry["prediction_sha256"],
                        entry["errors"],
                        entry["raw_flips"],
                    )
                )
            probe = rec["probe"]
            cost = seconds(probe["seconds"], zero=True)
            if probe["status"] not in ("measured", "cached", "skipped", "rejected") or (
                probe["status"] in ("skipped", "cached")
            ) != (cost == 0):
                raise ValueError("probe status and cost disagree")
            transfer = (rec.get("economics") or {}).get("transfer", {})
            launches[arm].append(
                Launch(
                    cards,
                    wall,
                    rec["seconds"],
                    cost,
                    transfer.get("reason") == "applied",
                    rec.get("objective", "latency"),
                )
            )
    if (
        len(profiles) != 1
        or len(signatures) != 2
        or not all(map(math.isfinite, energies))
        or max(energies) - min(energies) > 1e-6
    ):
        raise ValueError("workloads or verified outputs disagree")
    if histories[0] != histories[1]:
        raise ValueError("initial histories differ")
    if [arm for _, arm in sorted(sequence)] != [row[0] for row in times]:
        raise ValueError("receipt order disagrees with timings")
    return score(launches[candidate], launches[baseline], limits)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        nargs=3,
        action="append",
        required=True,
        metavar=("DIRECTORY", "CANDIDATE", "BASELINE"),
    )
    parser.add_argument("--min-saved-percent", type=float, default=0.0)
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    parser.add_argument("--max-probe-fraction", type=float, default=0.1)
    args = parser.parse_args()
    try:
        limits = Limits(
            args.min_saved_percent, args.min_accuracy, args.max_probe_fraction
        )
        results = []
        seen = set()
        for folder, new, old in args.case:
            path = Path(folder).resolve()
            if path in seen:
                raise ValueError("duplicate comparison directory")
            seen.add(path)
            results.append(
                dict(candidate=new, baseline=old, **audit(path, new, old, limits))
            )
        transferred = sum(r["transferred"] for r in results)
        negative = sum("negative_transfer" in r["failures"] for r in results)
        print(
            json.dumps(
                dict(
                    limits=asdict(limits),
                    cases=results,
                    transfer_cases=transferred,
                    negative_transfer_rate=(
                        negative / transferred if transferred else None
                    ),
                ),
                indent=2,
                allow_nan=False,
            )
        )
    except (
        OSError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        OverflowError,
        AttributeError,
    ) as exc:
        parser.error(str(exc))
    return int(any(r["failures"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
