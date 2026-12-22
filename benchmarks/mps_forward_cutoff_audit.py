"""Audit complex64 NetworkState MPS cutoff sweeps from raw CPU site tensors.

Run with the qualification and timing directories. The sweep and the timings
can use distinct GPUs of the same model. Each timed case uses one GPU.
This comparison alone does not establish regression or scaling performance.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from pathlib import Path
from statistics import geometric_mean, median
from typing import Any

import torch

from benchmarks.mps_forward_driver_capture import FORWARD, methods
from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    Sites,
    cycle_stop,
    fidelity,
    gate_digest,
    inner,
)
from benchmarks.mps_forward_repeats import (
    CASES,
    _hash,
    _load,
    _read,
    _require,
    load_site_payload,
    reference_scores,
)
from benchmarks.mps_frozen_inputs import SHA256, frozen_gates

CUTOFFS = (None, 1e-8, 1e-7, 1e-6)
POLICY = dict(FORWARD, FQ_MPS_PAIR_GRAPH="1", FQ_MPS_LOCAL_PROJECTION_32="1")
Arm = tuple[str, float | None]
Row = dict[str, Any]


def schedule(index: int, count: int) -> list[list[int]]:
    """Warm all arms once and balance position using four reversed pairs."""
    _require(0 <= index < len(CASES) and count >= 2, "Invalid crossover size")
    keys = list(range(count))
    orders = [keys.copy()]
    rng = random.Random(20261222 + index)
    for _ in range(4):
        rng.shuffle(keys)
        orders.extend([keys.copy(), keys[::-1]])
    return orders


def _time(row: Row) -> float:
    value = row["ms"]
    _require(
        type(value) in (int, float) and 0 < value < math.inf, "Invalid elapsed time"
    )
    return float(value)


def _capture(root: Path, index: int, stop: int | None) -> Row:
    data = _read(root / f"case{index}.json")
    _require(
        data["case"] == CASES[index].name and data["sha"] == SHA256, "Input mismatch"
    )
    _require(
        type(data["stop"]) is type(stop) and data["stop"] == stop, "Cycle mismatch"
    )
    _require(_hash(data["token"]), "Invalid GPU token")
    for key in ("cu", "torch", "device"):
        _require(isinstance(data[key], str) and data[key].strip(), "Incomplete runtime")
    _require(data["device"].startswith("NVIDIA A800"), "Unexpected GPU model")
    return data


def _screen(root: Path, index: int, raw: Row) -> tuple[list[Row], dict[str, Sites]]:
    roster = [(k, e) for k in methods(raw["stop"])[1:] for e in CUTOFFS]
    rows = raw["rows"]
    _require([(r["k"], r["eps"]) for r in rows] == roster, "Incomplete driver sweep")
    states: dict[str, Sites] = {}
    results = []
    for row in rows:
        record = dict(k=row["k"], eps=row["eps"], passed=False)
        results.append(record)
        if "error" in row:
            _require(
                set(row) == {"k", "eps", "error"}
                and isinstance(row["error"], str)
                and row["error"].strip(),
                "Invalid failure record",
            )
            record["error"] = row["error"]
            continue
        _require(set(row) == {"k", "eps", "h", "ms"}, "Unexpected qualification fields")
        _time(row)
        h = row["h"]
        _require(_hash(h), "Invalid qualification digest")
        record["h"] = h
        if h in states:
            continue
        sites = load_site_payload(root / f"{index}-{h}.pt", h, CASES[index])
        if not all(torch.isfinite(x).all().item() for x in sites):
            record["error"] = "Nonfinite site tensor"
            continue
        if not 0 < inner(sites, sites).real < math.inf:
            record["error"] = "Invalid output norm"
            continue
        states[h] = sites
    return results, states


def _timing(index: int, rows: list[Row], eligible: list[Row]) -> list[Row]:
    arms: list[Arm] = [("fq", None), *((r["k"], r["eps"]) for r in eligible)]
    ordered = [
        (j, *arms[a])
        for j, order in enumerate(schedule(index, len(arms)))
        for a in order
    ]
    _require(
        all(type(r["j"]) is int for r in rows)
        and [(r["j"], r["k"], r["eps"]) for r in rows] == ordered,
        "Crossover order or eligible arms mismatch",
    )
    times = []
    for a, (key, eps) in enumerate(arms):
        group = [r for r in rows if (r["k"], r["eps"]) == (key, eps)]
        expected = eligible[a - 1]["h"] if a else group[0].get("h")
        _require(
            _hash(expected)
            and all(
                set(r) == {"k", "eps", "j", "h", "ms"} and r["h"] == expected
                for r in group
            ),
            f"Failed or changed replay for {key} at {eps}",
        )
        samples = [_time(r) for r in group]
        times.append(dict(k=key, eps=eps, h=expected, ms=median(samples[1:])))
    return times


def qualify(screen: Path, index: int) -> tuple[Row, list[Row], dict[str, Sites]]:
    """Score every observed configuration against the independent reference."""
    case = CASES[index]
    gates = frozen_gates(case)
    stop = cycle_stop(case, gates)
    raw = _capture(screen, index, stop)
    _require(raw["digest"] == gate_digest(gates), "Gate digest mismatch")
    rows, states = _screen(screen, index, raw)
    if states:
        target, goal, scores = reference_scores(case, states)
        raw.update(target=target, goal=goal)
        for r in rows:
            if "error" not in r:
                r.update(scores[r["h"]])
    return raw, rows, states


def audit_case(screen: Path, timing: Path, index: int) -> Row:
    """Rebuild eligibility before considering which methods were timed."""
    case = CASES[index]
    raw, rows, states = qualify(screen, index)
    result: Row = dict(case=case.name, screen=rows, paired=False, speedup=None)
    stop = raw["stop"]
    scores = {
        r["h"]: {key: r[key] for key in ("passed", "norm", "physical", "capped")}
        for r in rows
        if r["passed"]
    }
    eligible = [r for r in rows if r["passed"]]
    if not eligible:
        return dict(result, error="No eligible driver")
    if not (timing / f"case{index}.json").exists():
        return dict(result, error="Missing timing")
    capture = _capture(timing, index, stop)
    _require(
        all(capture[k] == raw[k] for k in ("cu", "torch", "device")), "Runtime mismatch"
    )
    _require(capture["flags"] == POLICY, "Unexpected candidate policy")
    times = _timing(index, capture["rows"], eligible)
    fq = times[0]["h"]
    candidate = _load(timing, index, fq, case)
    for h in {r["h"] for r in eligible}:
        _load(timing, index, h, case)
    _, _, measured = reference_scores(case, {fq: candidate})
    base = measured[fq]
    for item in times:
        h = item["h"]
        other = base if item["k"] == "fq" else scores[h]
        direct = fidelity(candidate if item["k"] == "fq" else states[h], candidate)
        paired = (
            base["passed"]
            and other["passed"]
            and abs(1 - direct) <= FIDELITY_TOL
            and abs(base["norm"] - other["norm"]) <= NORM_TOL
            and abs(base["physical"] - other["physical"]) <= FIDELITY_TOL
        )
        item.update(**other, direct=direct, paired=paired)
    best = min(times[1:], key=lambda item: item["ms"])
    paired = all(item["paired"] for item in times)
    result.update(
        target=raw["target"],
        goal=raw["goal"],
        times=times,
        best=best,
        paired=paired,
        speedup=best["ms"] / times[0]["ms"] if paired else None,
    )
    return result


def audit(screen: Path, timing: Path) -> Row:
    """Keep all failed cases and withhold the aggregate on incomplete input."""
    results = []
    for i, case in enumerate(CASES):
        try:
            results.append(audit_case(screen, timing, i))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            EOFError,
            OverflowError,
            pickle.UnpicklingError,
        ) as exc:
            results.append(
                dict(case=case.name, paired=False, speedup=None, error=str(exc))
            )
    complete = all(r["paired"] for r in results)
    speed = geometric_mean(r["speedup"] for r in results) if complete else None
    return dict(
        schema="mps-cutoff-comparison-v1",
        results=results,
        complete=complete,
        geomean_speedup=speed,
        comparison_passed=complete and speed >= 1.5,
        release_gate_allowed=False,
        scalability_claim_allowed=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("timing", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if any(
        args.output.resolve().is_relative_to(d.resolve())
        for d in (args.screen, args.timing)
    ):
        parser.error("Keep the report outside both input directories")
    result = audit(args.screen, args.timing)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not result["comparison_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
