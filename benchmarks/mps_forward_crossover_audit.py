"""Recompute an equal-count MPS crossover block from both sets of raw tensors.

One block alone cannot certify a release. Never drop an eligible driver or a
case to obtain an aggregate. Keep counters for incomplete and failed cases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from statistics import geometric_mean
from typing import Any

from benchmarks.mps_forward_crossover import BURSTS, timing
from benchmarks.mps_forward_driver_audit import audit as screen
from benchmarks.mps_forward_parity import gate_digest
from benchmarks.mps_forward_repeats import (
    CASES,
    FLAGS,
    KEYS,
    _load,
    _read,
    _require,
    accuracy,
)
from benchmarks.mps_frozen_inputs import frozen_gates

_Checks = dict[tuple[int, tuple[str, ...], tuple[str, ...]], dict[str, Any]]


def _workers(session: dict[str, Any], identity: dict[str, Any]) -> None:
    _require(set(session) == {*KEYS, "cu"}, "Worker roster mismatch")
    pids = set()
    for k, worker in session.items():
        _require(
            worker["key"] == k and type(worker["pid"]) is int and worker["pid"] > 0,
            "Invalid worker",
        )
        pids.add(worker["pid"])
        _require(
            all(worker[f] == identity[f] for f in ("device", "token", "torch")),
            "Device or runtime mismatch",
        )
        if k == "cu":
            _require(worker["cu"] == identity["cu"], "cuQuantum version mismatch")
        else:
            _require(
                worker["flags"] == (FLAGS if k == "old" else identity["flags"]),
                "Forward flags mismatch",
            )
    _require(len(pids) == 3, "Expected three isolated processes")


def audit_case(
    folder: Path,
    block: int,
    i: int,
    qualification: dict[str, Any],
    *,
    cache: _Checks | None = None,
) -> dict[str, Any]:
    case = CASES[i]
    selected = qualification["results"][i]
    digest = gate_digest(frozen_gates(case))
    _require(
        selected["passed"]
        and selected["case"] == case.name
        and selected["digest"] == digest,
        "Screen mismatch",
    )
    drivers = tuple(selected["eligible"])
    _require(
        list(drivers) == selected["paired"] and drivers, "Unpaired qualified driver"
    )
    capture = _read(folder / f"b{block}-{i}.json")
    number = capture["session"]
    _require(type(number) is int and number >= 0, "Invalid session")
    _workers(_read(folder / f"session{number}.json"), qualification["metadata"])
    groups: dict[str, set[str]] = {k: set() for k in (*KEYS, *drivers)}
    peaks: dict[str, list[int]] = {k: [] for k in KEYS}
    rows = []
    for r in capture["rows"]:
        arm = r["arm"]
        _require(
            type(r["j"]) is int
            and type(r["i"]) is int
            and r["i"] == i
            and r["digest"] == digest,
            "Gate mismatch",
        )
        _require(
            arm in groups and r["key"] == (arm if arm in KEYS else "cu"),
            "Unknown arm or worker",
        )
        if arm in KEYS:
            samples, hashes = r["ms"], r["hashes"]
            _require(
                len(samples) == len(hashes) == len(r["peaks"]) == len(r["samples"]),
                "Incomplete worker record",
            )
            _require(
                all(type(p) is int and p >= 0 for p in r["peaks"]),
                "Invalid memory record",
            )
            if r["j"]:
                peaks[arm].extend(r["peaks"])
        else:
            samples, hashes = [], []
            for m in r["rows"]:
                _require(m["k"] == arm, "Unexpected driver")
                if "error" in m:
                    raise ValueError(f"{arm} failed: {m['error']}")
                samples.append(m["ms"])
                hashes.append(m["h"])
        groups[arm].update(hashes)
        rows.append((r["j"], arm, samples))
    result = timing(block, drivers, rows)
    others = set.union(*(v for k, v in groups.items() if k != "auto"))
    states = {h: _load(folder, i, h, case) for h in sorted(others | groups["auto"])}
    # Revalidate every file even on cache hits. Only the expensive independent
    # reference and pair comparisons depend solely on the verified site bytes.
    key = (i, tuple(sorted(others)), tuple(sorted(groups["auto"])))
    if cache is None or key not in cache:
        checks = accuracy(case, states, {"old": others, "auto": groups["auto"]})
        if cache is not None:
            cache[key] = checks
    else:
        checks = cache[key]
    traces = {
        arm: hashlib.sha256(
            json.dumps(
                [float(t) for j, k, values in rows if j and k == arm for t in values],
                allow_nan=False,
            ).encode()
        ).hexdigest()
        for arm in groups
    }
    return dict(
        case=case.name,
        session=number,
        measured_sha256=traces,
        gate_sha256=digest,
        hashes={k: sorted(v) for k, v in groups.items()},
        accuracy=checks,
        peaks={k: max(v) for k, v in peaks.items()},
        timing=result,
        paired=checks["passed"],
    )


def audit(
    folder: Path,
    block: int,
    qualification: dict[str, Any],
    *,
    cache: _Checks | None = None,
) -> dict[str, Any]:
    _require(type(block) is int and 0 <= block < len(BURSTS), "Unknown block")
    _require(
        not qualification["historical"] and len(qualification["results"]) == len(CASES),
        "Incomplete or historical screen",
    )
    results = []
    for i, case in enumerate(CASES):
        try:
            results.append(audit_case(folder, block, i, qualification, cache=cache))
        except (
            OSError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            RuntimeError,
            ArithmeticError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            results.append(dict(case=case.name, paired=False, error=str(exc)))
    complete = all(r["paired"] for r in results)
    ratios = [r["timing"]["all_samples"]["speedup"] for r in results if r["paired"]]
    regressions = [
        r["case"] for r in results if r["paired"] and not r["timing"]["within_limit"]
    ]
    speed = geometric_mean(ratios) if complete else None
    return dict(
        block=block,
        burst=BURSTS[block],
        results=results,
        paired=len(ratios),
        regressions=regressions,
        geomean_speedup=speed,
        minimum_speedup=min(ratios) if complete else None,
        block_passed=speed is not None and speed >= 1.5 and not regressions,
        release_gate_allowed=False,
        scalability_claim_allowed=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("screen", type=Path)
    parser.add_argument("--block", type=int, required=True, choices=range(len(BURSTS)))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        args.output.resolve().is_relative_to(root.resolve())
        for root in (args.folder, args.screen)
    ):
        parser.error("Keep reports outside raw capture directories")
    result = audit(args.folder, args.block, screen(args.screen))
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not result["block_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
