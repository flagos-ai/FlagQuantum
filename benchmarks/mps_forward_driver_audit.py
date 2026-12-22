"""Rebuild cuQuantum driver eligibility from every saved MPS, without timing claims."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any

from benchmarks.mps_forward_driver_capture import FORWARD, SCHEMA, methods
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
    _read,
    _require,
    load_sites,
    reference_scores,
)
from benchmarks.mps_frozen_inputs import SHA256, frozen_gates


def metadata(data: dict[str, Any]) -> None:
    _require(
        data["schema"] == SCHEMA and data["input_sha256"] == SHA256,
        "Protocol or archive mismatch",
    )
    _require(data["flags"] == FORWARD, "Unexpected forward flags")
    _require(
        _hash(data["token"]) and _hash(data["source_sha256"]),
        "Missing device or source identity",
    )
    _require(
        isinstance(data["device"], str) and data["device"].startswith("NVIDIA A800"),
        "Expected an A800",
    )
    for key in ("torch", "cu"):
        _require(
            isinstance(data[key], str) and data[key].strip(), "Missing library version"
        )


def audit_case(folder: Path, i: int, meta: dict[str, Any]) -> dict[str, Any]:
    case = CASES[i]
    gates = frozen_gates(case)
    stop = cycle_stop(case, gates)
    path = folder / f"case{i}"
    _require((path / "done").is_file(), "Unfinished capture")
    raw = _read(path / "data.json")
    _require(
        type(raw["i"]) is int and raw["i"] == i and raw["digest"] == gate_digest(gates),
        "Input mismatch",
    )
    _require(
        type(raw["stop"]) is type(stop) and raw["stop"] == stop,
        "Cycle boundary mismatch",
    )
    _require(
        all(raw[k] == meta[k] for k in ("cu", "torch", "device")), "Runtime mismatch"
    )
    _require(
        set(raw) == {"i", "digest", "stop", "torch", "cu", "device", "rows"},
        "Unexpected case fields",
    )
    rows = raw["rows"]
    _require(
        isinstance(rows, list) and [r["k"] for r in rows] == methods(stop),
        "Driver roster mismatch",
    )
    states: dict[str, Sites] = {}
    for row in rows:
        _require("ok" not in row and "pair" not in row, "Unexpected saved verdict")
        row["ok"] = row["pair"] = False
        if "error" in row:
            _require(
                set(row) == {"k", "error", "ok", "pair"}
                and isinstance(row["error"], str)
                and row["error"].strip(),
                "Malformed error",
            )
            continue
        _require(
            set(row) == {"k", "h", "ms", "ok", "pair"}
            and type(row["ms"]) in (float, int)
            and 0 < row["ms"] < math.inf,
            "Invalid timing record",
        )
        h = row["h"]
        _require(_hash(h), "Invalid site hash")
        if h not in states:
            states[h] = load_sites(path / f"{h}.pt", h, case)
        norm = inner(states[h], states[h]).real
        if not math.isfinite(norm) or norm <= 0:
            row["error"] = "Invalid output norm"
            del states[h]
    if not states:
        return dict(**raw, case=case.name, eligible=[], paired=[], passed=False)
    # Use one reference solve per case. Qualify each method independently
    # before checking the pair, even when the FlagQuantum result failed.
    base = rows[0]
    target, goal, measurements = reference_scores(case, states)
    for row in rows:
        if "error" in row:
            continue
        item = measurements[row["h"]]
        row.update(
            norm=item["norm"],
            physical=item["physical"],
            capped=item["capped"],
            target_norm=target,
            target_physical=goal,
            ok=item["passed"],
        )
        if "error" not in base:
            direct = fidelity(states[base["h"]], states[row["h"]])
            row.update(
                direct=direct,
                pair=row["ok"]
                and base["ok"]
                and abs(1 - direct) <= FIDELITY_TOL
                and abs(base["physical"] - row["physical"]) <= FIDELITY_TOL
                and abs(base["norm"] - row["norm"]) <= NORM_TOL,
            )
    eligible = [r["k"] for r in rows[1:] if r["ok"]]
    paired = [r["k"] for r in rows[1:] if r["pair"]]
    return dict(
        **raw, case=case.name, eligible=eligible, paired=paired, passed=bool(paired)
    )


def audit(folder: Path, *, historical: bool = False) -> dict[str, Any]:
    if historical:
        _require(
            not (folder / "meta.json").exists(),
            "Historical mode only accepts unversioned captures",
        )
        first = _read(folder / "case0" / "data.json")
        meta = {k: first[k] for k in ("device", "cu", "torch")}
    else:
        meta = _read(folder / "meta.json")
        metadata(meta)
    results = []
    for i, case in enumerate(CASES):
        try:
            results.append(audit_case(folder, i, meta))
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OSError,
            ArithmeticError,
            EOFError,
            pickle.UnpicklingError,
            RuntimeError,
        ) as exc:
            results.append(dict(case=case.name, passed=False, error=str(exc)))
    return dict(
        schema=SCHEMA,
        metadata=meta,
        historical=historical,
        release_gate_allowed=False,
        scalability_claim_allowed=False,
        results=results,
        passed=all(r["passed"] for r in results),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.folder.resolve()):
        parser.error("Write the report outside the raw directory")
    result = audit(args.folder, historical=args.historical)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
