"""Audit repeated paired single-device MPS forwards from saved outputs.

Each block alternates the old and candidate implementations, reversing the
starting order between cases and blocks. One pair of calls per implementation
warms each block. All outputs, including warmups, must qualify. A pooled
median must never hide a block with more than 5% regression.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
from pathlib import Path
from statistics import geometric_mean, median
from typing import Any

import torch

from benchmarks.mps_balanced_reference import checked_sites
from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    SUITES,
    Case,
    Sites,
    dense,
    expanded,
    fidelity,
    flatten,
    gate_digest,
    inner,
    requires_unit_fidelity,
)
from benchmarks.mps_frozen_inputs import SHA256, frozen_gates

CASES = tuple(c for suite in SUITES.values() for c in suite)
BLOCKS = 4
LIMIT = 1.05
KEYS = ("old", "auto")
FLAGS = {
    "FQ_MPS_AUTO": "1",
    "FQ_MPS_CONTROLLED_EXPANSION": "1",
    "FQ_MPS_STRUCTURAL_RANK": "1",
    "FQ_MPS_BALANCED_SVD": "auto",
    "FQ_MPS_CYCLE_RANK": "auto",
    "FQ_MPS_SPATIAL_ONE_SITE": "1",
    "FQ_MPS_GROUP_SWAP_REPORTS": "auto",
    "FQ_MPS_GROUP_ADJACENT_REPORTS": "auto",
    "FQ_TRITON_MPS_TWO_SITE": "1",
    "FQ_TRITON_MPS_QR": "1",
    "FQ_TRITON_MPS_GATE_QR": "1",
    "FQ_MPS_SVD_STATS": "1",
    "FQ_TRITON_MPS_CONTROLLED": "1",
}


def _require(ok: object, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _hash(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def worker_flags(key: str, *, pair_graph_projection: bool = False) -> dict[str, str]:
    """Keep the reference fixed for both candidate policies."""
    _require(key in KEYS, "Unknown worker")
    flags = FLAGS.copy()
    if key == "auto":
        flags["FQ_MPS_PRECISE_FORWARD"] = "auto"
        if pair_graph_projection:
            flags.update(FQ_MPS_PAIR_GRAPH="1", FQ_MPS_LOCAL_PROJECTION_32="1")
    return flags


def metadata(data: dict[str, Any], *, pair_graph_projection: bool = False) -> None:
    _require(set(data) == set(KEYS), "Unexpected workers")
    for key in KEYS:
        record = data[key]
        _require(record["key"] == key, "Worker key mismatch")
        _require(type(record["pid"]) is int and record["pid"] > 0, "Invalid PID")
        _require(_hash(record["token"]), "Missing physical device token")
        _require(_hash(record.get("source_sha256")), "Missing source hash")
        for field in ("device", "torch", "token"):
            value = record[field]
            _require(
                isinstance(value, str) and value and value == data["old"][field], field
            )
        _require(record["device"].startswith("NVIDIA A800"), "Expected an A800")
        expected = worker_flags(key, pair_graph_projection=pair_graph_projection)
        _require(record["flags"] == expected, "Unexpected forward flags")
    _require(data["auto"]["pid"] != data["old"]["pid"], "Expected isolated workers")


def site_digest(sites: Sites) -> str:
    h = hashlib.sha256()
    for x in sites:
        h.update(str(tuple(x.shape)).encode())
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def _load(path: Path, i: int, digest: str, case: Case) -> Sites:
    return load_sites(path / f"{i}-{digest}.pt", digest, case)


def load_sites(file: Path, digest: str, case: Case) -> Sites:
    """Verify a saved state against its declared dimensions and content digest."""
    sites = load_site_payload(file, digest, case)
    _require(all(torch.isfinite(x).all().item() for x in sites), "Invalid site or bond")
    return sites


def load_site_payload(file: Path, digest: str, case: Case) -> Sites:
    """Authenticate layout and bytes before classifying nonfinite solver outputs."""
    _require(_hash(digest), "Invalid output hash")
    sites: Sites = torch.load(file, map_location="cpu", weights_only=True)
    _require(isinstance(sites, list) and len(sites) == case.wires, "Site count")
    left = 1
    for x in sites:
        _require(
            isinstance(x, torch.Tensor)
            and x.layout == torch.strided
            and x.dtype == torch.complex64
            and x.ndim == 3
            and x.shape[:2] == (left, 2)
            and 0 < x.shape[2] <= case.cap,
            "Invalid site or bond",
        )
        left = x.shape[2]
    _require(left == 1 and site_digest(sites) == digest, "Site boundary or digest")
    return sites


def block(rows: list[dict[str, Any]], i: int, b: int, gates: str) -> dict[str, Any]:
    _require(len(rows) == 10, "Incomplete block")
    times: dict[str, list[float]] = {k: [] for k in KEYS}
    peaks = dict.fromkeys(KEYS, 0)
    hashes: dict[str, set[str]] = {k: set() for k in KEYS}
    for index, row in enumerate(rows):
        j, slot = divmod(index, 2)
        key = KEYS[(i + b + j + slot) % 2]
        _require(
            row["key"] == key
            and row["digest"] == gates
            and all(
                type(row[k]) is int and row[k] == v
                for k, v in (("i", i), ("block", b), ("j", j))
            ),
            "Trial order or frozen input mismatch",
        )
        _require(
            all(
                isinstance(row[k], list) and len(row[k]) == 2
                for k in ("ms", "peaks", "hashes")
            ),
            "Expected two samples",
        )
        for t, p, h in zip(row["ms"], row["peaks"], row["hashes"], strict=True):
            _require(type(t) in (int, float) and 0 < t < math.inf, "Invalid time")
            _require(
                type(p) is int and p > 0 and _hash(h), "Invalid allocation or hash"
            )
            hashes[key].add(h)
            if j:
                times[key].append(t)
                peaks[key] = max(peaks[key], p)
    a, btime = (median(times[k]) for k in KEYS)
    return dict(
        old_ms=a,
        auto_ms=btime,
        ratio=btime / a,
        peaks=peaks,
        hashes={k: sorted(v) for k, v in hashes.items()},
        samples=times,
    )


def reference_scores(
    case: Case, outputs: dict[str, Sites]
) -> tuple[float, float, dict[str, dict[str, Any]]]:
    """Score all distinct outputs against a common independent reference."""
    gates = frozen_gates(case)
    ideal = (
        dense(case.wires, gates)
        if case.wires <= 12
        else expanded(case.wires, gates, torch.device("cpu"))
    )

    def physical(sites: Sites) -> float:
        if isinstance(ideal, torch.Tensor):
            v = flatten(sites)
            return float(
                abs(torch.vdot(v, ideal).item()) ** 2
                / (torch.vdot(v, v).real.item() * torch.vdot(ideal, ideal).real.item())
            )
        return fidelity(sites, ideal)

    ref = None if requires_unit_fidelity(case) else checked_sites(case, gates)
    target = 1.0 if ref is None else inner(ref, ref).real
    goal = 1.0 if ref is None else physical(ref)
    measurements = {}
    for h, s in outputs.items():
        norm = inner(s, s).real
        overlap = physical(s)
        capped = overlap if ref is None else fidelity(s, ref)
        measurements[h] = dict(
            norm=norm,
            physical=overlap,
            capped=capped,
            passed=abs(norm - target) <= NORM_TOL
            and abs(1 - capped) <= FIDELITY_TOL
            and abs(overlap - goal) <= FIDELITY_TOL,
        )
    return target, goal, measurements


def accuracy(
    case: Case, outputs: dict[str, Sites], groups: dict[str, set[str]]
) -> dict[str, Any]:
    target, goal, measurements = reference_scores(case, outputs)
    errors = []
    for a in sorted(groups["old"]):
        for b in sorted(groups["auto"]):
            x, y = measurements[a], measurements[b]
            errors.append(
                (
                    abs(fidelity(outputs[a], outputs[b]) - 1),
                    abs(x["norm"] - y["norm"]),
                    abs(x["physical"] - y["physical"]),
                )
            )
    direct, delta, physical_delta = (max(col) for col in zip(*errors, strict=True))
    return dict(
        target_norm=target,
        target_physical=goal,
        measurements=measurements,
        direct_error=direct,
        norm_delta=delta,
        physical_delta=physical_delta,
        passed=all(m["passed"] for m in measurements.values())
        and direct <= FIDELITY_TOL
        and delta <= NORM_TOL
        and physical_delta <= FIDELITY_TOL,
    )


def audit_case(path: Path, i: int) -> dict[str, Any]:
    case = CASES[i]
    digest = gate_digest(frozen_gates(case))
    blocks = [block(_read(path / f"{b}-{i}.json"), i, b, digest) for b in range(BLOCKS)]
    groups = {k: {h for row in blocks for h in row["hashes"][k]} for k in KEYS}
    outputs = {h: _load(path, i, h, case) for h in sorted(set.union(*groups.values()))}
    checks = accuracy(case, outputs, groups)
    pooled = [median(t for row in blocks for t in row["samples"][k]) for k in KEYS]
    ratios = [row["ratio"] for row in blocks]
    return dict(
        case=case.name,
        gate_sha256=digest,
        blocks=blocks,
        accuracy=checks,
        old_ms=pooled[0],
        auto_ms=pooled[1],
        ratio=pooled[1] / pooled[0],
        worst_ratio=max(ratios),
        slow_blocks=sum(r > LIMIT for r in ratios),
        passed=checks["passed"]
        and max(ratios) <= LIMIT
        and pooled[1] / pooled[0] <= LIMIT,
    )


def audit(path: Path, *, pair_graph_projection: bool = False) -> dict[str, Any]:
    info = _read(path / "meta.json")
    metadata(info, pair_graph_projection=pair_graph_projection)
    results = []
    for i, case in enumerate(CASES):
        try:
            results.append(audit_case(path, i))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RuntimeError,
            ArithmeticError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            results.append(dict(case=case.name, passed=False, error=str(exc)))
    qualified = all(r.get("accuracy", {}).get("passed") for r in results)
    return dict(
        schema="mps-forward-repeat-v1",
        release_gate_allowed=False,
        scalability_claim_allowed=False,
        input_archive_sha256=SHA256,
        metadata=info,
        limit=LIMIT,
        results=results,
        accuracy_complete=qualified,
        geomean_speedup=geometric_mean(1 / r["ratio"] for r in results)
        if qualified
        else None,
        passed=all(r["passed"] for r in results),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pair-graph-projection", action="store_true")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.folder.resolve()):
        parser.error("Write reports outside the raw data folder")
    report = audit(args.folder, pair_graph_projection=args.pair_graph_projection)
    args.output.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
