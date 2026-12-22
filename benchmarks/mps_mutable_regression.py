"""Re-audit two fixed, resident MPS captures and report every regression."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
from pathlib import Path

import torch

from benchmarks.mps_forward_parity import FIDELITY_TOL
from benchmarks.mps_mutable_audit import audit, random_ref
from benchmarks.mps_mutable_forward import CAP16_PAIRS, GRID, PAIRS, WIDE_PAIRS, gate_digest
from benchmarks.mps_small_bonds_audit import require


def _protocol(folder):
    rows = [
        json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()
    ]
    names = [r["name"] for r in rows]
    wide = names == [c.name for _, c in WIDE_PAIRS]
    cap16 = names == [c.name for _, c in CAP16_PAIRS]
    require(wide or cap16 or names == [c.name for _, c in PAIRS + GRID], "coverage")
    blob = (folder / (rows[0]["name"] + ".pt")).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == rows[0]["sha256"], "digest")
    first = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    keys = (
        "wide",
        "cap16",
        "early_check",
        "routed",
        "native",
        "screen_tails",
        "parallel_retry",
        "retry_invalid",
        "refine_screened",
        "retain_backoff_hint",
        "group_bonds",
        "shared_jacobi",
        "sweep_peak",
        "fuse_layout",
        "parallel_compile",
        "overlap_probe",
        "preview_suffix",
        "gesvdr",
    )
    options = {key: first.get(key, False) for key in keys}
    require(all(type(v) is bool for v in options.values()), "protocol flags")
    require(options["wide"] is wide, "suite identity")
    require(options["cap16"] is cap16, "cap16 identity")
    options["retry_interval"] = first.get("retry_interval", 1)
    return options, {row["sha256"] for row in rows}


def _compare(before, after):
    require(before.get("wide", False) is after.get("wide", False), "suite mismatch")
    require(before.get("cap16", False) is after.get("cap16", False), "suite mismatch")
    require(before["environment"] == after["environment"], "device mismatch")
    require(not before["controls"] and not after["controls"], "fixed protocol")
    require(before["gesvdr"] is after["gesvdr"], "driver protocol")
    issues = []
    details = {}
    for group, field in (("rows", "medians_ms"), ("jobs", "with_build_ms")):
        records = []
        for a, b in zip(before[group], after[group], strict=True):
            key = (a["case"], a.get("variant"))
            require(key == (b["case"], b.get("variant")), "pairing")
            flags = []
            ratio = None
            for label, item in (("baseline", a), ("candidate", b)):
                if item.get("errors"):
                    flags.append(label + "_error")
                elif group == "rows" and not item["passed"]:
                    flags.append(label + "_accuracy")
                if not item.get("errors") and item.get("anchor_delta", 0) > FIDELITY_TOL:
                    flags.append(label + "_anchor")
                if before["gesvdr"] and not item.get("errors"):
                    if item["direct"]["aligned"] is not True:
                        flags.append(label + "_direct_unverified")
                    elif item["direct"].get("anchored") is False:
                        flags.append(label + "_direct_anchor")
                if item["speedup"] is None:
                    flags.append(label + "_unscored")
            if not a.get("errors") and not b.get("errors"):
                ratio = b[field]["graph"] / a[field]["graph"]
                if ratio > 1.05:
                    flags.append("regression")
            row = dict(
                case=key[0],
                variant=key[1],
                ratio=ratio,
                speedup=b["speedup"],
                flags=flags,
            )
            if flags:
                issues.append(dict(group=group, **row))
            records.append(row)
        speedups = [r["speedup"] for r in records if r["speedup"] is not None]
        details[group] = dict(
            records=records,
            scored=len(speedups),
            scored_geomean=statistics.geometric_mean(speedups) if speedups else None,
            regressions=sum("regression" in r["flags"] for r in records),
        )
    direct_speedup = None
    if after["gesvdr"] and all(
        r.get("direct", {}).get("speedup") for r in after["rows"]
    ):
        direct_speedup = statistics.geometric_mean(
            r["direct"]["speedup"] for r in after["rows"]
        )
    return dict(
        **details,
        direct_speedup=direct_speedup,
        issues=issues,
        strict_speedup=after["strict_speedup"],
        targets_met=not issues
        and (after["strict_speedup"] or 0) >= 1.5
        and (not after["gesvdr"] or (direct_speedup or 0) >= 1.5),
        release_gate_allowed=False,
    )


def compare(baseline: Path, candidate: Path):
    old, seen = _protocol(baseline)
    new, current = _protocol(candidate)
    require(old.get("wide", False) is new.get("wide", False), "suite mismatch")
    require(old.get("cap16", False) is new.get("cap16", False), "suite mismatch")
    require(old["gesvdr"] == new["gesvdr"], "driver protocol")
    require(seen.isdisjoint(current), "reused snapshots")
    references = {}

    def reference(case, gates):
        key = (case.name, gate_digest(gates))
        if key not in references:
            references[key] = random_ref(case, gates)[0]
        return references[key]

    before = audit(baseline, reference=reference, **old)
    after = audit(candidate, reference=reference, **new)
    return dict(
        environment=after["environment"],
        baseline=old,
        candidate=new,
        **_compare(before, after),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = compare(args.baseline, args.candidate)
    print(json.dumps(report, allow_nan=False))
    if not report["targets_met"]:
        raise SystemExit(1)
