"""Persist gathered and independent MPS sites outside distributed timing."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    LONG,
    NORM_TOL,
    STRESS,
    SUITE,
    Case,
    Gate,
    Sites,
    dense,
    expanded,
    fidelity,
    inner,
)
from benchmarks.mps_frozen_inputs import sharded_gates


def save_sites(
    directory: Path, case: Case, digest: str, actual: Sites, capped: Sites
) -> str:
    """Create a fresh case-specific snapshot and bind its bytes to the rank report."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (case.name + ".pt")
    with target.open("xb") as output:
        torch.save(
            dict(
                case=case.name,
                gate_sha256=digest,
                actual=[x.detach().cpu().clone() for x in actual],
                capped=[x.detach().cpu().clone() for x in capped],
            ),
            output,
        )
    return hashlib.sha256(target.read_bytes()).hexdigest()


def load_sites(directory: Path, case: Case, row: dict[str, Any]) -> tuple[Sites, Sites]:
    """Bind both CPU tensor lists to the workload, gate stream and raw report."""
    raw = (directory / (case.name + ".pt")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["snapshot_sha256"]:
        raise ValueError("MPS snapshot hash mismatch")
    data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    _, metadata = sharded_gates(case)
    if (
        row["case"] != asdict(case)
        or data["case"] != case.name
        or data["gate_sha256"] != row["gate_sha256"]
        or row["gate_sha256"] != metadata["gate_sha256"]
        or row.get("input_archive_sha256", metadata["input_archive_sha256"])
        != metadata["input_archive_sha256"]
    ):
        raise ValueError("MPS snapshot input mismatch")
    for key, dtype in (("actual", torch.complex64), ("capped", torch.complex128)):
        tensors = data[key]
        left = 1
        if len(tensors) != case.wires:
            raise ValueError("Unexpected MPS snapshot length")
        for t in tensors:
            if not (
                isinstance(t, torch.Tensor)
                and t.dtype == dtype
                and t.layout == torch.strided
                and t.ndim == 3
                and tuple(t.shape[:2]) == (left, 2)
                and 1 <= t.shape[-1] <= case.cap
            ):
                raise ValueError("Unexpected MPS snapshot tensor")
            left = t.shape[-1]
        if left != 1:
            raise ValueError("Unexpected MPS snapshot boundary")
    return data["actual"], data["capped"]


@torch.no_grad()
def verify_sites(
    directory: Path, case: Case, row: dict[str, Any]
) -> tuple[list[Gate], Sites, Sites, Sites | torch.Tensor, float]:
    """Recompute the reported norms and overlaps before touching the GPU."""
    from benchmarks.mps_sharded_forward import _reference_score

    if (
        row.get("cuquantum_mps") is not None
        or row.get("backend") != "gloo"
        or row.get("cycle_rank") is not True
    ):
        raise ValueError("Expected a CPU cycle snapshot without a prior GPU check")
    actual, capped = load_sites(directory, case, row)
    gates, _ = sharded_gates(case)
    ref = (
        dense(case.wires, gates)
        if case.wires <= 12
        else expanded(case.wires, gates, torch.device("cpu"))
    )
    ref_norm = (
        float(torch.vdot(ref, ref).real)
        if isinstance(ref, torch.Tensor)
        else inner(ref, ref).real
    )
    norm = inner(actual, actual).real
    score = _reference_score(actual, ref, norm, ref_norm)
    for key, value in dict(
        norm2=norm,
        reference_norm2=ref_norm,
        fidelity_vs_untruncated=score,
        balanced_reference_norm2=inner(capped, capped).real,
        balanced_reference_fidelity=fidelity(actual, capped),
    ).items():
        if not math.isclose(row[key], value, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Snapshot differs from reported {key}")
    return gates, actual, capped, ref, ref_norm


@torch.no_grad()
def replay(directory: Path, case: Case, row: dict[str, Any]) -> dict[str, Any]:
    """Validate one saved CPU shard result against rank-independent CUDA MPS."""
    from benchmarks.mps_sharded_forward import _cuquantum_check

    gates, actual, capped, ref, ref_norm = verify_sites(directory, case, row)
    comparison = _cuquantum_check(
        case,
        gates,
        actual,
        ref,
        row["norm2"],
        row["fidelity_vs_untruncated"],
        ref_norm,
        capped,
        cuq_cycle=True,
    )
    passed = comparison["passed"]
    if passed:
        anchor = comparison["metrics"]["gesvd"]
        passed = (
            abs(anchor["balanced"] - 1) <= FIDELITY_TOL
            and abs(anchor["norm2"] - row["balanced_reference_norm2"]) <= NORM_TOL
        )
    return dict(
        row, cuquantum_mps=comparison, cuq_cycle=True, passed=row["passed"] and passed
    )


def main() -> None:
    from benchmarks.mps_strong_scaling import cpu_parity, cycle_parity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("sites", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check the CPU report and recompute saved state metrics without CUDA.",
    )
    args = parser.parse_args()
    if args.verify_only == (args.output is not None):
        parser.error("Choose either --verify-only or an output path")
    torch.set_num_threads(1)
    rows = json.loads(args.report.read_text(encoding="utf-8"))
    n = len(SUITE) + len(STRESS)
    cpu_parity(rows[:n], rows[n:])
    if args.verify_only:
        for case, row in zip((*SUITE, *STRESS, *LONG), rows, strict=True):
            verify_sites(args.sites, case, row)
            print(case.name, "CPU snapshot verified", flush=True)
        return
    results = []
    with args.output.open("x", encoding="utf-8") as output:
        for case, row in zip((*SUITE, *STRESS, *LONG), rows, strict=True):
            checked = replay(args.sites, case, row)
            results.append(checked)
            print(
                case.name,
                checked["passed"],
                checked["cuquantum_mps"].get("error"),
                flush=True,
            )
        json.dump(results, output, allow_nan=False)
    cycle_parity(results)


if __name__ == "__main__":
    main()
