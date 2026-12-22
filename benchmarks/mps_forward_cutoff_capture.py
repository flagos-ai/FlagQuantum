"""Capture a complex64 cutoff sweep or time every independently eligible arm.

Use a fresh output directory for each phase. One CUDA device must be visible.
The screen directory stays read-only during timing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import torch

from benchmarks.mps_forward_cutoff_audit import (
    CUTOFFS,
    POLICY,
    Arm,
    Row,
    qualify,
    schedule,
)
from benchmarks.mps_forward_driver_capture import _inputs, _run, _write, methods
from benchmarks.mps_forward_parity import cycle_stop, gate_digest, stamp
from benchmarks.mps_forward_repeat_capture import _exclusive
from benchmarks.mps_forward_repeats import CASES, _require, site_digest
from benchmarks.mps_frozen_inputs import SHA256, frozen_gates


def _plan(
    screen: Path | None, index: int, stop: int | None, runtime: Row
) -> list[tuple[int | None, Arm]]:
    if screen is None:
        return [(None, (key, eps)) for key in methods(stop)[1:] for eps in CUTOFFS]
    raw, rows, _ = qualify(screen, index)
    _require(
        all(raw[k] == runtime[k] for k in ("cu", "device", "torch")), "Runtime mismatch"
    )
    arms: list[Arm] = [("fq", None), *((r["k"], r["eps"]) for r in rows if r["passed"])]
    if len(arms) == 1:
        return []
    return [
        (j, arms[a])
        for j, order in enumerate(schedule(index, len(arms)))
        for a in order
    ]


@torch.no_grad()
def collect(output: Path, screen: Path | None, indices: list[int]) -> None:
    """Capture prebuilt gates and record exceptions without dropping arms."""
    import cuquantum
    from cuquantum.bindings.cutensornet import cuTensorNetError

    _require(
        indices
        and len(indices) == len(set(indices))
        and all(0 <= i < len(CASES) for i in indices),
        "Invalid case selection",
    )
    if screen is not None:
        _require(
            screen.is_dir() and not output.resolve().is_relative_to(screen.resolve()),
            "Keep timing separate from screening",
        )
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    _require(
        gpu.isdecimal() and os.getenv("CUDA_DEVICE_ORDER") == "PCI_BUS_ID",
        "Expected one GPU in PCI_BUS_ID order",
    )
    _exclusive(gpu, set())
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    if screen is not None:
        os.environ.update(POLICY)
    torch.set_num_threads(1)
    _require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name().startswith("NVIDIA A800"),
        "Expected one A800",
    )
    torch.empty(1, device="cuda:0")
    stamp()
    uid = torch.cuda.get_device_properties(0).uuid
    _require(uid, "Missing device identity")
    pid = {os.getpid()}
    _exclusive(gpu, pid)
    output.mkdir()
    runtime: Row = dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cu=cuquantum.__version__,
        token=hashlib.sha256(str(uid).encode()).hexdigest(),
    )
    for index in indices:
        case = CASES[index]
        gates = frozen_gates(case)
        stop = cycle_stop(case, gates)
        plan = _plan(screen, index, stop, runtime)
        circuit, operands = _inputs(case, gates)
        record: Row = dict(**runtime, case=case.name, sha=SHA256, stop=stop, rows=[])
        if screen is None:
            record["digest"] = gate_digest(gates)
        else:
            record["flags"] = POLICY
        for j, (method, eps) in plan:
            _exclusive(gpu, pid)
            row: Row = dict(k=method, eps=eps)
            if j is not None:
                row["j"] = j
            try:
                ms, sites = _run(case, method, stop, circuit, operands, abs_cutoff=eps)
                _require(
                    all(s.dtype == torch.complex64 for s in sites),
                    "Unexpected precision",
                )
            except (ValueError, RuntimeError, cuTensorNetError) as exc:
                row["error"] = f"{type(exc).__name__} {exc}"[:320]
            else:
                h = site_digest(sites)
                path = output / f"{index}-{h}.pt"
                if not path.exists():
                    torch.save(sites, path)
                row.update(h=h, ms=ms)
                del sites
            record["rows"].append(row)
            _exclusive(gpu, pid)
            print(index, j, method, eps, row.get("error", "saved"), flush=True)
        _write(output / f"case{index}.json", record)
        print("done", index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(len(CASES))))
    args = parser.parse_args()
    collect(args.output, args.screen, args.cases)
