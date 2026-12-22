"""Capture every cuTensorNet NetworkState MPS driver before timing comparisons.

This is a one-shot qualification run. It does not establish a speedup.
Use a new folder per run. Never overwrite a previous observation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import torch

import flagquantum as fq
from benchmarks.mps_forward_parity import (
    DRIVERS,
    Case,
    Gate,
    Sites,
    cycle_stop,
    gate_digest,
    run_cuquantum,
    stamp,
)
from benchmarks.mps_forward_repeat_capture import _exclusive, _source_hash
from benchmarks.mps_forward_repeats import CASES, FLAGS, site_digest
from benchmarks.mps_frozen_inputs import SHA256, frozen_gates
from flagquantum.simulation.mps import run_mps

FORWARD = dict(FLAGS, FQ_MPS_PRECISE_FORWARD="auto")
SCHEMA = "mps-driver-screen-v1"


def methods(stop: int | None) -> list[str]:
    drivers = [*DRIVERS, "gesvdr"]
    return ["fq", *drivers] + ([] if stop is None else ["cycle_" + d for d in drivers])


def _inputs(
    case: Case, gates: list[Gate]
) -> tuple[fq.Circuit, list[tuple[list[int], torch.Tensor]]]:
    device = torch.device("cuda:0")
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    operands = []
    for wires, matrix in gates:
        gate = matrix.to(device).contiguous()
        if len(wires) == 2 and torch.equal(matrix, cx):
            circuit.cx(*wires)
        else:
            circuit.any(*wires, matrix=gate, name="prebuilt")
        operands.append((list(wires), gate.reshape([2] * (2 * len(wires)))))
    return circuit, operands


def _run(
    case: Case,
    method: str,
    stop: int | None,
    circuit: fq.Circuit,
    operands: list[tuple[list[int], torch.Tensor]],
    *,
    abs_cutoff: float | None = None,
) -> tuple[float, Sites]:
    if method == "fq":
        if abs_cutoff is not None:
            raise ValueError("The driver cutoff applies only to NetworkState")
        start = stamp()
        state = run_mps(circuit, max_bond=case.cap, cutoff=0.0, device="cuda:0")
        return stamp() - start, [s[0].cpu().clone() for s in state.tensors]
    solve = (
        run_cuquantum
        if abs_cutoff is None
        else partial(run_cuquantum, abs_cutoff=abs_cutoff)
    )
    if method.startswith("cycle_"):
        if stop is None:
            raise ValueError("Missing cycle boundary")
        driver = method.removeprefix("cycle_")
        first, mid = solve(replace(case, cap=4), operands[:stop], driver, True)
        elapsed, output = solve(case, operands[stop:], driver, True, initial=mid)
        elapsed += first
    else:
        elapsed, output = solve(case, operands, method, True)
    return elapsed, [s.cpu() for s in output]


def _write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")


@torch.no_grad()
def collect(folder: Path) -> None:
    import cuquantum
    from cuquantum.bindings.cutensornet import cuTensorNetError

    index = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not index.isdecimal() or os.getenv("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Select one physical GPU in PCI_BUS_ID order")
    _exclusive(index, set())
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    os.environ.update(FORWARD)
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_name().startswith(
        "NVIDIA A800"
    ):
        raise ValueError("Expected one A800")
    torch.zeros(1, device="cuda:0")
    stamp()
    uid = torch.cuda.get_device_properties(0).uuid
    if not uid:
        raise ValueError("Missing GPU identifier")
    pid = {os.getpid()}
    _exclusive(index, pid)
    folder.mkdir()
    common = dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cu=cuquantum.__version__,
    )
    _write(
        folder / "meta.json",
        dict(
            schema=SCHEMA,
            flags=FORWARD,
            token=hashlib.sha256(str(uid).encode()).hexdigest(),
            source_sha256=_source_hash(Path(fq.__file__).resolve().parent.parent),
            input_sha256=SHA256,
            **common,
        ),
    )
    for i, case in enumerate(CASES):
        gates = frozen_gates(case)
        stop = cycle_stop(case, gates)
        circuit, operands = _inputs(case, gates)
        path = folder / f"case{i}"
        path.mkdir()
        rows = []
        for method in methods(stop):
            _exclusive(index, pid)
            row: dict[str, Any] = {"k": method}
            try:
                elapsed, sites = _run(case, method, stop, circuit, operands)
            except (ValueError, RuntimeError, cuTensorNetError) as exc:
                row.update(error=f"{type(exc).__name__} {exc}"[:320])
            else:
                h = site_digest(sites)
                if not (path / f"{h}.pt").exists():
                    torch.save(sites, path / f"{h}.pt")
                row.update(ms=elapsed, h=h)
                del sites
            _exclusive(index, pid)
            rows.append(row)
            print(i, method, row.get("error", "saved"), flush=True)
        _write(
            path / "data.json",
            dict(i=i, digest=gate_digest(gates), stop=stop, rows=rows, **common),
        )
        (path / "done").touch()
    _exclusive(index, pid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    collect(parser.parse_args().folder)
