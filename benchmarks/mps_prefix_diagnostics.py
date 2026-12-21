"""Rebuild frozen cuTensorNet NetworkState MPS prefixes, outside timing."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_forward_parity import (
    DRIVERS,
    Case,
    Sites,
    fidelity,
    gate_digest,
    inner,
    run_cuquantum,
)
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_prefix_audit import configure, measure
from benchmarks.mps_roundoff import GRID, PAIRS

NAMES = {
    "random-9-8-7-935",
    "random-10-8-7-935",
    "random-11-8-3-933",
    "random-12-8-5-934",
    *(f"qaoa-12-5-{cap}-123" for cap in range(5, 9)),
}
CASES = tuple((s, c) for s, c in PAIRS + GRID if c.name in NAMES)


@torch.no_grad()
def capture(folder: Path) -> None:
    import cuquantum

    configure()
    folder.mkdir()
    for source, case in CASES:
        gates = trial_gates(source)
        operands = []
        outputs = {}
        errors = {}
        for index, (w, m) in enumerate(gates, 1):
            op = m.to(device="cuda:0", dtype=torch.complex128).contiguous()
            operands.append((list(w), op.reshape([2] * 2 * len(w))))
            outputs[index] = {}
            for method in DRIVERS:
                try:
                    _, sites = run_cuquantum(case, operands, method, True, double=True)
                    outputs[index][method] = [t.cpu() for t in sites]
                except (ValueError, RuntimeError) as exc:
                    errors.setdefault(index, {})[method] = str(exc)
            if index % 25 == 0:
                print(case.name, index, len(errors), flush=True)
        torch.save(
            dict(
                name=case.name,
                digest=gate_digest(gates),
                outputs=outputs,
                errors=errors,
                torch_version=str(torch.__version__),
                cuquantum=str(cuquantum.__version__),
                gpu=torch.cuda.get_device_name(0),
            ),
            folder / (case.name + ".pt"),
        )
        print(case.name, len(gates), errors, flush=True)


FQ_MODES = ("strict", "perturbed")


@torch.no_grad()
def capture_flag(folder: Path) -> None:
    """Run the unguarded accelerator path plus a discarded roundoff diagnostic."""
    import flagquantum as fq
    from flagquantum.simulation.mps import run_mps

    configure()
    folder.mkdir()
    for source, case in CASES:
        gates = trial_gates(source)
        outputs = {}
        errors = {}
        circuit = fq.Circuit(
            case.wires, device=torch.device("cuda:0"), dtype=torch.complex128
        )
        for index, (w, m) in enumerate(gates, 1):
            circuit.any(
                *w,
                matrix=m.to(device="cuda:0", dtype=torch.complex128).contiguous(),
                name="prebuilt",
            )
            outputs[index] = {}
            for method in FQ_MODES:
                os.environ["FQ_TRITON_MPS_JACOBI_DOUBLE"] = (
                    "1" if method == "strict" else "roundoff"
                )
                os.environ["FQ_MPS_PRODUCT_SWAP_RANK"] = (
                    "1" if method == "strict" else "0"
                )
                try:
                    state = run_mps(
                        circuit,
                        max_bond=case.cap,
                        cutoff=0.0,
                        device=torch.device("cuda:0"),
                    )
                    outputs[index][method] = [t[0].cpu() for t in state.tensors]
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    errors.setdefault(index, {})[method] = str(exc)
        torch.save(
            dict(
                name=case.name,
                digest=gate_digest(gates),
                outputs=outputs,
                errors=errors,
                torch_version=str(torch.__version__),
                gpu=torch.cuda.get_device_name(0),
            ),
            folder / (case.name + ".pt"),
        )
        print(case.name, len(gates), errors, flush=True)


def precisions(case: Case) -> tuple[int, int]:
    return (900, 1100) if case.name == "random-12-8-5-934" else (50, 90)


def references(folder: Path) -> None:
    from benchmarks.mps_balanced_reference import capped_sites

    folder.mkdir()
    for source, case in CASES:
        gates = trial_gates(source)
        for digits in precisions(case):
            values = {}
            capped_sites(case, gates, digits=digits, observe=values.__setitem__)
            torch.save(
                dict(
                    name=case.name,
                    digest=gate_digest(gates),
                    digits=digits,
                    sites=values,
                ),
                folder / (case.name + f"-{digits}.pt"),
            )


def _check(sites: Sites, case: Case) -> None:
    if len(sites) != case.wires:
        raise ValueError("Wrong site count")
    prev = 1
    for t in sites:
        if (
            t.dtype != torch.complex128
            or t.ndim != 3
            or t.shape[:2] != (prev, 2)
            or not 1 <= t.shape[2] <= case.cap
        ):
            raise ValueError("Invalid complex128 MPS shape")
        prev = t.shape[2]
    if prev != 1:
        raise ValueError("Open right boundary")


def _validate_refs(
    case: Case, low: dict[int, Sites], high: dict[int, Sites], size: int
) -> None:
    expected = set(range(1, size + 1))
    if set(low) != expected or set(high) != expected:
        raise ValueError("Incomplete reference")
    for i, x in low.items():
        y = high[i]
        _check(x, case)
        _check(y, case)
        if not (
            abs(1 - fidelity(x, y)) <= 1e-9
            and abs(inner(x, x).real - inner(y, y).real) <= 1e-8
        ):
            raise ValueError(f"Unresolved reference at {case.name} prefix {i}")


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures = [r["index"] for r in rows if r.get("passed") is False]
    missing = [r["index"] for r in rows if "passed" not in r]
    first = (
        failures[0] if failures and (not missing or failures[0] < missing[0]) else None
    )
    return dict(
        first=first,
        failures=len(failures),
        missing=missing,
        final_pass=rows[-1].get("passed"),
        rows=rows,
    )


def _screen(strict: Sites, perturbed: Sites) -> dict[str, Any]:
    """Report disagreement only. Do not substitute the perturbed state."""
    delta = measure(strict, perturbed)
    f = abs(1 - delta["fidelity"])
    n = abs(delta["norm2_delta"])
    if not math.isfinite(f) or not math.isfinite(n):
        raise ValueError("Invalid screen metrics")
    return dict(infidelity=f, norm_delta=n, alert=f > 2.5e-6 or n > 2.5e-5)


def audit(folder: Path, refs: Path, *, flag: bool = False) -> dict[str, Any]:
    methods = FQ_MODES if flag else DRIVERS
    cases = {}
    env = None
    for source, case in CASES:
        gates = trial_gates(source)
        digest = gate_digest(gates)

        def load(path: Path, case: Case = case, digest: str = digest) -> dict[str, Any]:
            data = torch.load(path, weights_only=True, map_location="cpu")
            if data["name"] != case.name or data["digest"] != digest:
                raise ValueError("Input mismatch")
            return data

        traces = []
        for d in precisions(case):
            ref = load(refs / (case.name + f"-{d}.pt"))
            if ref["digits"] != d:
                raise ValueError("Reference precision mismatch")
            traces.append(ref["sites"])
        low, high = traces
        _validate_refs(case, low, high, len(gates))
        data = load(folder / (case.name + ".pt"))
        device = {
            k: data[k]
            for k in (
                ("torch_version", "gpu")
                if flag
                else ("torch_version", "gpu", "cuquantum")
            )
        }
        if not all(device.values()) or (env is not None and env != device):
            raise ValueError("Mixed or missing environment")
        env = device
        if set(data["outputs"]) != set(high) or not set(data["errors"]) <= set(high):
            raise ValueError("Prefix coverage")
        results = {key: [] for key in methods}
        for i, (w, _) in enumerate(gates, 1):
            states = data["outputs"][i]
            errors = data["errors"].get(i, {})
            if set(states) & set(errors) or set(states) | set(errors) != set(methods):
                raise ValueError("Method coverage")
            for key in methods:
                row = dict(index=i, wires=list(w))
                if key in errors:
                    row.update(error=errors[key])
                else:
                    _check(states[key], case)
                    score = measure(states[key], high[i])
                    if not all(math.isfinite(v) for v in score.values()):
                        raise ValueError("Invalid metrics")
                    row.update(score)
                results[key].append(row)
            if flag and not errors:
                results["strict"][-1]["screen"] = _screen(
                    states["strict"], states["perturbed"]
                )
        cases[case.name] = {key: _summarize(rows) for key, rows in results.items()}
    return dict(environment=env, cases=cases, diagnostic_only=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--flag", action="store_true")
    parser.add_argument("--audit", type=Path, metavar="REFS")
    args = parser.parse_args()
    if args.references:
        if args.flag or args.audit:
            parser.error("--references requires a dedicated output directory")
        references(args.folder)
    elif args.audit:
        print(
            json.dumps(audit(args.folder, args.audit, flag=args.flag), allow_nan=False)
        )
    elif args.flag:
        capture_flag(args.folder)
    else:
        capture(args.folder)
