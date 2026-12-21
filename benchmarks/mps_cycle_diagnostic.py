"""Standalone two-stage cuTensorNet accuracy and forward timing diagnostic.

Only sum synchronized compute_output_state calls. This deliberately omits
the intermediate clone, state handoff and second network construction.
The two-stage result is ineligible for the fixed-cap leaderboard.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import replace

import torch

import flagquantum as fq
from benchmarks.mps_balanced_reference import checked_sites
from benchmarks.mps_forward_parity import (
    DRIVERS,
    STRESS,
    Sites,
    dense,
    fidelity,
    flatten,
    gate_digest,
    inner,
    qualifies,
    run_cuquantum,
    stamp,
)
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_prefix_audit import configure
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.controlled import diagonal_cycle_closure


@torch.no_grad()
def main() -> None:
    import cuquantum

    configure()
    case = next(c for c in STRESS if c.name == "qaoa-12-5-8-123")
    gates = trial_gates(case)
    ref = checked_sites(case, gates)
    norm = inner(ref, ref).real
    ideal = dense(case.wires, gates)
    circuit = fq.Circuit(case.wires, device="cuda:0", dtype=torch.complex64)
    operands = []
    for w, m in gates:
        matrix = m.cuda(0).contiguous()
        circuit.any(*w, matrix=matrix, name="prebuilt")
        operands.append((list(w), matrix.reshape([2] * (2 * len(w)))))
    closure = diagonal_cycle_closure(tuple(circuit.to_ir()), case.wires)
    if closure is None:
        raise ValueError("No proven rank-four diagonal closure")
    stop = closure + 1

    def run(name: str, check: bool, cap: int = 4) -> tuple[float, Sites]:
        if name == "fq":
            start = stamp()
            state = run_mps(
                circuit, max_bond=case.cap, device=torch.device("cuda:0"), cutoff=0.0
            )
            duration = stamp() - start
            return duration, [a[0].cpu() for a in state.tensors] if check else []
        first, sites = run_cuquantum(
            replace(case, cap=cap), operands[:stop], name, True
        )
        second, out = run_cuquantum(case, operands[stop:], name, check, initial=sites)
        return first + second, [a.cpu() for a in out]

    def compare(cap: int) -> dict[str, dict[str, float]]:
        checks = {}
        base: Sites = []
        for name in (*DRIVERS, "fq"):
            _, out = run(name, True, cap)
            if name == "gesvd":
                base = out
            v = flatten(out)
            checks[name] = dict(
                norm2=inner(out, out).real,
                capped=fidelity(out, ref),
                strict=fidelity(out, base),
                reference=float(
                    (torch.vdot(v, ideal).abs() / (v.norm() * ideal.norm())).square()
                ),
            )
        return checks

    control = compare(case.cap)
    checks = compare(4)
    names = [n for n in checks if qualifies(checks, n, case, capped_norm2=norm)]
    samples: dict[str, list[float]] = {n: [] for n in names}
    for i in range(10):
        for name in names[i % len(names) :] + names[: i % len(names)] if names else []:
            elapsed, _ = run(name, False)
            if i:
                samples[name].append(elapsed)
    medians = {n: statistics.median(s) for n, s in samples.items()}
    print(
        json.dumps(
            dict(
                diagnostic="two_stage_compute_only",
                case=case.name,
                digest=gate_digest(gates),
                gpu=torch.cuda.get_device_name(0),
                torch=torch.__version__,
                cuquantum=cuquantum.__version__,
                stop=stop,
                capped_norm2=norm,
                control=control,
                metrics=checks,
                samples=samples,
                medians=medians,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
