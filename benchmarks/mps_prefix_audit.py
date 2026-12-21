"""Locate capped accuracy failures by rebuilding frozen QAOA prefixes.

Run python -m benchmarks.mps_prefix_audit on a single visible GPU.
These are independent computations, not samples of a timed execution.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import torch

import flagquantum as fq
from benchmarks.mps_balanced_reference import capped_sites
from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    STRESS,
    Case,
    Gate,
    Sites,
    fidelity,
    gate_digest,
    inner,
    run_cuquantum,
)
from benchmarks.mps_frozen_inputs import trial_gates
from flagquantum.simulation.mps import run_mps


def references(case: Case, gates: Sequence[Gate]) -> dict[int, Sites]:
    """Require convergence at every prefix before comparing either backend."""
    low: dict[int, Sites] = {}
    high: dict[int, Sites] = {}
    for digits, values in ((50, low), (90, high)):
        capped_sites(case, gates, digits=digits, observe=values.__setitem__)
    for i in range(1, len(gates) + 1):
        x, y = low[i], high[i]
        if not (
            abs(1 - fidelity(x, y)) <= 1e-9
            and abs(inner(x, x).real - inner(y, y).real) <= 1e-8
        ):
            raise ValueError(f"Independent references disagree at prefix {i}")
    return high


def measure(sites: Sites, ref: Sites) -> dict[str, float | bool]:
    x = [a.cpu() for a in sites]
    overlap = fidelity(x, ref)
    delta = inner(x, x).real - inner(ref, ref).real
    return dict(
        fidelity=overlap,
        norm2_delta=delta,
        passed=abs(1 - overlap) <= FIDELITY_TOL and abs(delta) <= NORM_TOL,
    )


def configure() -> None:
    torch.set_num_threads(1)
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    os.environ.update(
        FQ_MPS_AUTO="1",
        FQ_TRITON_MPS_TWO_SITE="1",
        FQ_TRITON_MPS_QR="1",
        FQ_TRITON_MPS_GATE_QR="1",
        FQ_MPS_SVD_STATS="1",
        FQ_MPS_CONTROLLED_EXPANSION="1",
        FQ_MPS_BALANCED_SVD="auto",
        FQ_MPS_STRUCTURAL_RANK="1",
        FQ_MPS_CYCLE_RANK="1",
        FQ_TRITON_MPS_CONTROLLED="1",
        FQ_MPS_SPATIAL_ONE_SITE="1",
    )


@torch.no_grad()
def main() -> None:
    import cuquantum

    case = next(c for c in STRESS if c.name == "qaoa-12-5-8-123")
    gates = trial_gates(case)
    configure()
    refs = references(case, gates)
    print(
        json.dumps(
            dict(
                case=case.name,
                digest=gate_digest(gates),
                count=len(gates),
                torch=torch.__version__,
                cuquantum=cuquantum.__version__,
                gpu=torch.cuda.get_device_name(0),
            )
        ),
        flush=True,
    )
    operands: list[tuple[list[int], torch.Tensor]] = []
    for i, (wires, m) in enumerate(gates, 1):
        operands.append(
            (list(wires), m.cuda(0).reshape([2] * (2 * len(wires))).contiguous())
        )
        circuit = fq.Circuit(case.wires, dtype=torch.complex64, device="cuda:0")
        for targets, matrix in operands:
            dim = 2 ** len(targets)
            circuit.any(*targets, matrix=matrix.reshape(dim, dim), name="prebuilt")
        state = run_mps(
            circuit, max_bond=case.cap, device=torch.device("cuda:0"), cutoff=0.0
        )
        results = {"fq": measure([a[0] for a in state.tensors], refs[i])}
        for driver in ("gesvd", "gesvdj", "gesvdp"):
            _, out = run_cuquantum(case, operands, driver, True)
            results[driver] = measure(out, refs[i])
        print(
            json.dumps(dict(prefix=i, wires=wires, results=results), allow_nan=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
