"""Resident MPS parameter sweeps with frozen gates and rotating execution order."""

from __future__ import annotations

import argparse
import os
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

import torch

import flagquantum as fq
from benchmarks.mps_forward_parity import gate_digest, stamp
from benchmarks.mps_frozen_inputs import update_cases
from benchmarks.mps_mutable_forward import drivers_for, network, update
from benchmarks.mps_prefix_audit import configure
from flagquantum.simulation.mps.native_prefix import NativePrefixGraph

POLICIES = ("before", "after", "select")


def schedule(profile, index, visit):
    """One warmup followed by whole rotations of all methods per input."""
    names = POLICIES
    if profile == "direct":
        names += drivers_for(True)
    elif profile == "probe":
        names += ("backoff",)
    elif profile == "retention":
        names = ("standard", "retained")
    elif profile != "training":
        raise ValueError("Unknown update profile")
    shift = (index + visit) % len(names)
    return names[shift:] + names[:shift]


def visit_count(profile):
    rotations = {"direct": 1, "training": 3, "probe": 2, "retention": 4}
    return 1 + len(schedule(profile, 0, 0)) * rotations[profile]


class _SelectiveGraph(NativePrefixGraph):
    """Experimental threshold with a known false negative on input 52110."""

    _refinement_limits = (2.5e-7, 2.5e-6)


def _plan(circuit, cap, library, key, profile):
    graph = _SelectiveGraph if key == "select" else NativePrefixGraph
    return graph(
        circuit,
        cap,
        library=library,
        retry_invalid=True,
        sweep_peak=True,
        fuse_layout=True,
        refine_screened=key != "before",
        retain_backoff_hint=key == "retained",
        screen_tails=True,
        preview_suffix=True,
        early_check=True,
        routed=True,
        retry_interval=1 if profile == "probe" and key != "backoff" else 11,
        overlap_probe=True,
        parallel_retry=True,
        group_bonds=True,
        shared_jacobi=True,
        parallel_compile=True,
    )


def _prepare(case, gates):
    circuit = fq.Circuit(case.wires, device=torch.device("cuda:0"), dtype=torch.complex128)
    operands = []
    for wires, matrix in gates:
        op = matrix.cdouble().cuda().contiguous()
        operands.append((wires, op.reshape([2] * (2 * len(wires)))))
        circuit.any(*wires, matrix=op.clone(), name="prebuilt")
    return circuit, operands, gate_digest(gates)


def _graph(plan, circuit):
    start = stamp()
    state, report = plan(circuit)
    elapsed = stamp() - start
    records = [
        (r.bond, r.kept_rank, r.original_rank, r.source, r.discarded_weight)
        for r in state.truncation_records
    ]
    return (
        elapsed,
        [x[0].cpu() for x in state.tensors],
        dict(**vars(report), refined=plan.refinement_report),
        plan.native_report,
        records,
    )


def _retention(plan, circuit):
    prior = (plan._hint, plan._retained, plan._remaining)
    result = _graph(plan, circuit)
    current = (plan._hint, plan._retained, plan._remaining)
    return (*result, prior, current)


def _driver(net, operands):
    start = stamp()
    sites = update(*net, operands)
    elapsed = stamp() - start
    return elapsed, [
        x.reshape(1 if i == 0 else x.shape[0], 2, -1).cpu()
        for i, x in enumerate(sites)
    ]


@torch.no_grad()
def capture(folder: Path, library: Path, profile: str, *, check=lambda: None):
    configure()
    os.environ.update(FQ_MPS_PRODUCT_SWAP_RANK="1", FQ_TRITON_MPS_JACOBI_DOUBLE="1")
    names = schedule(profile, 0, 0)
    visits = visit_count(profile)
    folder.mkdir()
    inputs = update_cases(calibration=profile == "training")
    for case, group in groupby(inputs, key=lambda item: item[1]):
        with ExitStack() as stack:
            cache = {seed: _prepare(case, g) for seed, _, g in group}
            first, ops, _ = next(iter(cache.values()))
            plans = {
                k: _plan(first, case.cap, library, k, profile)
                for k in names
                if k not in drivers_for(True)
            }
            nets = {
                k: network(stack, case, k, ops) for k in names if k not in plans
            }
            for j in range(visits):
                check()
                for i, (seed, (circuit, operands, digest)) in enumerate(cache.items()):
                    out = {}
                    for k in schedule(profile, i, j):
                        if profile == "retention":
                            out[k] = _retention(plans[k], circuit)
                            continue
                        out[k] = (
                            _graph(plans[k], circuit)
                            if k in plans
                            else _driver(nets[k], operands)
                        )
                    torch.save((case.name, digest, out), folder / f"{seed}-{j}.pt")
                check()
                print(case.name, j, flush=True)
            del plans, nets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument(
        "--profile", choices=["direct", "training", "probe", "retention"],
        default="direct",
    )
    args = parser.parse_args()
    capture(args.folder, args.library, args.profile)
