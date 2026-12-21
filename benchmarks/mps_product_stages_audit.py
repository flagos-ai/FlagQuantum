"""Compare alternate NetworkState decompositions to the original capped reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from benchmarks.mps_forward_parity import (
    DRIVERS,
    FIDELITY_TOL,
    NORM_TOL,
    dense,
    gate_digest,
)
from benchmarks.mps_layer_parity import reference as high_precision
from benchmarks.mps_mutable_forward import PAIRS, variants
from benchmarks.mps_product_stages import plan
from benchmarks.mps_ring_audit import metric
from benchmarks.mps_small_bonds_audit import require


def check_input(c, v, g, d):
    require(
        d["name"] == c.name and d["v"] == v and d["digest"] == gate_digest(g),
        "input identity",
    )
    changed = d["changed"]
    require(
        [w for w, m in changed] == [w for w, m in g]
        and all(
            m.dtype == torch.complex128
            and m.shape == x.shape
            and torch.isfinite(m).all().item()
            for (_, m), (_, x) in zip(changed, g, strict=True)
        ),
        "preparation",
    )
    ideal = dense(c.wires, g)
    delta = 0.0
    for mode, inputs in (
        ("original", [(w, m.cdouble()) for w, m in g]),
        ("schmidt", changed),
    ):
        expanded, stages = plan(c.wires, c.cap, inputs)
        require(stages == d["plans"][mode], "stages")
        for seq in (expanded, inputs):
            err = float((ideal - dense(c.wires, seq)).abs().max())
            require(err < 2e-12, "dense parity")
            delta = max(delta, err)
    return ideal, delta


def audit(folder, reference=None):
    rows = []
    expected = {
        mode + "_" + solver
        for mode in ("original", "schmidt", "floor")
        for solver in DRIVERS
    }
    for s, c in PAIRS:
        inputs = variants(s)
        ref = reference(c, inputs[0]) if reference else high_precision(c, inputs[0])[0]
        require(ref is not None, "unresolved reference")
        for v, g in enumerate(inputs):
            target = [x.conj_physical() for x in ref] if v else ref
            d = torch.load(
                folder / f"{c.name}-{v}.pt", map_location="cpu", weights_only=True
            )
            ideal, delta = check_input(c, v, g, d)
            errors = d["errors"]
            states = d["outputs"]
            require(
                set(states) | set(errors) == expected
                and set(states).isdisjoint(errors),
                "driver coverage",
            )
            scores = {
                k: metric(c, x, target, ideal, dtype=torch.complex128)
                for k, x in states.items()
            }
            passed = [
                k
                for k, r in scores.items()
                if abs(r["capped"] - 1) <= FIDELITY_TOL and r["norm_delta"] <= NORM_TOL
            ]
            rows.append(
                dict(
                    case=c.name,
                    variant=v,
                    dense_delta=delta,
                    plans=d["plans"],
                    scores=scores,
                    passed=passed,
                    errors=errors,
                )
            )
    return dict(rows=rows, release_gate_allowed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    print(json.dumps(audit(parser.parse_args().folder), allow_nan=False))
