"""Check alternate cuTensorNet preparations without altering fixed-input scores."""

import argparse
import json
from pathlib import Path

import torch

from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    comparison_drivers,
    cycle_stop,
    dense,
    gate_digest,
)
from benchmarks.mps_frame_diagnostic import CASES
from benchmarks.mps_mutable_forward import GRID, PAIRS, variants
from benchmarks.mps_ring_audit import metric
from benchmarks.mps_small_bonds_audit import require


def audit(folder, reference=None):
    from benchmarks.mps_balanced_reference import checked_sites
    from benchmarks.mps_layer_parity import reference as random_ref

    rows = []
    for source, c in PAIRS + GRID:
        if c.name not in CASES:
            continue
        inputs = variants(source)
        if reference is not None:
            ref = reference(c, inputs[0])
        elif (source, c) in PAIRS:
            ref = random_ref(c, inputs[0])[0]
        else:
            ref = checked_sites(c, inputs[0])
        require(ref is not None, "independent reference")
        for v, g in enumerate(inputs):
            target = [x.conj_physical() for x in ref] if v else ref
            data = torch.load(
                folder / f"{c.name}-{v}.pt", map_location="cpu", weights_only=True
            )
            stop = cycle_stop(c, g)
            require(
                data["case"] == c.name
                and data["v"] == v
                and data["digest"] == gate_digest(g)
                and data["stop"] == stop,
                "frame identity",
            )
            expected = set(comparison_drivers(stop))
            states = data["states"]
            errors = data["errors"]
            require(
                set(states) | set(errors) == expected
                and not set(states).intersection(errors),
                "frame coverage",
            )
            changed = data["changed"]
            wires = [w for w, _ in g]
            if c.family == "qaoa":
                wires.extend((i,) for i in range(c.wires))
            require(
                [w for w, _ in changed] == wires
                and all(m.dtype == torch.complex128 for _, m in changed),
                "frame topology",
            )
            ideal = dense(c.wires, g)
            delta = float((ideal - dense(c.wires, changed)).abs().max())
            require(delta <= 2e-12, "dense frame")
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
                    stop=stop,
                    scores=scores,
                    passed=passed,
                    errors=errors,
                )
            )
    require(len(rows) == 2 * len(CASES), "frame cases")
    return dict(rows=rows, release_gate_allowed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    print(json.dumps(audit(parser.parse_args().folder), allow_nan=False))
