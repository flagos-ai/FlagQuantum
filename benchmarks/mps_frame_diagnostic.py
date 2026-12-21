"""Separate cuTensorNet MPS accuracy diagnostic for first-layer Schmidt frames."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from benchmarks.mps_forward_parity import (
    DRIVERS,
    comparison_drivers,
    cycle_stop,
    dense,
    gate_digest,
    run_cuquantum,
)
from benchmarks.mps_mutable_forward import GRID, PAIRS, configure, variants
from flagquantum.simulation.mps.native_prefix import schmidt
from flagquantum.simulation.mps.precision_frames import parity_gates

# Keep the failures from the original double-precision protocol visible.
CASES = (
    "random-9-8-7-935",
    "random-10-8-7-935",
    "random-11-8-3-933",
    "random-12-8-5-934",
    *(f"qaoa-12-5-{k}-123" for k in range(5, 9)),
)


def transform(c, g):
    gates = [(w, m.cdouble()) for w, m in g]
    if c.family == "qaoa":
        changed = parity_gates(c.wires, gates)
        if changed is None:
            raise ValueError("Invalid parity preparation")
    elif c.family == "random":
        changed = schmidt(c.wires, gates)
    else:
        raise ValueError("Unsupported frame")
    if not torch.allclose(
        dense(c.wires, changed), dense(c.wires, g), atol=1e-12, rtol=1e-12
    ):
        raise ValueError("Dense preparation mismatch")
    return changed


@torch.no_grad()
def capture(folder):
    configure()
    folder.mkdir()
    for source, c in PAIRS + GRID:
        if c.name not in CASES:
            continue
        for v, g in enumerate(variants(source)):
            changed = transform(c, g)
            ops = [
                (list(w), m.contiguous().cuda().reshape([2] * 2 * len(w)))
                for w, m in changed
            ]
            stop = cycle_stop(c, g)
            original = [
                (list(w), m.cdouble().contiguous().cuda().reshape([2] * 2 * len(w)))
                for w, m in g
            ]
            states = {}
            errors = {}
            for driver in comparison_drivers(stop):
                try:
                    if driver in DRIVERS:
                        _, out = run_cuquantum(c, ops, driver, True, double=True)
                    else:
                        algorithm = driver.removeprefix("cycle_")
                        _, sites = run_cuquantum(
                            replace(c, cap=4),
                            original[:stop],
                            algorithm,
                            True,
                            double=True,
                        )
                        _, out = run_cuquantum(
                            c,
                            original[stop:],
                            algorithm,
                            True,
                            double=True,
                            initial=sites,
                        )
                    states[driver] = [x.cpu() for x in out]
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    errors[driver] = str(exc)
            torch.save(
                dict(
                    case=c.name,
                    v=v,
                    digest=gate_digest(g),
                    changed=changed,
                    stop=stop,
                    states=states,
                    errors=errors,
                ),
                folder / f"{c.name}-{v}.pt",
            )
            print(c.name, v, errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    capture(parser.parse_args().folder)
