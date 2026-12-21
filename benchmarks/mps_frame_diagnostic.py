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
from flagquantum.simulation.mps.precision_frames import parity_gates

# Keep the failures from the original double-precision protocol visible.
CASES = (
    "random-9-8-7-935",
    "random-10-8-7-935",
    "random-11-8-3-933",
    "random-12-8-5-934",
    *(f"qaoa-12-5-{k}-123" for k in range(5, 9)),
)


def schmidt(n, gates):
    """Change first-layer local frames on a zero-input disjoint matching."""
    if [w for w, _ in gates[:n]] != [(j,) for j in range(n)]:
        raise ValueError("Expected ordered preparation")
    result = list(gates)
    frames = {}
    stop = n
    for w, m in gates[n:]:
        if len(w) == 1:
            break
        a, b = w
        if a == b or a in frames or b in frames:
            raise ValueError("Expected disjoint pairs")
        # Those sites are still product states. The first column alone is
        # occupied. Use Schmidt weights in that column and complete a
        # scaled unitary on the unoccupied columns.
        state = m @ torch.kron(gates[a][1][:, 0], gates[b][1][:, 0])
        u, s, vh = torch.linalg.svd(state.reshape(2, 2))
        frames[a], frames[b] = u, vh.T
        for q in w:
            result[q] = ((q,), torch.eye(2, dtype=m.dtype))
        op = torch.eye(4, dtype=m.dtype) * torch.linalg.vector_norm(s)
        op[0, 0] = op[3, 3] = s[0]
        op[0, 3] = -s[1]
        op[3, 0] = s[1]
        result[stop] = (w, op)
        stop += 1
    for j in range(stop, len(gates)):
        if not frames:
            break
        w, m = gates[j]
        if len(w) != 1:
            raise ValueError("Missing local frame restoration")
        if w[0] in frames:
            result[j] = (w, m @ frames.pop(w[0]))
    if frames or stop == n:
        raise ValueError("Incomplete matching")
    return result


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
