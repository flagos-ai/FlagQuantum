"""Accuracy-only cuTensorNet MPS trials with explicit short-range routing."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from benchmarks.mps_forward_parity import DRIVERS, dense, gate_digest, run_cuquantum
from benchmarks.mps_frame_diagnostic import transform
from benchmarks.mps_mutable_forward import PAIRS, configure, variants
from flagquantum.simulation.mps.controlled import product_swap_rank


def plan(n, cap, gates):
    """Emit explicitly routed gates up to the first split that may need cap.

    The bond bounds include a leading and trailing unit environment.
    The two-site rank is bounded by both matrix dimensions. A CX is
    the sum of two product operators, so it can at most double the
    incoming bond. The same bound holds for an arbitrary operator
    on two untouched product sites by Schmidt rank of its output.
    """
    free = set(range(n))
    bonds = [1] * (n + 1)
    cx = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    swap = torch.eye(4, dtype=torch.complex128)[[0, 2, 1, 3]]
    expanded = []
    stages = []
    limit = 1

    def emit(i, op):
        nonlocal limit
        rank = min(cap, 2 * bonds[i], 2 * bonds[i + 2])
        if op is None:
            rank = product_swap_rank(free, i, *bonds[i : i + 3], rank)
            op = swap
        else:
            if (
                (i in free and i + 1 in free)
                or torch.equal(op, cx)
                or torch.equal(op, swap @ cx @ swap)
            ):
                rank = min(rank, 2 * bonds[i + 1])
            free.difference_update((i, i + 1))
        if rank > limit:
            if expanded and limit > 1:
                stages.append((len(expanded), limit))
            limit = rank
        bonds[i + 1] = rank
        expanded.append(((i, i + 1), op))

    for j, (w, m) in enumerate(gates):
        if limit == cap:
            expanded.extend(gates[j:])
            break
        if len(w) == 1:
            expanded.append((w, m))
            continue
        lo, hi = sorted(w)
        mid = (lo + hi) // 2
        route = (*range(lo, mid), *range(hi - 1, mid, -1))
        for i in route:
            emit(i, None)
        emit(mid, m if w[0] == lo else swap @ m @ swap)
        for i in reversed(route):
            emit(i, None)
    stages.append((len(expanded), limit))
    return expanded, stages


def solve(c, g, stages, driver, cutoff=None):
    ops = [(list(w), m.contiguous().cuda().reshape([2] * 2 * len(w))) for w, m in g]
    sites = None
    start = 0
    for end, cap in stages:
        _, sites = run_cuquantum(
            replace(c, cap=cap),
            ops[start:end],
            driver,
            True,
            initial=sites,
            double=True,
            abs_cutoff=cutoff,
        )
        start = end
    return [x.cpu() for x in sites]


@torch.no_grad()
def capture(folder, cases=PAIRS):
    from cuquantum.bindings.cutensornet import cuTensorNetError

    configure()
    folder.mkdir()
    for s, c in cases:
        for v, g in enumerate(variants(s)):
            raw = [(w, m.cdouble()) for w, m in g]
            changed = transform(c, g)
            outputs = {}
            errors = {}
            plans = {}
            for mode, inputs in (("original", raw), ("schmidt", changed)):
                expanded, stages = plan(c.wires, c.cap, inputs)
                if not torch.allclose(
                    dense(c.wires, expanded), dense(c.wires, g), atol=1e-12, rtol=1e-12
                ):
                    raise ValueError("Expanded routing mismatch")
                plans[mode] = stages
                for driver in DRIVERS:
                    k = mode + "_" + driver
                    try:
                        outputs[k] = solve(c, expanded, stages, driver)
                    except (
                        ValueError,
                        RuntimeError,
                        ArithmeticError,
                        cuTensorNetError,
                    ) as exc:
                        errors[k] = str(exc)
            # This nonzero cutoff is a distinct diagnostic, never a zero-cutoff result.
            for driver in DRIVERS:
                k = "floor_" + driver
                try:
                    outputs[k] = solve(c, raw, [(len(raw), c.cap)], driver, 1e-14)
                except (
                    ValueError,
                    RuntimeError,
                    ArithmeticError,
                    cuTensorNetError,
                ) as exc:
                    errors[k] = str(exc)
            torch.save(
                dict(
                    name=c.name,
                    v=v,
                    digest=gate_digest(g),
                    changed=changed,
                    plans=plans,
                    outputs=outputs,
                    errors=errors,
                ),
                folder / f"{c.name}-{v}.pt",
            )
            print(c.name, v, plans, errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    capture(parser.parse_args().folder)
