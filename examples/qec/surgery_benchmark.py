"""Reproducible small-algorithm benchmarks through the packaged surgery SDK."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

import flagquantum as fq
from flagquantum.experimental.qec import run_surgery
from flagquantum.simulation.unitary import get_unitary


def _controlled_s(c: fq.Circuit, a: int, b: int, *, inverse: bool = False) -> None:
    phase, undo = (c.tdg, c.t) if inverse else (c.t, c.tdg)
    phase(a)
    phase(b)
    c.cx(a, b)
    undo(b)
    c.cx(a, b)


def _cases() -> list[tuple[str, fq.Circuit, str]]:
    # Bernstein-Vazirani with secret 101, restoring the oracle ancilla.
    bv = fq.Circuit(4).x(3).h(3).h(0).h(1).h(2).cx(0, 3).cx(2, 3)
    bv.h(0).h(1).h(2).h(3).x(3)
    # Two-bit Grover search marking 11, followed by one diffusion step.
    grover = fq.Circuit(2).h(0).h(1).cz(0, 1)
    grover.h(0).h(1).x(0).x(1).cz(0, 1).x(0).x(1).h(0).h(1)
    # Estimate phase 1/4 of S on |1>. Undo the bit reversal before IQFT.
    qpe = fq.Circuit(3).x(2).h(0).h(1).cz(0, 2)
    _controlled_s(qpe, 1, 2)
    qpe.cx(0, 1).cx(1, 0).cx(0, 1).h(1)
    _controlled_s(qpe, 0, 1, inverse=True)
    qpe.h(0)
    return [
        ("bernstein_vazirani", bv, "1010"),
        ("grover", grover, "11"),
        ("phase_estimation", qpe, "011"),
    ]


def _links(width: int) -> tuple[tuple[tuple[int, int], tuple[int, int]], ...]:
    """Use a rectangular mesh with one unavailable transfer link."""
    return tuple(
        ((x, y), (x + dx, y + dy))
        for x in range(2 * width + 1)
        for y in range(3)
        for dx, dy in ((0, 1), (1, 0))
        if x + dx <= 2 * width and y + dy < 3 and (x, y, dx, dy) != (2, 1, 1, 0)
    )


def _benchmark(shots: int, noise: float, syndrome_bytes: int) -> list[dict[str, Any]]:
    rows = []
    for i, (name, c, expected) in enumerate(_cases()):
        source = c.to_ir()
        target = get_unitary(source, dtype=torch.complex128, device="cpu")[:, 0]
        if abs(target[int(expected, 2)].abs().item() - 1) > 1e-10:
            raise RuntimeError(f"wrong ideal answer for {name}")
        options = dict(
            distance=3,
            window=9,
            commit=3,
            feedback_cycles=2,
            tile_links=_links(source.n_wires),
            syndrome_bytes=syndrome_bytes,
            seed=930 + i,
        )
        clean = run_surgery(source, noise=0, shots=16, **options)
        if abs(clean["mean_state_fidelity"] - 1) > 1e-10:
            raise RuntimeError(f"wrong zero-noise output for {name}")
        result = run_surgery(source, noise=noise, shots=shots, **options)
        rows.append(
            dict(
                algorithm=name,
                expected=expected,
                clean_fidelity=clean["mean_state_fidelity"],
                **result,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--syndrome-bytes", type=int, default=524288)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(
        _benchmark(args.shots, args.noise, args.syndrome_bytes),
        indent=2,
        allow_nan=False,
    )
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(data + "\n")
    else:
        print(data)


if __name__ == "__main__":
    main()
