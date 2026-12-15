"""Finite-size circuit noise sweep for both CSS readout bases."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

from flagquantum.qec.execution.circuit_pauli import CircuitPauli, run_circuit_pauli


def wilson(errors: int, shots: int) -> tuple[float, float]:
    """Pointwise 95 percent score interval for a binomial proportion."""
    z = 1.959963984540054
    p = errors / shots
    scale = 1 + z**2 / shots
    center = (p + z**2 / (2 * shots)) / scale
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * shots)) / shots) / scale
    return (
        0.0 if errors == 0 else center - half,
        1.0 if errors == shots else center + half,
    )


def summarize(study: dict[str, Any], basis: str) -> dict[str, Any]:
    row = study["bases"][basis]
    higher = row["higher_order"]
    n = study["shots_per_basis"]
    correlated = row["correlated"]
    lo, hi = wilson(correlated["errors"], n)
    lower, upper = wilson(higher["errors"], n)
    return dict(
        distance=study["distance"],
        rounds=study["rounds"],
        basis=basis,
        seed=row["seed"],
        shots=n,
        **study["noise"],
        sha256=row["sha256"],
        independent_errors=row["independent_errors"],
        pair_errors=row["joint_errors"],
        pair_fallbacks=row["fallbacks"]["joint_to_separate"],
        **higher,
        fallback_rate=higher["remaining_fallbacks"] / n,
        lower95=lower,
        upper95=upper,
        **{"joint_" + k: v for k, v in correlated.items()},
        joint_lower95=lo,
        joint_upper95=hi,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=170000)
    parser.add_argument("--rounds", type=int, choices=(2, 3), required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with args.output.open("w", newline="") as f:
        for i, multiplier in enumerate((1, 2, 3, 4, 6)):
            noise = CircuitPauli(
                single=0.001 * multiplier,
                cx=0.003 * multiplier,
                reset=0.001 * multiplier,
                readout=0.005 * multiplier,
            )
            for j, distance in enumerate((3, 5, 7)):
                seed = args.seed + 2 * ((args.rounds - 2) * 15 + i * 3 + j)
                study = run_circuit_pauli(
                    distance=distance,
                    rounds=args.rounds,
                    shots=args.shots,
                    seed=seed,
                    noise=noise,
                )
                for basis in ("z", "x"):
                    row = summarize(study, basis)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
