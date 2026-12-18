"""Scan finite-distance Bell parity rates and bracket pairwise crossings."""

from __future__ import annotations

import argparse
import json
from typing import Any

from examples.qec.surgery_distance import _bell, _decode


def _bracket(points: list[dict[str, Any]]) -> dict[str, object]:
    """Require disjoint marginal intervals on both sides of a reversal."""
    lower = None
    brackets = []
    for point in points:
        small, large = point["intervals"]
        if large[1] < small[0]:
            lower = point["noise"]
        elif small[1] < large[0] and lower is not None:
            brackets.append([lower, point["noise"]])
            lower = None
    return dict(brackets=brackets, points=points)


def _scan(
    distances: list[int], noise: list[float], shots: int, seed: int
) -> dict[str, Any]:
    import stim

    if (
        len(distances) < 2
        or distances != sorted(set(distances))
        or any(d < 3 or d % 2 == 0 for d in distances)
    ):
        raise ValueError("choose increasing odd distances starting at three or higher")
    if (
        len(noise) < 2
        or noise != sorted(set(noise))
        or any(not 0 < p < 0.5 for p in noise)
    ):
        raise ValueError("choose increasing noise values in (0, 0.5)")
    if shots < 1 or not 0 <= seed <= 2**64 - 2 * len(distances) * len(noise):
        raise ValueError("require positive shots and valid unsigned 64-bit seeds")
    rows = []
    index = {}
    for p in noise:
        for d in distances:
            for basis in "XZ":
                result = _decode(_bell(d, basis, p), shots, seed + len(rows))
                rows.append(dict(distance=d, observable=basis * 2, noise=p, **result))
                index[p, d, basis] = result["wilson95"]
    pairs = []
    for basis in "XZ":
        for a, b in zip(distances, distances[1:], strict=False):
            points = [
                dict(noise=p, intervals=[index[p, a, basis], index[p, b, basis]])
                for p in noise
            ]
            pairs.append(
                dict(observable=basis * 2, distances=[a, b], **_bracket(points))
            )
    return dict(
        stim=stim.__version__,
        decoder="sparse_blossom",
        rows=rows,
        pairs=pairs,
        scope="Finite-size crossing brackets using disjoint marginal Wilson intervals. No simultaneous coverage or asymptotic threshold inference.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument(
        "--noise",
        type=float,
        nargs="+",
        default=[0.002, 0.004, 0.005, 0.006, 0.007, 0.008, 0.01, 0.012],
    )
    parser.add_argument("--shots", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1200)
    args = parser.parse_args()
    print(
        json.dumps(
            _scan(args.distances, args.noise, args.shots, args.seed),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
