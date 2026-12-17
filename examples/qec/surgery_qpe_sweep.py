"""Compare fixed-schedule noise interventions on a phase estimation circuit."""

from __future__ import annotations

import argparse
import json
from math import hypot
from pathlib import Path
from typing import Any

import torch

from examples.qec.surgery_benchmark import _cases, _links
from flagquantum.qec._surgery.execution.runtime import _run
from flagquantum.qec._surgery.planning.transport import _Hardware
from flagquantum.simulation.unitary import get_unitary

_MODES = (
    "baseline",
    "ideal_injection",
    "ideal_transport",
    "ideal_feedback",
    "ideal_factory_output",
)
_Row = dict[str, Any]


def _trial(distance: int, mode: str, shots: int, noise: float) -> _Row:
    larger = {"factory_d5": 5, "factory_d7": 7}
    fd = larger.get(mode, distance)
    if mode in larger and fd <= distance:
        raise ValueError("factory upgrade requires a larger code distance")
    if shots < 2:
        raise ValueError("at least two shots required for uncertainty estimates")
    _, source, expected = next(
        case for case in _cases() if case[0] == "phase_estimation"
    )
    target = get_unitary(source.to_ir(), dtype=torch.complex128, device="cpu")[:, 0]
    if abs(target[int(expected, 2)].abs().item() - 1) > 1e-10:
        raise RuntimeError("unexpected phase estimation target")
    hardware = _Hardware(
        full_pymatching=True,
        feedback_cycles=2,
        swap_error=0.0 if mode == "ideal_transport" else noise,
        links=frozenset(_links(3)),
        ideal_injection=mode == "ideal_injection",
        ideal_feedback=mode == "ideal_feedback",
        ideal_factory_output=mode == "ideal_factory_output",
    )
    seed = 100000 * distance + 10000 * (_MODES + tuple(larger)).index(mode) + 932
    return dict(
        mode=mode,
        expected=expected,
        **_run(
            source, distance, noise, shots, seed, hardware=hardware, factory_distance=fd
        ),
    )


def _contrast(reference: _Row, variant: _Row) -> _Row:
    """Independent Monte Carlo difference, in probability units."""
    delta = variant["mean_state_fidelity"] - reference["mean_state_fidelity"]
    se = hypot(reference["standard_error"], variant["standard_error"])
    return dict(
        reference_distance=reference["distance"],
        distance=variant["distance"],
        mode=variant["mode"],
        gain=delta,
        standard_error=se,
        approximate_95_interval=[delta - 1.96 * se, delta + 1.96 * se],
    )


def _summarize(rows: list[_Row]) -> _Row:
    baselines = {row["distance"]: row for row in rows if row["mode"] == "baseline"}
    distances = sorted(baselines)
    return dict(
        trials=rows,
        distance_gains=[
            _contrast(baselines[a], baselines[b])
            for a, b in zip(distances, distances[1:], strict=False)
        ],
        noise_ablations=[
            _contrast(baselines[row["distance"]], row)
            for row in rows
            if row["mode"] in _MODES[1:]
        ],
        factory_upgrades=[
            _contrast(baselines[row["distance"]], row)
            for row in rows
            if row["mode"].startswith("factory_d")
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--distance", type=int, choices=(3, 5, 7))
    parser.add_argument(
        "--larger-factories",
        action="store_true",
        help="Also increase only the factory code distance",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    distances = (args.distance,) if args.distance else (3, 5, 7)
    rows = []
    for d in distances:
        upgrades = tuple(
            f"factory_d{fd}" for fd in (5, 7) if fd > d and args.larger_factories
        )
        for mode in _MODES + upgrades:
            result = _trial(d, mode, args.shots, args.noise)
            rows.append(result)
            print(d, mode, result["mean_state_fidelity"], flush=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(_summarize(rows), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
