"""Freeze per-circuit site placement using forward and reverse calibration blocks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch

from benchmarks.mps_forward_parity import gates_for
from benchmarks.mps_forward_routing import (
    _MODES,
    _OPTIONAL_MODES,
    Row,
    _fingerprint,
    _identity,
    _index,
    _matching_modes,
    _validate,
)
from benchmarks.mps_sharded_forward import CASES, make_circuit, plan_sites, routed
from flagquantum.simulation.mps.forward_plan import cap_may_bind

LEVELS = (0.35, 0.5, 0.7, 0.8)
SWEEP = LEVELS + LEVELS[::-1]


def choose_floor(samples: list[list[float]], layouts: list) -> float:
    """Require consistent wins in both orders, ignoring identical assignments."""
    if (
        len(samples) != len(SWEEP)
        or len(layouts) != len(LEVELS)
        or any(
            len(block) < 5
            or len(block) != len(samples[0])
            or any(type(t) not in (int, float) or not 0 < t < math.inf for t in block)
            for block in samples
        )
    ):
        raise ValueError("Invalid placement timings")
    times = list(map(median, samples))
    scores = [
        (max(times[i] / times[0], times[-1 - i] / times[-1]), level)
        for i, level in enumerate(LEVELS)
        if layouts[i] != layouts[0]
    ]
    ratio, floor = min(scores, default=(1.0, LEVELS[0]))
    return floor if ratio <= 0.95 else LEVELS[0]


def _select(name: str, samples: list, world: int, modes: Row) -> float:
    case = CASES[name]
    gates = gates_for(case)
    if any(len(w) == 2 and abs(w[0] - w[1]) != 1 for w, _ in gates):
        source = make_circuit(case, gates, torch.device("cpu"))
        centered = cap_may_bind(source.to_ir(), (1,) * (case.wires - 1), case.cap)
        gates = routed(gates, centered=centered)
    layouts = [
        plan_sites(
            CASES[name],
            gates,
            world,
            cost_floor=floor,
            stagger_cuts=modes.get("stagger_cuts", False),
        )
        for floor in LEVELS
    ]
    return choose_floor(samples, layouts)


def validate_block(row: Row, name: str, base: Row, plan: Row, floor: float) -> None:
    modes = dict(plan["modes"], cost_floor=floor)
    if _identity(row) != plan["identities"] or not _matching_modes(row, modes):
        raise ValueError("Changed ranks, order or forward configuration")
    _validate(row, name, len(plan["identities"]), dict(base, cost_floor=floor), False)


def compile_placement(groups: list[Row]) -> Row:
    if not groups:
        raise ValueError("Empty calibration")
    first = groups[0]
    world = first["world_size"]
    modes = {k: first[k] for k in _MODES}
    modes.update({k: True for k in _OPTIONAL_MODES if first.get(k, False)})
    if modes["placement"] != "factorization" or modes["cost_floor"] != LEVELS[0]:
        raise ValueError("Expected weighted calibration starting at 0.35")
    plan = dict(
        version=1,
        levels=list(LEVELS),
        modes=modes,
        identities=_identity(first),
        choices={},
    )
    for name, group in _index(groups, world).items():
        series = group["series"]
        if len(series) != len(SWEEP) or group != dict(series[-1], series=series):
            raise ValueError("Incomplete or inconsistent calibration")
        for row, floor in zip(series, SWEEP, strict=True):
            validate_block(row, name, series[0], plan, floor)
        samples = [row["samples_ms"] for row in series]
        plan["choices"][name] = dict(
            fingerprint=_fingerprint(name),
            samples=samples,
            floor=_select(name, samples, world, modes),
        )
    return plan


def replay_floors(plan: Row, identities: list[Row], modes: Row) -> dict[str, float]:
    if (
        plan["version"] != 1
        or plan["levels"] != list(LEVELS)
        or not plan["choices"]
        or plan["identities"] != identities
        or plan["modes"] != modes
        or modes["cost_floor"] != LEVELS[0]
        or modes["placement"] != "factorization"
    ):
        raise ValueError("Placement plan does not match this run")
    floors = {}
    for name, entry in plan["choices"].items():
        if name not in CASES or entry["fingerprint"] != _fingerprint(name):
            raise ValueError("Changed circuit")
        floor = _select(name, entry["samples"], len(identities), modes)
        if floor != entry["floor"]:
            raise ValueError("Invalid placement decision")
        floors[name] = floor
    return floors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = compile_placement(json.loads(args.report.read_bytes()))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(plan, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
