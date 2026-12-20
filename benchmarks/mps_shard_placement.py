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
Placement = tuple[float, int]
_EDGES = (3, 5, 7)


def placement_sweep(edges: bool) -> tuple[Placement, ...]:
    """In edge trials the fixed width replaces the weighted cut calculation."""
    levels = tuple((floor, 0) for floor in LEVELS)
    if edges:
        levels += tuple((LEVELS[0], width) for width in _EDGES)
    return levels + levels[::-1]


def choose_floor(samples: list[list[float]], layouts: list) -> float:
    return LEVELS[_winner(samples, layouts, len(LEVELS))]


def _winner(samples: list[list[float]], layouts: list, count: int) -> int:
    """Require consistent wins in both orders, ignoring identical assignments."""
    if (
        len(samples) != 2 * count
        or len(layouts) != count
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
        (max(times[i] / times[0], times[-1 - i] / times[-1]), i)
        for i in range(count)
        if layouts[i] != layouts[0]
    ]
    ratio, index = min(scores, default=(1.0, 0))
    return index if ratio <= 0.95 else 0


def _select(name: str, samples: list, world: int, modes: Row) -> float:
    return _select_placement(name, samples, world, modes, False)[0]


def _select_placement(
    name: str, samples: list, world: int, modes: Row, edges: bool
) -> Placement:
    case = CASES[name]
    gates = gates_for(case)
    if any(len(w) == 2 and abs(w[0] - w[1]) != 1 for w, _ in gates):
        source = make_circuit(case, gates, torch.device("cpu"))
        centered = cap_may_bind(source.to_ir(), (1,) * (case.wires - 1), case.cap)
        gates = routed(gates, centered=centered)
    sweep = placement_sweep(edges)
    levels = sweep[: len(sweep) // 2]
    layouts = [
        plan_sites(
            CASES[name],
            gates,
            world,
            cost_floor=floor,
            edge_sites=edge,
            stagger_cuts=modes.get("stagger_cuts", False),
            saturated_cuts=modes.get("saturated_cuts", False),
            outward_splits=modes.get("outward_splits", False),
        )
        for floor, edge in levels
    ]
    return levels[_winner(samples, layouts, len(levels))]


def validate_block(
    row: Row, name: str, base: Row, plan: Row, floor: float, edge: int = 0
) -> None:
    modes = dict(plan["modes"], cost_floor=floor)
    if (
        row.get("edge_sites", 0) != edge
        or _identity(row) != plan["identities"]
        or not _matching_modes(row, modes)
    ):
        raise ValueError("Changed ranks, order or forward configuration")
    _validate(
        row,
        name,
        len(plan["identities"]),
        dict(base, cost_floor=floor, edge_sites=edge),
        False,
    )


def compile_placement(groups: list[Row]) -> Row:
    if not groups:
        raise ValueError("Empty calibration")
    first = groups[0]
    world = first["world_size"]
    modes = {k: first[k] for k in _MODES}
    modes.update({k: True for k in _OPTIONAL_MODES if first.get(k, False)})
    if modes["placement"] != "factorization" or modes["cost_floor"] != LEVELS[0]:
        raise ValueError("Expected weighted calibration starting at 0.35")
    edges = len(first["series"]) != len(SWEEP)
    sweep = placement_sweep(edges)
    plan = dict(
        version=2 if edges else 1,
        levels=list(LEVELS),
        modes=modes,
        identities=_identity(first),
        choices={},
    )
    if edges:
        plan["edge_widths"] = list(_EDGES)
    for name, group in _index(groups, world).items():
        series = group["series"]
        if len(series) != len(sweep) or group != dict(series[-1], series=series):
            raise ValueError("Incomplete or inconsistent calibration")
        for row, (floor, edge) in zip(series, sweep, strict=True):
            validate_block(row, name, series[0], plan, floor, edge)
        samples = [row["samples_ms"] for row in series]
        floor, edge = _select_placement(name, samples, world, modes, edges)
        plan["choices"][name] = dict(
            fingerprint=_fingerprint(name),
            samples=samples,
            floor=floor,
        )
        if edges:
            plan["choices"][name]["edge_sites"] = edge
    return plan


def replay_floors(plan: Row, identities: list[Row], modes: Row) -> dict[str, float]:
    if plan["version"] != 1:
        raise ValueError("End shard plans require replay_placements")
    return {
        name: pair[0]
        for name, pair in replay_placements(plan, identities, modes).items()
    }


def replay_placements(
    plan: Row, identities: list[Row], modes: Row
) -> dict[str, Placement]:
    edges = plan["version"] == 2
    if (
        type(plan["version"]) is not int
        or plan["version"] not in (1, 2)
        or (
            edges
            and (
                plan.get("edge_widths") != list(_EDGES) or not modes.get("stagger_cuts")
            )
        )
        or plan["levels"] != list(LEVELS)
        or not plan["choices"]
        or plan["identities"] != identities
        or plan["modes"] != modes
        or modes["cost_floor"] != LEVELS[0]
        or modes["placement"] != "factorization"
    ):
        raise ValueError("Placement plan does not match this run")
    placements = {}
    for name, entry in plan["choices"].items():
        if name not in CASES or entry["fingerprint"] != _fingerprint(name):
            raise ValueError("Changed circuit")
        floor, edge = _select_placement(
            name, entry["samples"], len(identities), modes, edges
        )
        recorded = entry["edge_sites"] if edges else entry.get("edge_sites", 0)
        if type(recorded) is not int or recorded != edge or floor != entry["floor"]:
            raise ValueError("Invalid placement decision")
        placements[name] = (floor, edge)
    return placements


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
