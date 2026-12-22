"""Freeze per-circuit site placement using forward and reverse calibration blocks."""

from __future__ import annotations

import argparse
import hashlib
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
from benchmarks.mps_frozen_inputs import sharded_gates
from benchmarks.mps_sharded_forward import (
    CASES,
    _check_shard_replays,
    exact_cx_widths,
    make_circuit,
    plan_sites,
    routed,
)
from flagquantum.simulation.mps.forward_plan import cap_may_bind

LEVELS = (0.35, 0.5, 0.7, 0.8)
SWEEP = LEVELS + LEVELS[::-1]
Placement = tuple[float, int]
_EDGES = (3, 5, 7)
_EXACT_EDGES = (8, 16, 24)


def placement_sweep(edges: bool, *, exact: bool = False) -> tuple[Placement, ...]:
    """In edge trials the fixed width replaces the weighted cut calculation."""
    levels = tuple((floor, 0) for floor in LEVELS)
    if exact:
        if edges:
            raise ValueError("Choose one end shard sweep")
        levels = tuple((LEVELS[0], width) for width in (0, *_EXACT_EDGES))
    if edges:
        levels += tuple((LEVELS[0], width) for width in _EDGES)
    return levels + levels[::-1]


def check_exact_edges(name: str, world: int) -> None:
    """Check every candidate is feasible before any process starts timing."""
    case = CASES[name]
    if (
        world < 4
        or case.cap != 32
        or case.family != "brickwork"
        or case.wires < 2 * max(_EXACT_EDGES) + world - 2
        or (case.wires - world) % 2
        or not exact_cx_widths(gates_for(case), case.cap)
    ):
        raise ValueError("Unsupported exact edge calibration")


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
    name: str,
    samples: list,
    world: int,
    modes: Row,
    edges: bool,
    *,
    exact: bool = False,
    frozen: bool = False,
) -> Placement:
    case = CASES[name]
    gates = sharded_gates(case)[0] if frozen else gates_for(case)
    if exact:
        check_exact_edges(name, world)
        if modes.get("saturated_cuts") or not all(
            modes.get(k) is True
            for k in (
                "stagger_cuts",
                "exact_controls",
                "expansion_buckets",
                "polar_sweep",
                "long_polar",
            )
        ):
            raise ValueError("Unsupported exact edge calibration")
    if any(len(w) == 2 and abs(w[0] - w[1]) != 1 for w, _ in gates):
        source = make_circuit(case, gates, torch.device("cpu"))
        centered = cap_may_bind(source.to_ir(), (1,) * (case.wires - 1), case.cap)
        gates = routed(gates, centered=centered)
    sweep = placement_sweep(edges and not exact, exact=exact)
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
    frozen = plan.get("frozen_inputs", False)
    if ("gate_sha256" in row) != frozen:
        raise ValueError("Changed frozen input policy")
    if frozen:
        _, expected = sharded_gates(CASES[name])
        if any(
            item.get(k) != v
            for item in (row, *row["rank_ownership"])
            for k, v in expected.items()
        ):
            raise ValueError("Changed frozen placement inputs")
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
    exact = first.get("exact_edge_sweep") is True
    edges = exact or len(first["series"]) != len(SWEEP)
    sweep = placement_sweep(edges and not exact, exact=exact)
    plan = dict(
        version=3 if exact else (2 if edges else 1),
        levels=[LEVELS[0]] if exact else list(LEVELS),
        modes=modes,
        identities=_identity(first),
        choices={},
    )
    frozen = "gate_sha256" in first
    if frozen:
        plan["frozen_inputs"] = True
    if edges:
        plan["edge_widths"] = list(_EXACT_EDGES if exact else _EDGES)
    for name, group in _index(groups, world).items():
        series = group["series"]
        marker = {"exact_edge_sweep": True} if exact else {}
        if len(series) != len(sweep) or group != dict(
            series[-1], series=series, **marker
        ):
            raise ValueError("Incomplete or inconsistent calibration")
        for row, (floor, edge) in zip(series, sweep, strict=True):
            if exact and (
                not row.get("controlled_expansions")
                or "balanced_reference_fidelity" not in row
            ):
                raise ValueError("Missing exact expansion or balanced reference")
            validate_block(row, name, series[0], plan, floor, edge)
        samples = [row["samples_ms"] for row in series]
        floor, edge = _select_placement(
            name, samples, world, modes, edges, exact=exact, frozen=frozen
        )
        plan["choices"][name] = dict(
            fingerprint=sharded_gates(CASES[name])[1] if frozen else _fingerprint(name),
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
    plan: Row, identities: list[Row], modes: Row, *, frozen_inputs: bool | None = None
) -> dict[str, Placement]:
    frozen = plan.get("frozen_inputs", False)
    if type(frozen) is not bool or (
        frozen_inputs is not None and frozen_inputs is not frozen
    ):
        raise ValueError("Changed frozen input policy")
    exact = plan["version"] == 3
    edges = exact or plan["version"] == 2
    if (
        type(plan["version"]) is not int
        or plan["version"] not in (1, 2, 3)
        or (
            edges
            and (
                plan.get("edge_widths") != list(_EXACT_EDGES if exact else _EDGES)
                or not modes.get("stagger_cuts")
            )
        )
        or plan["levels"] != ([LEVELS[0]] if exact else list(LEVELS))
        or not plan["choices"]
        or plan["identities"] != identities
        or plan["modes"] != modes
        or modes["cost_floor"] != LEVELS[0]
        or modes["placement"] != "factorization"
    ):
        raise ValueError("Placement plan does not match this run")
    placements = {}
    for name, entry in plan["choices"].items():
        if name not in CASES or entry["fingerprint"] != (
            sharded_gates(CASES[name])[1] if frozen else _fingerprint(name)
        ):
            raise ValueError("Changed circuit")
        floor, edge = _select_placement(
            name,
            entry["samples"],
            len(identities),
            modes,
            edges,
            exact=exact,
            frozen=frozen,
        )
        recorded = entry["edge_sites"] if edges else entry.get("edge_sites", 0)
        if type(recorded) is not int or recorded != edge or floor != entry["floor"]:
            raise ValueError("Invalid placement decision")
        placements[name] = (floor, edge)
    return placements


def verify_placement_replay(
    calibration: list[Row], plan_bytes: bytes, groups: list[Row]
) -> dict[str, Row]:
    """Check independent baseline/candidate/candidate/baseline measurements.

    Never reuse calibration times in the replay. A changed layout must cut
    latency by at least five percent in each direction to be confirmed.
    """
    plan = json.loads(plan_bytes)
    if plan != compile_placement(calibration) or plan["version"] not in (1, 2):
        raise ValueError("Expected a matching frozen placement calibration")
    ids = plan["identities"]
    choices = replay_placements(plan, ids, plan["modes"], frozen_inputs=True)
    rows = _index(groups, len(ids))
    if set(rows) != set(choices):
        raise ValueError("Incomplete placement replay")
    digest = hashlib.sha256(plan_bytes).hexdigest()
    sources = _index(calibration, len(ids))
    results = {}
    for name, group in rows.items():
        blocks = group["paired"]
        if len(blocks) != 4 or group != dict(
            blocks[1],
            paired=blocks,
            placement_plan_sha256=digest,
            requested_cost_floor=LEVELS[0],
            placement_calibrated=True,
        ):
            raise ValueError("Changed replay plan or block summary")
        series = sources[name]["series"]
        seen = set()
        for block in [*series, *blocks]:
            times = tuple(block["samples_ms"])
            if len(times) != len(series[0]["samples_ms"]) or times in seen:
                raise ValueError("Mismatched or repeated timing trace")
            seen.add(times)
            if (
                "balanced_reference_fidelity" not in block
                or "balanced_reference_norm2" not in block
            ):
                raise ValueError("Missing independent balanced reference")
            _check_shard_replays(block["rank_ownership"], len(times), gathered=True)
        default = (LEVELS[0], 0)
        chosen = choices[name]
        for block, (floor, edge) in zip(
            blocks, (default, chosen, chosen, default), strict=True
        ):
            validate_block(block, name, series[0], plan, floor, edge)
        layouts = [[r["sites"] for r in block["rank_ownership"]] for block in blocks]
        if layouts[0] != layouts[3] or layouts[1] != layouts[2]:
            raise ValueError("Inconsistent replay layout")
        times_ms = [median(b["samples_ms"]) for b in blocks]
        ratios = [times_ms[1] / times_ms[0], times_ms[2] / times_ms[3]]
        results[name] = dict(
            cost_floor=chosen[0],
            edge_sites=chosen[1],
            medians_ms=times_ms,
            relative_latency=ratios,
            confirmed=layouts[0] != layouts[1] and max(ratios) <= 0.95,
            release_gate_allowed=False,
            scalability_claim_allowed=False,
        )
    return results


def verify_exact_replay(
    groups: list[Row], plan_bytes: bytes, *, pipeline: bool = False
) -> dict[str, Row]:
    """Validate a fresh ABBA replay against the exact bytes distributed to ranks."""
    plan = json.loads(plan_bytes)
    if plan["version"] != 3:
        raise ValueError("Expected an exact edge plan")
    if pipeline and (
        plan["modes"].get("polar_pipeline") or not plan["modes"].get("deferred_sweep")
    ):
        raise ValueError(
            "Expected an immediate polar baseline with deferred sweep support"
        )
    ids = plan["identities"]
    choices = replay_placements(plan, ids, plan["modes"])
    rows = _index(groups, len(ids))
    if set(rows) != set(choices):
        raise ValueError("Incomplete exact edge replay")
    results = {}
    for name, group in rows.items():
        blocks = group["paired"]
        if len(blocks) != 4 or group != dict(
            blocks[1],
            paired=blocks,
            placement_plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
            requested_cost_floor=LEVELS[0],
            placement_calibrated=True,
        ):
            raise ValueError("Changed replay plan or block summary")
        floor, edge = choices[name]
        widths = (edge,) * 4 if pipeline else (0, edge, edge, 0)
        for index, (block, width) in enumerate(zip(blocks, widths, strict=True)):
            if (
                "balanced_reference_fidelity" not in block
                or not block.get("controlled_expansions")
                or len(block["samples_ms"]) != len(blocks[0]["samples_ms"])
            ):
                raise ValueError("Incomplete exact edge block")
            base, policy = blocks[0], plan
            if pipeline:
                active = index in (1, 2)
                if block.get("polar_pipeline") is not active:
                    raise ValueError("Changed pipeline order")
                base = dict(base, polar_pipeline=active)
                policy = dict(plan, modes=dict(plan["modes"], polar_pipeline=active))
            validate_block(block, name, base, policy, floor, width)
        timings = [median(b["samples_ms"]) for b in blocks]
        ratios = [timings[1] / timings[0], timings[2] / timings[3]]
        results[name] = dict(
            edge_sites=edge,
            medians_ms=timings,
            relative_latency=ratios,
            confirmed=(pipeline or bool(edge)) and max(ratios) <= 0.95,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify-exact-plan",
        type=Path,
        help="Audit an independent --compare-placement report against a frozen exact edge plan.",
    )
    parser.add_argument(
        "--verify-polar-pipeline",
        action="store_true",
        help="Check the pipeline comparison instead of comparing end widths.",
    )
    parser.add_argument(
        "--verify-placement",
        nargs=2,
        type=Path,
        metavar=("CALIBRATION", "PLAN"),
        help="Verify a frozen placement replay against its complete calibration and plan.",
    )
    args = parser.parse_args()
    if args.verify_placement and args.verify_exact_plan:
        parser.error("Select a single placement verification mode")
    if args.verify_polar_pipeline and not args.verify_exact_plan:
        parser.error("--verify-polar-pipeline requires --verify-exact-plan")
    groups = json.loads(args.report.read_bytes())
    if args.verify_placement:
        calibration, source = args.verify_placement
        plan = verify_placement_replay(
            json.loads(calibration.read_bytes()), source.read_bytes(), groups
        )
    elif args.verify_exact_plan:
        plan = verify_exact_replay(
            groups,
            args.verify_exact_plan.read_bytes(),
            pipeline=args.verify_polar_pipeline,
        )
    else:
        plan = compile_placement(groups)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(plan, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
