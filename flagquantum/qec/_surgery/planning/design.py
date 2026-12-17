"""Budgeted wide-circuit design search with explicit routing and retry assumptions."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any, cast

from flagquantum.compiler.lowering.schedule_legalization import CircuitSchedule
from flagquantum.qec._surgery.planning.resources import (
    _durations,
    _pipeline,
    _prepare,
    _schedule,
)
from flagquantum.qec.resources.error_model import SurfaceCodeScheme


def _line(a: int, b: int) -> range:
    step = 1 if a <= b else -1
    return range(a, b + step, step)


def _homes(n: int, snake: bool) -> tuple[int, int, list[tuple[int, int]]]:
    cols = math.isqrt(n - 1) + 1
    width = 2 * cols + 1
    height = 2 * ((n + cols - 1) // cols) + 1
    homes = []
    for q in range(n):
        row, col = divmod(q, cols)
        if snake and row % 2:
            col = cols - 1 - col
        homes.append((2 * col + 1, 2 * row + 1))
    return width, height, homes


def _layout(
    dag: CircuitSchedule, snake: bool
) -> tuple[dict[str, Any], list[tuple[int, ...]]]:
    """Odd coordinates hold data. The top edge has a shared supply bus."""
    n = dag.program.n_wires
    width, height, homes = _homes(n, snake)
    paths = []
    for op in dag.program:
        x, y = homes[op.wires[0]]
        if op.name == "t":
            path = tuple(j * width + x - 1 for j in range(y + 1))
        elif op.name == "cx":
            u, v = homes[op.wires[1]]
            # Use the horizontal track above the control then the vertical
            # track beside the target. Same-row operations need no turn.
            turn = u if y == v else u - 1
            path = tuple((y - 1) * width + j for j in _line(x, turn))
            if y != v:
                path += tuple(j * width + turn for j in _line(y - 1, v) if j != y - 1)
        else:
            path = ()
        paths.append(path)
    return (
        dict(
            placement="snake" if snake else "row",
            width=width,
            height=height,
            corridor_visits=sum(map(len, paths)),
            transfer_steps=sum(
                len(path) * (2 if op.name == "cx" else 1)
                for op, path in zip(dag.program, paths, strict=True)
            ),
            max_path=max(map(len, paths), default=0),
        ),
        paths,
    )


def _channel(p: float) -> tuple[float, float]:
    """Proxy for independent input faults. Flag weights one and two only."""
    reject = 15 * p * (1 - p) ** 14 + 105 * p**2 * (1 - p) ** 13
    tail = sum(math.comb(15, k) * p**k * (1 - p) ** (15 - k) for k in range(3, 16))
    return reject, tail / (1 - reject)


def _risk(
    levels: list[dict[str, int]],
    attempts: tuple[int, ...],
    batches: int,
    demand: int,
    raw_error: float,
) -> dict[str, Any]:
    """Union over exhausted lanes and delivered faulty states, conditional on clean tiles."""
    p = raw_error
    stages: list[dict[str, Any]] = []
    for level, limit in zip(levels, attempts, strict=True):
        reject, p = _channel(p)
        stages.append(
            dict(**level, attempt_limit=limit, rejection=reject, accepted_error=p)
        )
    exhausted = 0.0
    raw = 0
    for stage in reversed(stages):
        stage["batches"] = batches
        jobs = batches * stage["lanes"]
        exhausted += jobs * stage["rejection"] ** stage["attempt_limit"]
        raw = 15 * jobs * stage["attempt_limit"]
        batches *= stage["upstream_batches"] * stage["attempt_limit"]
    return dict(
        factory_levels=stages,
        retry_exhaustion=exhausted,
        magic_error=demand * p,
        raw_state_capacity=raw,
    )


def _footprint(
    tiles: int, d: int, slots: int, levels: list[dict[str, int]]
) -> dict[str, int]:
    tile = 2 * d * d
    return dict(
        mesh=tiles * tile,
        workspaces=2 * slots * tile,
        factories=sum(s["factory_qubits"] for s in levels),
        staging=sum(s["staging_qubits"] for s in levels),
        retry_storage=sum(2 * s["distance"] ** 2 * s["lanes"] for s in levels),
        inventory=levels[-1]["lanes"] * tile if levels else 0,
    )


def _tile_rate(
    parts: dict[str, int], d: int, levels: list[dict[str, int]], physical_error: float
) -> float:
    """Charge every reserved tile throughout the schedule at its own distance."""
    scheme = SurfaceCodeScheme.gidney_fowler()
    data_tiles = (parts["mesh"] + parts["workspaces"] + parts["inventory"]) // (
        2 * d * d
    )
    rate = data_tiles * scheme.logical_error_rate(d, physical_error)
    for i, stage in enumerate(levels):
        sd = stage["distance"]
        tiles = math.ceil(stage["factory_qubits"] / (2 * sd * sd)) + stage["lanes"]
        if i + 1 < len(levels):
            tiles += levels[i + 1]["input_states"]
        rate += tiles * scheme.logical_error_rate(sd, physical_error)
    return rate


def _positive(values: tuple[int, ...]) -> list[int]:
    if not values or any(type(k) is not int or k < 1 for k in values):
        raise ValueError("provide positive integer choices")
    return sorted(set(values))


def _chains(
    d: int, caps: tuple[int, ...], lanes: list[int]
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...], list[dict[str, int]]]]:
    depths = tuple(range(len(caps) - 1, -1, -1))
    fd = tuple(max(3, d - 2 * i) for i in depths)
    for count in lanes if caps else (0,):
        counts = tuple(count * 8**i for i in depths)
        levels = _pipeline(fd, counts, caps)
        yield fd, counts, levels


def optimize_surgery_resources(
    source: object,
    *,
    error_budget: float,
    physical_qubit_budget: int,
    physical_error: float = 0.001,
    raw_state_error: float = 0.001,
    distances: tuple[int, ...] = (23, 25, 27, 29),
    parallelism: tuple[int, ...] = (16, 64),
    final_lanes: tuple[int, ...] = (1, 4),
    retry_plans: tuple[tuple[int, ...], ...] = ((4,), (5,), (7,), (5, 2), (7, 2)),
    feedback_cycles: int = 2,
    cycle_ns: float | None = None,
    trace: bool = False,
) -> dict[str, Any]:
    """Choose the shortest reserved schedule meeting two analytical budgets.

    Each retry plan specifies one attempt cap per distillation level, starting
    at raw inputs. Eight upstream lanes feed each downstream lane. Stage
    distances increase by two to the data distance, with a minimum of three.
    Compare row and snake placement on a square-like grid. Shared corridors
    serialize operations in lowered order. A visit costs d cycles each way.

    Error scores sum modeled tile exposure, exhausted retries and faulty
    outputs. These are planning proxies, not measured failure probabilities.
    Set trace to attach the selected schedule and row-major corridor cell IDs.
    """
    _positive((physical_qubit_budget,))
    for p, limit in ((physical_error, 0.01), (raw_state_error, 1), (error_budget, 1)):
        if type(p) not in (float, int) or not 0 <= p < limit:
            raise ValueError("invalid physical error, raw state error or error budget")
    if type(feedback_cycles) is not int or feedback_cycles < 0:
        raise ValueError("invalid feedback delay")
    if cycle_ns is not None and (
        type(cycle_ns) not in (float, int)
        or not math.isfinite(cycle_ns)
        or cycle_ns <= 0
    ):
        raise ValueError("invalid cycle duration")
    grid = _positive(distances)
    if any(d < 3 or d % 2 == 0 for d in grid):
        raise ValueError("require odd distances >= 3")
    if not retry_plans:
        raise ValueError("provide at least one retry plan")
    for plan in retry_plans:
        _positive(plan)
    dag, owners = _prepare(source)
    n = dag.program.n_wires
    demand = sum(op.name == "t" for op in dag.program)
    widths = sorted({min(s, n) for s in _positive(parallelism)})
    lanes = _positive(final_lanes)
    plans = sorted(set(map(tuple, retry_plans))) if demand else [()]
    rows: list[dict[str, Any]] = []
    winner: dict[str, Any] | None = None
    key: tuple[int, int, float] | None = None
    for snake in (False, True):
        layout, paths = _layout(dag, snake)
        for d in grid:
            durations = _durations(d, feedback_cycles)
            for caps in plans:
                for fd, counts, levels in _chains(d, caps, lanes):
                    for slots in widths:
                        parts = _footprint(
                            layout["width"] * layout["height"], d, slots, levels
                        )
                        total = sum(parts.values())
                        row = dict(
                            layout=layout,
                            distance=d,
                            parallel_slots=slots,
                            factory_distances=fd,
                            factory_counts=counts,
                            attempt_limits=caps,
                            physical_qubits=total,
                            qubits=parts,
                        )
                        rows.append(row)
                        if total > physical_qubit_budget:
                            row["status"] = "over_budget"
                            continue
                        timing = _schedule(
                            dag, owners, durations, slots, levels, False, paths, d
                        )
                        risk = _risk(
                            levels,
                            caps,
                            timing["output_batches"],
                            demand,
                            raw_state_error,
                        )
                        rate = _tile_rate(parts, d, levels, physical_error)
                        cycles = timing["cycles"]
                        exposure = cycles * rate
                        score = (
                            exposure + risk["magic_error"] + risk["retry_exhaustion"]
                        )
                        row.update(
                            **timing,
                            **risk,
                            transfer_gate_cycles=layout["transfer_steps"] * d,
                            tile_error=exposure,
                            error_score=score,
                            time_ns=cycles * cycle_ns if cycle_ns is not None else None,
                            status=(
                                "eligible" if score <= error_budget else "over_error"
                            ),
                        )
                        rank = (cycles, total, score)
                        if score <= error_budget and (key is None or rank < key):
                            winner = dict(row)
                            key = rank
    if winner and trace:
        layout = cast(dict[str, Any], winner["layout"])
        _, paths = _layout(dag, layout["placement"] == "snake")
        d = int(winner["distance"])
        winner["operations"] = _schedule(
            dag,
            owners,
            _durations(d, feedback_cycles),
            int(winner["parallel_slots"]),
            cast(list[dict[str, int]], winner["factory_levels"]),
            True,
            paths,
            d,
        )["operations"]
    minimum = min(r["physical_qubits"] for r in rows)
    return dict(
        status=(
            "selected"
            if winner
            else (
                "insufficient_budget"
                if minimum > physical_qubit_budget
                else "insufficient_error_budget"
            )
        ),
        schedule_identity=dag.schedule_identity,
        selected=winner,
        candidates=rows,
        logical_qubits=n,
        magic_states=demand,
        lowered_gates=len(owners),
        minimum_physical_qubits=minimum,
        error_budget=error_budget,
        physical_qubit_budget=physical_qubit_budget,
        physical_error=physical_error,
        raw_state_error=raw_state_error,
        feedback_cycles=feedback_cycles,
        cycle_ns=cycle_ns,
        scope="Analytical search. Independent input faults, rejection at weights one and two, fixed retry reservations. Ideal factory bus and distance conversion. No hardware or fidelity guarantee.",
    )
