"""Simulation-based planning for serial, routed lattice surgery."""

from __future__ import annotations

import math
from typing import Any

from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.execution.simulate import run_surgery
from flagquantum.qec._surgery.planning.layout import _Grid
from flagquantum.qec._surgery.planning.plan import _lower
from flagquantum.qec._surgery.planning.transport import _Hardware
from flagquantum.qec.resources.error_model import SurfaceCodeScheme
from flagquantum.qec.resources.fifteen_to_one import FifteenToOneFactory


def _lower_bound(mean: float, shots: int, trials: int, *, alpha: float = 0.05) -> float:
    """Invert the one-sided bounded-mean KL bound with a union correction."""
    if not math.isfinite(mean) or not -1e-10 <= mean <= 1 + 1e-10:
        raise ValueError("invalid simulated fidelity")
    p = min(1.0, max(0.0, mean))
    threshold = math.log(trials / alpha) / shots
    if p == 1:
        return math.exp(-threshold)
    if p == 0:
        return 0.0
    lo, hi = 0.0, p
    for _ in range(56):
        q = (lo + hi) / 2
        if not q:
            return 0.0
        divergence = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
        if divergence > threshold:
            lo = q
        else:
            hi = q
    return lo


def _first_request(program: CircuitIR, d: int, hw: _Hardware) -> int:
    """Before the first T there are no stochastic correction branches."""
    clock = 0
    width = program.n_wires
    for op in program:
        if op.name == "t":
            return clock
        if op.name == "h":
            clock += d
        if op.name in ("cx", "s"):
            target = width if op.name == "s" else op.wires[1]
            clock += 5 * d + hw.hops(width, op.wires[0], target)
            if op.name == "s":
                clock += hw.feedback_cycles
    return 0


def _candidates(
    program: CircuitIR,
    hw: _Hardware,
    grid: list[int],
    max_factories: int,
    physical_qubit_budget: int,
) -> list[dict[str, Any]]:
    """Enumerate the grid before simulation to fix the number of comparisons."""
    demand = sum(op.name == "t" for op in program)
    scheme = SurfaceCodeScheme.gidney_fowler()
    tiles = len(_Grid(program.n_wires).cells)
    candidates: list[dict[str, Any]] = []
    for d in grid:
        tile = scheme.physical_qubits(d)
        request = _first_request(program, d, hw)
        for fd in grid if demand else [d]:
            unit = FifteenToOneFactory(fd, fd, fd).n_physical_qubits() if demand else 0
            counts = range(1, min(max_factories, demand) + 1) if demand else (0,)
            for n in counts:
                parts = dict(mesh=tiles * tile, inventory=n * tile, factories=n * unit)
                total = sum(parts.values())
                for start in sorted({0, max(0, request - 6 * fd)}):
                    candidates.append(
                        dict(
                            distance=d,
                            factory_distance=fd if demand else None,
                            factories=n,
                            factory_start=start,
                            schedule=(
                                "aligned" if start else ("eager" if n else "no_factory")
                            ),
                            qubits=parts,
                            physical_qubits=total,
                            status=(
                                "pending"
                                if total <= physical_qubit_budget
                                else "over_budget"
                            ),
                        )
                    )
    return candidates


def optimize_surgery(
    source: object,
    *,
    target_fidelity: float,
    physical_qubit_budget: int,
    noise: float = 0.001,
    shots: int = 1000,
    seed: int = 6042,
    distances: tuple[int, ...] = (3, 5, 7),
    max_factories: int = 2,
    feedback_cycles: int = 2,
    cycle_ns: float | None = None,
    tile_links: tuple[tuple[tuple[int, int], tuple[int, int]], ...] | None = None,
) -> dict[str, Any]:
    """Choose the lowest mean cycle count passing a simultaneous fidelity screen.

    Search data and factory distances independently on the same finite grid.
    Each active factory reserves one extra data-distance inventory tile.
    Use full PyMatching on independent trajectories within each configuration.
    The 95% lower bounds cover sampling uncertainty under the simulator model.
    The result contains a replayable run_surgery argument map for the winner.
    A null selection distinguishes budget exhaustion from insufficient evidence.
    Optional cycle_ns converts modeled cycles to nanoseconds.
    """
    for name, count, minimum in (
        ("physical_qubit_budget", physical_qubit_budget, 1),
        ("max_factories", max_factories, 1),
        ("feedback_cycles", feedback_cycles, 0),
        ("shots", shots, 2),
        ("seed", seed, 0),
    ):
        if type(count) is not int or count < minimum:
            raise ValueError(f"invalid {name}")
    if shots > 100000 or seed >= 2**63:
        raise ValueError("invalid shots or seed")
    if type(target_fidelity) not in (int, float) or not 0 < target_fidelity <= 1:
        raise ValueError("target_fidelity must be in (0, 1]")
    if type(noise) not in (int, float) or not 0 <= noise < 0.01:
        raise ValueError("noise must be in [0, 0.01)")
    if cycle_ns is not None and (
        type(cycle_ns) not in (int, float)
        or not math.isfinite(cycle_ns)
        or cycle_ns <= 0
    ):
        raise ValueError("cycle_ns must be positive and finite")
    if not distances or any(
        type(d) is not int or d < 3 or d % 2 == 0 for d in distances
    ):
        raise ValueError("provide odd distances >= 3")
    ir = ensure_circuit_ir(source)
    if not 1 <= ir.n_wires <= 6:
        raise CapabilityError("dense reference supports one to six wires")
    program, _ = _lower(ir)
    links = (
        None
        if tile_links is None
        else frozenset(((x, y), (u, v)) for (x, y), (u, v) in tile_links)
    )
    hw = _Hardware(feedback_cycles=feedback_cycles, swap_error=noise, links=links)
    hw.validate(ir.n_wires)
    grid = sorted(set(distances))
    candidates = _candidates(program, hw, grid, max_factories, physical_qubit_budget)
    trials = sum(row["status"] == "pending" for row in candidates)
    selected = None
    best = None
    for row in candidates:
        if row["status"] == "over_budget":
            continue
        options = dict(
            distance=row["distance"],
            factory_distance=row["factory_distance"],
            factories=max(1, row["factories"]),
            factory_start=row["factory_start"],
            feedback_cycles=feedback_cycles,
            tile_links=sorted(links) if links is not None else None,
            route=True,
            full_pymatching=True,
            noise=noise,
            seed=seed,
            shots=shots,
        )
        result = run_surgery(ir, **options)
        mean = result["mean_state_fidelity"]
        lower = _lower_bound(mean, shots, trials)
        row.update(
            status="eligible" if lower >= target_fidelity else "below_target",
            lower_fidelity=lower,
            **{
                k: result[k]
                for k in (
                    "mean_state_fidelity",
                    "standard_error",
                    "mean_cycles",
                    "p95_cycles",
                    "mean_wait_cycles",
                    "mean_inventory_cycles",
                    "mean_transfer_cycles",
                    "mean_controller_cycles",
                )
            },
        )
        if cycle_ns is not None:
            row.update(
                mean_time_ns=row["mean_cycles"] * cycle_ns,
                p95_time_ns=row["p95_cycles"] * cycle_ns,
            )
        key = (row["mean_cycles"], row["physical_qubits"], -lower)
        if row["status"] == "eligible" and (best is None or key < best):
            best = key
            selected = dict(
                **row,
                run_options=options,
                routes=result["routes"],
                feedback=result["feedback"],
                factory=result["factory"],
            )
    return dict(
        status=(
            "selected"
            if selected
            else ("insufficient_fidelity" if trials else "insufficient_budget")
        ),
        target_fidelity=target_fidelity,
        physical_qubit_budget=physical_qubit_budget,
        source=ir.to_dict(),
        noise=noise,
        shots=shots,
        seed=seed,
        cycle_ns=cycle_ns,
        tile_links=sorted(links) if links is not None else None,
        feedback_cycles=feedback_cycles,
        distances=grid,
        max_factories=max_factories,
        confidence=0.95,
        evaluated=trials,
        minimum_physical_qubits=min(row["physical_qubits"] for row in candidates),
        selected=selected,
        candidates=candidates,
        scope="Static zero-input Clifford+T. Serial routed simulation with full PyMatching. Bounds cover Monte Carlo error only. One inventory tile per factory. No hardware calibration or distance conversion overhead.",
    )
