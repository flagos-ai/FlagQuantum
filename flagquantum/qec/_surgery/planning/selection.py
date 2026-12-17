"""Select surface-code distance from a fixed grid of simulated output checks."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from itertools import product

import numpy as np

from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.execution.controller import _Timing
from flagquantum.qec._surgery.execution.vm import run_surgery_vm
from flagquantum.qec._surgery.planning.design import (
    _positive,
    optimize_surgery_resources,
)
from flagquantum.qec._surgery.planning.schedule import compile_surgery_execution
from flagquantum.qec._surgery.sampling.adaptive import (
    _check_expected,
    _interval,
    _outcomes,
    _sample,
    _validate_budget,
)


def _measure(result: _Row, expected: str, choices: int) -> _Row:
    shots = result["shots"]
    errors, aborted, timeouts, mean = _outcomes(result, expected)
    lost = aborted + timeouts
    failures = errors + lost
    lo, hi = _interval(failures, shots, choices)
    return dict(
        shots=shots,
        failures=failures,
        failure_rate=failures / shots,
        lower=lo,
        upper=hi,
        mean_bit_error=mean,
        peak_bond=result.get("peak_bond"),
        **({"controller": result["controller"]} if "controller" in result else {}),
        **(
            dict(factory=result["factory"], output_errors=failures - lost)
            if "factory" in result
            else {}
        ),
        counts=result["counts"],
    )


def _evaluate(
    row: _Row,
    plan: _Row,
    *,
    simulate: Callable[..., _Row],
    expected: str,
    shots: int,
    batch_shots: int | None,
    target_error: float,
    elastic: bool,
    comparisons_count: int,
) -> None:
    """Measure one feasible design using the full grid for simultaneous coverage."""
    run = partial(simulate, plan)
    row.update(
        physical_qubits=plan["physical_qubits"],
        cycles=plan["cycles"],
        layout=plan["layout"],
    )
    if batch_shots is None:
        result = run(shots=shots, seed=row["seed"])
        row.update(_measure(result, expected, comparisons_count))
        if elastic:
            row.update(
                mean_cycles=result["mean_cycles"],
                cycle_histogram=result["cycle_histogram"],
                max_cycles=result["cycles"],
            )
    else:
        row.update(
            _sample(
                run,
                expected=expected,
                seed=row["seed"],
                batch_shots=batch_shots,
                max_shots=shots,
                confidence=0.95,
                choices=comparisons_count,
                target_error=target_error,
            )
        )


def _search(
    ir: CircuitIR,
    grid: list[int],
    choices: list[tuple[int | None, tuple[int, ...] | None]],
    slots: int,
    physical_qubit_budget: int,
    feedback_cycles: int,
    seed: int,
    evaluate: Callable[[_Row, _Row], None],
    target_error: float,
    joint: bool,
) -> tuple[list[_Row], _Row | None, list[_Row]]:
    """Assign a seed to every design, including those that exceed the space budget."""
    rng = np.random.default_rng(seed)
    rows: list[_Row] = []
    winner = None
    best = None
    previous = None
    comparisons = []
    for d, (lanes, limits) in product(grid, choices):
        options: _Row = (
            {} if not joint else dict(final_lanes=(lanes,), retry_plans=(limits,))
        )
        design = optimize_surgery_resources(
            ir,
            distances=(d,),
            parallelism=(slots,),
            physical_qubit_budget=physical_qubit_budget,
            physical_error=0,
            raw_state_error=0,
            error_budget=0,
            feedback_cycles=feedback_cycles,
            **options,
        )
        row = dict(
            distance=d,
            seed=int(rng.integers(0, 2**62)),
            physical_qubits=design["minimum_physical_qubits"],
            status="over_budget",
        )
        if joint:
            if (
                design["selected"] is not None
                and not design["selected"]["factory_levels"]
            ):
                raise ValueError("joint selection requires magic-state demand")
            row.update(final_lanes=lanes, attempt_limits=limits)
        rows.append(row)
        if design["selected"] is None:
            continue
        plan = compile_surgery_execution(ir, design)
        evaluate(row, plan)
        if previous is not None and not joint:
            comparisons.append(
                dict(
                    distances=[previous["distance"], d],
                    change=(
                        "decrease"
                        if row["upper"] < previous["lower"]
                        else (
                            "increase"
                            if row["lower"] > previous["upper"]
                            else "unresolved"
                        )
                    ),
                )
            )
        previous = row
        if row["upper"] <= target_error:
            row["status"] = "eligible"
            rank = (row["physical_qubits"], row.get("mean_cycles", row["cycles"]), d)
            if best is None or rank < best:
                best = rank
                winner = plan
        else:
            row["status"] = (
                "over_target" if row["lower"] > target_error else "inconclusive"
            )
    return rows, winner, comparisons


def select_surgery_distance(
    source: object,
    *,
    expected: str,
    target_error: float,
    physical_qubit_budget: int,
    distances: tuple[int, ...] = (3, 5, 7),
    noise: float = 0.001,
    factory_noise: float | None = None,
    pooled: bool = False,
    elastic: bool = False,
    controller_latency: int = 0,
    decoder_rounds_per_cycle: int | None = None,
    feedback_deadline: int | None = None,
    decoder_count: int = 1,
    streaming: bool = False,
    decoder_profile: _Row | None = None,
    matching_backend: str = "pymatching",
    final_lanes: tuple[int, ...] | None = None,
    retry_plans: tuple[tuple[int, ...], ...] | None = None,
    shots: int = 1024,
    batch_shots: int | None = None,
    seed: int = 2026,
    parallelism: int | None = None,
    feedback_cycles: int = 2,
    workers: int = 4,
    window: int = 9,
    commit: int = 3,
    max_bond: int = 64,
) -> _Row:
    """Choose the least physical space meeting a simulated output-error target.

    Use one expected character per qubit, with '*' for ignored outputs.
    Each shot fails if any checked qubit differs. The target applies to
    the simultaneous upper confidence limit over the entire requested grid.
    With factory_noise, exhausted deliveries also count as failures.
    Scheduling uses zero proxy noise. Supply both final_lanes and retry_plans
    for joint selection across their Cartesian product with the distance grid.
    Rank eligible designs by physical qubits, then cycles, then distance.
    Elastic execution uses mean completion cycles for this tie break.
    Set batch_shots to use shots as a per-candidate cap. Adaptive selection
    checks the threshold at doubling shot counts and the cap, correcting
    for all planned checks across the grid. Each sampled row records the
    cumulative history and failure breakdown instead of per-call VM traces.
    The returned plan is available only when a candidate passes both budgets.
    """
    ir = ensure_circuit_ir(source)
    _check_expected(expected, ir.n_wires)
    if batch_shots is not None:
        _validate_budget(shots, batch_shots, seed, 0.95)
    if type(target_error) not in (int, float) or not 0 <= target_error < 1:
        raise ValueError("invalid target_error")
    if not distances or any(
        type(d) is not int or d < 3 or d % 2 == 0 for d in distances
    ):
        raise ValueError("require odd distances >= 3")
    if factory_noise is not None and (
        type(factory_noise) not in (int, float) or not 0 <= factory_noise < 0.01
    ):
        raise ValueError("invalid factory_noise")
    if type(noise) not in (int, float) or not 0 <= noise < 0.01:
        raise ValueError("invalid noise")
    if any(
        type(x) is not int for x in (seed, shots, window, commit, workers, max_bond)
    ) or not (
        0 <= seed < 2**63
        and (batch_shots is not None or 1 <= shots <= 100000)
        and 1 <= commit < window
        and 1 <= workers <= 10
        and max_bond > 0
    ):
        raise ValueError("invalid seed, shots, decoder window, workers or bond limit")
    grid = sorted(set(distances))
    if matching_backend not in ("pymatching", "native", "fused"):
        raise ValueError("unknown matching_backend")
    timing = _Timing(
        controller_latency,
        decoder_rounds_per_cycle,
        feedback_deadline,
        decoder_count,
        streaming,
        decoder_profile,
        window,
        commit,
    )
    timing.validate(elastic)
    if type(elastic) is not bool or (elastic and factory_noise is None):
        raise ValueError("elastic selection requires factory_noise")
    joint = final_lanes is not None or retry_plans is not None
    if type(pooled) is not bool or ((joint or pooled) and factory_noise is None):
        raise ValueError("pooled dispatch and joint selection require factory_noise")
    choices: list[tuple[int | None, tuple[int, ...] | None]] = [(None, None)]
    if joint:
        if not final_lanes or not retry_plans:
            raise ValueError("provide both final_lanes and retry_plans")
        for caps in retry_plans:
            _positive(caps)
        choices = list(
            product(_positive(final_lanes), sorted(set(map(tuple, retry_plans))))
        )
    slots = ir.n_wires if parallelism is None else parallelism
    simulate = partial(
        run_surgery_vm,
        mode="hybrid",
        matching_backend=matching_backend,
        noise=noise,
        factory_noise=factory_noise,
        pooled=pooled,
        elastic=elastic,
        controller_latency=controller_latency,
        decoder_rounds_per_cycle=decoder_rounds_per_cycle,
        feedback_deadline=feedback_deadline,
        **timing.settings(),
        workers=workers,
        window=window,
        commit=commit,
        max_bond=max_bond,
    )
    evaluate = partial(
        _evaluate,
        simulate=simulate,
        expected=expected,
        shots=shots,
        batch_shots=batch_shots,
        target_error=target_error,
        elastic=elastic,
        comparisons_count=len(grid) * len(choices),
    )
    rows, winner, comparisons = _search(
        ir,
        grid,
        choices,
        slots=slots,
        physical_qubit_budget=physical_qubit_budget,
        feedback_cycles=feedback_cycles,
        seed=seed,
        evaluate=evaluate,
        target_error=target_error,
        joint=joint,
    )
    return dict(
        status=(
            "selected"
            if winner
            else (
                "no_distance_confirmed"
                if any(r["status"] != "over_budget" for r in rows)
                else "insufficient_budget"
            )
        ),
        selected_distance=winner["distance"] if winner else None,
        plan=winner,
        candidates=rows,
        **(
            dict(pooled=pooled or elastic, grid_size=len(grid) * len(choices))
            if joint or pooled or elastic
            else {}
        ),
        **({"elastic": True} if elastic else {}),
        **(
            dict(
                controller_latency=controller_latency,
                decoder_rounds_per_cycle=decoder_rounds_per_cycle,
                feedback_deadline=feedback_deadline,
            )
            if timing.enabled
            else {}
        ),
        **timing.settings(),
        **(
            dict(matching_backend=matching_backend)
            if matching_backend in ("native", "fused")
            else {}
        ),
        comparisons=comparisons,
        confidence=0.95,
        **(
            dict(
                batch_shots=batch_shots,
                total_shots=sum(r.get("shots", 0) for r in rows),
            )
            if batch_shots is not None
            else {}
        ),
        expected=expected,
        target_error=target_error,
        physical_qubit_budget=physical_qubit_budget,
        noise=noise,
        seed=seed,
        shots=shots,
        window=window,
        commit=commit,
        workers=workers,
        max_bond=max_bond,
        parallelism=slots,
        feedback_cycles=feedback_cycles,
        **({"factory_noise": factory_noise} if factory_noise is not None else {}),
        scope=(
            "Hybrid VM output mismatch, supply exhaustion or missed controller deadline per shot. Simultaneous two-sided KL bounds over this grid. Twirled A inputs, ideal Y inputs and reference boundaries."
            if timing.enabled
            else (
                "Hybrid VM output mismatch or supply exhaustion per shot. Simultaneous two-sided KL bounds over this grid. Twirled A inputs, ideal Y inputs and reference boundaries."
                if factory_noise is not None
                else "Hybrid VM output mismatch per shot. Simultaneous two-sided KL bounds over this grid. Ideal resource inputs and reference boundaries."
            )
        ),
    )
