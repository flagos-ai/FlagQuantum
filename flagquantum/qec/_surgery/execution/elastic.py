"""Event-driven dispatch over the validated patch routes and factory calendar."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator
from typing import Any

import numpy as np

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.execution.controller import _Controller, _Timing
from flagquantum.qec._surgery.execution.hybrid import _Hybrid
from flagquantum.qec._surgery.execution.parallel import _Parallel
from flagquantum.qec._surgery.execution.pipeline import _Pipeline
from flagquantum.qec._surgery.execution.vm import _faults
from flagquantum.qec._surgery.planning.schedule import _emit_instructions


def _dispatch(
    plan: _Row,
    arrivals: list[tuple[int, int, int]],
    controller: _Controller | None = None,
) -> tuple[list[_Row], int, int]:
    """Start ready gates in lowered order. Observe only released states."""
    capacity = plan["factory_levels"][-1]["lanes"]
    pending = sorted(plan["operations"], key=lambda op: op["index"])
    releases = deque(sorted(arrivals))
    inventory: deque[tuple[int, int, int]] = deque()
    slots = [0] * plan["parallel_slots"]
    wire = [0] * plan["logical_qubits"]
    corridor: dict[int, int] = {}
    now = peak = stock = 0
    scheduled = []
    while pending or (controller and controller.pending):
        if controller:
            controller.process(now, slots, wire, corridor)
            if controller.missed:
                return [], peak, stock
        while releases and releases[0][0] <= now:
            inventory.append(releases.popleft())
        # A gate waiting for supply must not block independent gates behind it.
        blocked: set[int] = set()
        waiting = []
        for op in pending:
            qs = op["wires"]
            path = op["corridor"]
            magic = op["gate"] == "t"
            if (
                min(slots) > now
                or any(q in blocked or wire[q] > now for q in qs)
                or any(corridor.get(k, 0) > now for k in path)
                or (magic and not inventory)
            ):
                waiting.append(op)
                blocked.update(qs)
                continue
            slot = slots.index(min(slots))
            end = now + op["end"] - op["start"]
            row = dict(op, start=now, end=end, slot=slot)
            row.pop("feedback_extension", None)
            if controller:
                controller.submit(row)
            if magic:
                ready, batch, lane = inventory.popleft()
                row.update(batch=batch, lane=lane, produced=ready)
            scheduled.append(row)
            slots[slot] = end
            for q in qs:
                wire[q] = end
            for k in path:
                corridor[k] = end
        peak = max(peak, sum(t > now for t in slots))
        # Simultaneous handoffs use the bus. Retain the freshest surplus.
        while len(inventory) > capacity:
            inventory.popleft()
        stock = max(stock, len(inventory))
        pending = waiting
        future = [t for t in slots if t > now]
        if releases:
            future.append(releases[0][0])
        if controller and controller.pending:
            future.append(controller.pending[0][0])
        if pending and not future:
            return [], peak, stock
        if pending or (controller and controller.pending):
            now = min(future)
    return scheduled, peak, stock


def _schedules(
    plan: _Row, shots: int, pipeline: _Pipeline, timing: _Timing
) -> Iterator[tuple[list[_Row], int, int, int, dict[int, np.ndarray], int, Any]]:
    """Batch trajectories by heralded availability, never by hidden faults."""
    top = plan["factory_levels"][-1]
    width = top["lanes"]
    period = top["period"]
    releases = []
    faults = []
    for batch in range(top["batches"]):
        ok, bits, age = pipeline.batch(len(pipeline.levels) - 1, shots, width, width)
        deadline = top["first_output"] + batch * period
        releases.append(np.where(ok, deadline - age, -1))
        faults.append(bits)
    times = np.column_stack(releases)
    hidden = np.column_stack(faults)
    patterns, labels = np.unique(times, axis=0, return_inverse=True)
    labels = labels.reshape(-1)
    order = np.argsort(labels, kind="stable")
    subsets = np.split(order, np.cumsum(np.bincount(labels))[:-1])
    for pattern, rows in zip(patterns, subsets, strict=True):
        arrivals = [
            (int(t), j // width, j % width) for j, t in enumerate(pattern) if t >= 0
        ]
        controller = _Controller(plan, timing) if timing.enabled else None
        ops, peak, stock = _dispatch(plan, arrivals, controller)
        errors = {}
        carried = 0
        for op in ops:
            if op["gate"] != "t":
                continue
            batch = op["batch"]
            j = batch * width + op["lane"]
            age = op["start"] - op["produced"]
            first = top["first_output"] - period + period // top["attempt_limit"]
            if op["start"] >= first + (batch + 1) * period:
                carried += len(rows)
            z = pipeline.store(-1, hidden[rows, j], np.full(len(rows), age))
            errors[op["index"]] = z.astype(np.uint8)
        yield ops, peak, stock, carried, errors, len(rows), controller


def _run_elastic(
    plan: _Row,
    shots: int,
    seed: int,
    noise: float,
    factory_noise: float,
    window: int,
    commit: int,
    workers: int,
    max_bond: int,
    faults: list[_Row],
    trace: bool,
    timing: _Timing,
    matching_backend: str,
) -> _Row:
    if not plan["magic_states"]:
        raise ValueError("elastic execution requires magic-state demand")
    if any(isinstance(f, dict) and "cycle" in f for f in faults):
        raise ValueError("elastic execution requires gate-local faults")
    _faults(plan, faults, False)
    pipeline = _Pipeline(plan["factory_levels"], factory_noise, seed, True)
    n = plan["logical_qubits"]
    samples: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    durations: Counter[int] = Counter()
    probs = np.zeros(n)
    frame_x = np.zeros(n, dtype=np.int64)
    frame_z = np.zeros(n, dtype=np.int64)
    groups = []
    peak_stock = peak_parallel = peak_bond = carried = faulty = completed = 0
    rng = np.random.default_rng([seed, 1503])
    timeouts = 0
    busy = [0] * timing.decoders
    responses: Counter[int] = Counter()
    totals: Counter[str] = Counter(
        rounds=0, queue_cycles=0, service_cycles=0, extra_cycles=0
    )
    for ops, peak, stock, reused, errors, size, controller in _schedules(
        plan, shots, pipeline, timing
    ):
        if controller:
            for lane, service in enumerate(controller.busy):
                busy[lane] += size * service
            for job in controller.jobs:
                responses[job["response_cycles"]] += size
                for key in ("rounds", "queue_cycles", "service_cycles", "extra_cycles"):
                    totals[key] += size * job[key]
            if controller.missed:
                timeouts += size
            if trace and not ops:
                groups.append(
                    dict(
                        shots=size,
                        aborted="deadline" if controller.missed else "supply",
                        controller_jobs=controller.jobs,
                    )
                )
        peak_stock = max(peak_stock, stock)
        if not ops:
            continue
        cycles = max(op["end"] for op in ops)
        runtime = dict(plan, operations=ops, cycles=cycles, peak_parallel=peak)
        group_seed = int(rng.integers(2**62))
        hybrid = _Hybrid(runtime, size, group_seed, max_bond)
        machine = _Parallel(
            runtime,
            size,
            group_seed,
            noise,
            window,
            commit,
            False,
            hybrid=hybrid,
            faults=faults,
            trace=trace,
        )
        machine.matching_backend = matching_backend
        machine.resource_errors = errors
        result = machine.execute(
            _emit_instructions(runtime, retimed=timing.enabled), workers
        )
        samples.update(result["sample_counts"])
        probs += size * np.asarray(result["one_probabilities"])
        frame_x += result["frame_x_counts"]
        frame_z += result["frame_z_counts"]
        peak_parallel = max(peak_parallel, peak)
        peak_bond = max(peak_bond, result["peak_bond"])
        carried += reused
        faulty += sum(int(bits.sum()) for bits in errors.values())
        completed += size
        durations[cycles] += size
        stats = result["counts"]
        counts["peak_buffered_rounds"] = max(
            counts["peak_buffered_rounds"], stats.pop("peak_buffered_rounds", 0)
        )
        counts.update(stats)
        if trace:
            groups.append(
                dict(
                    shots=size,
                    cycles=cycles,
                    operations=ops,
                    **(dict(controller_jobs=controller.jobs) if controller else {}),
                    one_probabilities=result["one_probabilities"],
                    sample_counts=result["sample_counts"],
                    feedback=result["feedback"],
                    syndrome_trace=result["syndrome_trace"],
                )
            )
    total = sum(t * k for t, k in durations.items())
    if counts["wire_shot_cycles"] != total * n or sum(samples.values()) != completed:
        raise RuntimeError("incomplete elastic execution")
    stage = pipeline.stages[-1]
    stage["discarded"] = stage["accepted"] - completed * plan["magic_states"]
    supply = dict(
        stage,
        policy="elastic",
        noise=factory_noise,
        stages=pipeline.stages,
        completed_shots=completed,
        aborted_shots=shots - completed - timeouts,
        raw_states=15 * pipeline.stages[0]["attempts"],
        inventory_capacity=stage["lanes"],
        peak_inventory=peak_stock,
        cross_batch_deliveries=carried,
        faulty_deliveries=faulty,
    )
    control = {}
    if timing.enabled:
        control["controller"] = dict(
            controller_latency=timing.latency,
            decoder_rounds_per_cycle=timing.rate,
            feedback_deadline=timing.deadline,
            timeout_shots=timeouts,
            jobs=sum(responses.values()),
            response_histogram={str(k): v for k, v in sorted(responses.items())},
            max_response=max(responses, default=None),
            **totals,
            **timing.settings(),
            **(
                dict(
                    decoder_busy_cycles=busy, segments=timing.segments(plan["distance"])
                )
                if timing.settings()
                else {}
            ),
        )
    return dict(
        **control,
        **(
            dict(matching_backend=matching_backend)
            if matching_backend in ("native", "fused")
            else {}
        ),
        mode="hybrid",
        shots=shots,
        seed=seed,
        noise=noise,
        workers=workers,
        window=window,
        commit=commit,
        schedule_identity=plan["schedule_identity"],
        factory=supply,
        counts=dict(counts),
        sample_counts=dict(samples),
        one_probabilities=(probs / completed).tolist() if completed else None,
        frame_x_counts=frame_x.tolist(),
        frame_z_counts=frame_z.tolist(),
        peak_parallel=peak_parallel,
        peak_bond=peak_bond,
        max_bond=max_bond,
        cycles=max(durations, default=None),
        reserved_cycles=plan["cycles"],
        cycle_histogram={str(t): k for t, k in sorted(durations.items())},
        mean_cycles=total / completed if completed else None,
        schedules=groups,
        scope="Elastic data completion times conditional on supply. Fixed factory calendar, ideal switching, Y inputs and reference boundaries.",
    )
