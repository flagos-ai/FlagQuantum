"""Event-driven logical timing and synchronized distillation resource estimates."""

from __future__ import annotations

import heapq
import math
from collections import Counter
from typing import Any

from flagquantum.compiler.lowering.schedule_legalization import (
    CircuitSchedule,
    schedule_circuit_dependencies,
)
from flagquantum.core.ir import ensure_circuit_ir
from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.planning.plan import _lower
from flagquantum.qec.resources.error_model import SurfaceCodeScheme
from flagquantum.qec.resources.fifteen_to_one import FifteenToOneFactory


def _pipeline(
    distances: tuple[int, ...],
    counts: tuple[int, ...],
    attempts: tuple[int, ...] | None = None,
) -> list[dict[str, int]]:
    """Group complete upstream batches and reserve a staging buffer per level."""
    levels = []
    first = period = 0
    for index, (d, lanes) in enumerate(zip(distances, counts, strict=True)):
        inputs = 15 * lanes
        batches = 0
        buffer = 0
        if index:
            upstream = counts[index - 1]
            batches = (inputs + upstream - 1) // upstream
            first += (batches - 1) * period
            buffer = inputs * 2 * distances[index - 1] ** 2
        latency = 6 * d
        slots = attempts[index] if attempts else 1
        period = max(latency, batches * period)
        first += latency + (slots - 1) * period
        period *= slots
        levels.append(
            dict(
                distance=d,
                lanes=lanes,
                input_states=inputs,
                upstream_batches=batches,
                latency_cycles=latency,
                first_output=first,
                period=period,
                staging_qubits=buffer,
                factory_qubits=lanes * FifteenToOneFactory(d, d, d).n_physical_qubits(),
            )
        )
    return levels


def _schedule(
    dag: CircuitSchedule,
    owners: list[int],
    durations: dict[str, int],
    slots: int,
    levels: list[dict[str, int]],
    trace: bool,
    paths: list[tuple[int, ...]] | None = None,
    hop_cycles: int = 0,
) -> dict[str, Any]:
    """Dispatch the earliest source index that has both operands and supply."""
    ops = dag.program.instructions
    pending = []
    children: list[list[int]] = [[] for _ in ops]
    ends: list[int] = []
    ordinary: list[int] = []
    injections: list[int] = []
    running: list[tuple[int, int]] = []
    history = []

    def ready(i: int) -> None:
        heapq.heappush(injections if ops[i].name == "t" else ordinary, i)

    last_use: dict[int, int] = {}
    costs = []
    for item in dag.instructions:
        i = item.instruction_index
        parents = set(item.predecessors)
        path = paths[i] if paths else ()
        for cell in path:
            if cell in last_use:
                parents.add(last_use[cell])
            last_use[cell] = i
        cost = durations[ops[i].name] + len(path) * hop_cycles * (
            2 if ops[i].name == "cx" else 1
        )
        costs.append(cost)
        pending.append(len(parents))
        for parent in parents:
            children[parent].append(i)
        if not pending[i]:
            ready(i)
        ends.append(max((ends[p] for p in parents), default=0) + cost)

    now = peak = stock = batches = blocked = 0
    next_output = levels[-1]["first_output"] if levels else 0
    remaining = sum(op.name == "t" for op in ops)
    while running or ordinary or injections:
        while running and running[0][0] <= now:
            _, done = heapq.heappop(running)
            for child in children[done]:
                pending[child] -= 1
                if not pending[child]:
                    ready(child)
        if remaining and now >= next_output:
            # Keep only the newest complete batch. Skip empty time spans.
            count = 1 + (now - next_output) // levels[-1]["period"]
            batches += count
            next_output += count * levels[-1]["period"]
            stock = levels[-1]["lanes"]
        while len(running) < slots and (ordinary or (injections and stock)):
            if injections and stock and (not ordinary or injections[0] < ordinary[0]):
                i = heapq.heappop(injections)
                stock -= 1
                remaining -= 1
            else:
                i = heapq.heappop(ordinary)
            end = now + costs[i]
            heapq.heappush(running, (end, i))
            if trace:
                history.append(
                    dict(
                        index=i,
                        source_index=owners[i],
                        gate=ops[i].name,
                        wires=ops[i].wires,
                        start=now,
                        end=end,
                        **({"corridor": paths[i]} if paths is not None else {}),
                    )
                )
        peak = max(peak, len(running))
        if injections and not stock and len(running) < slots:
            event = min(next_output, running[0][0]) if running else next_output
            blocked += event - now
            now = event
        elif running:
            now = running[0][0]
    return dict(
        cycles=now,
        peak_parallel=peak,
        dependency_cycles=max(ends, default=0),
        supply_blocked_cycles=blocked,
        output_batches=batches,
        **({"operations": history} if trace else {}),
    )


def _prepare(source: object) -> tuple[CircuitSchedule, list[int]]:
    ir = ensure_circuit_ir(source)
    if any(
        any(
            k in op.metadata
            for k in ("conditions", "condition_clauses", "is_dynamic", "is_channel")
        )
        for op in ir
    ):
        raise CapabilityError("expected static unconditional gates")
    program, owners = _lower(
        ir, max_added_operations=max(256, 16 * len(ir.instructions))
    )
    dag = schedule_circuit_dependencies(program, target_snapshot_id="parallel_surgery")
    return dag, owners


def _durations(distance: int, feedback_cycles: int) -> dict[str, int]:
    inject = 5 * distance + feedback_cycles
    return dict(i=1, x=1, y=1, z=1, h=distance, cx=5 * distance, s=inject, t=2 * inject)


def estimate_surgery_resources(
    source: object,
    *,
    distance: int = 15,
    factory_distances: tuple[int, ...] = (7, 15),
    factory_counts: tuple[int, ...] = (8, 1),
    max_parallel: int | None = None,
    feedback_cycles: int = 2,
    cycle_ns: float | None = None,
    physical_qubit_budget: int | None = None,
    trace: bool = False,
) -> dict[str, Any]:
    """Estimate parallel logical cycles and physical qubits without a statevector.

    Factory tuples run from raw inputs to final T states. Each stage consumes
    batches of 15 per lane, assumes acceptance and buffers the next inputs.
    A slot reserves two work tiles. The default slot limit is the qubit count.
    Times include conditional S correction on every T. A supplied budget
    classifies the requested design without changing it. Set trace to include
    per-gate start and end cycles. No fidelity or hardware routing is inferred.

    Examples:
        >>> import flagquantum as fq
        >>> from flagquantum.experimental.qec import estimate_surgery_resources
        >>> estimate_surgery_resources(fq.Circuit(1000).h(0).h(999))["cycles"]
        15
    """
    if not factory_counts or len(factory_counts) != len(factory_distances):
        raise ValueError("provide matching nonempty factory counts and distances")
    if any(
        type(d) is not int or d < 3 or d % 2 == 0
        for d in (distance, *factory_distances)
    ):
        raise ValueError("require odd distances >= 3")
    if any(type(n) is not int or n < 1 for n in factory_counts):
        raise ValueError("factory counts must be positive integers")
    if type(feedback_cycles) is not int or feedback_cycles < 0:
        raise ValueError("invalid feedback_cycles")
    for value in (max_parallel, physical_qubit_budget):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("parallelism and budget must be positive integers")
    if cycle_ns is not None and (
        type(cycle_ns) not in (int, float)
        or not math.isfinite(cycle_ns)
        or cycle_ns <= 0
    ):
        raise ValueError("cycle_ns must be positive and finite")
    ir = ensure_circuit_ir(source)
    dag, owners = _prepare(ir)
    program = dag.program
    counts = Counter(op.name for op in program)
    slots = min(max_parallel or ir.n_wires, ir.n_wires)
    levels = _pipeline(factory_distances, factory_counts) if counts["t"] else []
    durations = _durations(distance, feedback_cycles)
    timing = _schedule(dag, owners, durations, slots, levels, trace)
    batches = timing["output_batches"]
    needed = counts["t"]
    for level in reversed(levels):
        level["batches"] = batches
        level["surplus_states"] = batches * level["lanes"] - needed
        needed = batches * level["input_states"]
        batches *= level["upstream_batches"]
    tile = SurfaceCodeScheme.gidney_fowler().physical_qubits(distance)
    qubits = dict(
        data=ir.n_wires * tile,
        workspaces=2 * slots * tile,
        factories=sum(x["factory_qubits"] for x in levels),
        staging=sum(x["staging_qubits"] for x in levels),
        inventory=levels[-1]["lanes"] * tile if levels else 0,
    )
    total = sum(qubits.values())
    fits = physical_qubit_budget is None or total <= physical_qubit_budget
    return dict(
        status="estimated" if fits else "over_budget",
        logical_qubits=ir.n_wires,
        distance=distance,
        feedback_cycles=feedback_cycles,
        source_operations=len(ir.instructions),
        gate_counts=dict(counts),
        durations=durations,
        logical_depth=dag.depth,
        parallel_slots=slots,
        magic_states=counts["t"],
        serial_gate_cycles=sum(n * durations[name] for name, n in counts.items()),
        factory_levels=levels,
        raw_states=needed,
        physical_qubit_budget=physical_qubit_budget,
        qubits=qubits,
        physical_qubits=total,
        cycle_ns=cycle_ns,
        time_ns=timing["cycles"] * cycle_ns if cycle_ns is not None else None,
        **timing,
        scope="Logical all-to-all scheduling. Synchronized 15-to-1 stages, accepted batches, free raw inputs, no routing or conversion cost. No fidelity prediction.",
    )
