"""Compile selected wide designs into a replayable patch-level instruction stream."""

from __future__ import annotations

import heapq
import json
from collections.abc import Iterator
from typing import Any

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.decoding.distance import _geometry
from flagquantum.qec._surgery.planning.design import (
    _footprint,
    _homes,
    _layout,
    _risk,
    _tile_rate,
)
from flagquantum.qec._surgery.planning.resources import (
    _durations,
    _pipeline,
    _prepare,
    _schedule,
)


def _checks(d: int) -> _Row:
    """Local indices use control, auxiliary, target and bridge in that order."""
    sets = {}
    for name, axis in (("patch", ""), ("zz", "Z"), ("xx", "X")):
        checks, seams = _geometry(d, axis)
        if not axis:
            checks = checks[: d * d - 1]
        sets[name] = [[a, list(support)] for a, support in checks + seams]
    return sets


def _template(gate: str, steps: int, d: int, delay: int) -> list[_Row]:
    """Times are relative to the reservation. Registers are local to a gate."""
    result = []
    now = 0
    guard = None

    def emit(name: str, duration: int = 0, **fields: Any) -> None:
        nonlocal now
        result.append(
            dict(op=name, start=now, end=now + duration, guard=guard, **fields)
        )
        now += duration

    def surgery(target: str, prefix: str) -> None:
        emit("prepare_plus", patch="aux")
        for stage, check, blocks in (
            ("prepare", "patch", ["aux"]),
            ("merge_zz", "zz", ["control", "aux", target]),
            ("split_zz", "patch", ["control", "aux", target]),
            ("merge_xx", "xx", ["control", "aux", target]),
            ("split_xx", "patch", ["control", "aux", target]),
        ):
            emit(
                "syndrome",
                d,
                stage=stage,
                checks=check,
                patches=blocks,
                rounds=d,
                register=prefix + "." + stage,
            )
        emit("read_z", patch="aux", register=prefix + ".aux")
        emit("decode_frame", inputs=prefix, target=target)

    def inject(kind: str, bit: str) -> None:
        if kind == "Y":
            emit("prepare_y", patch="resource")
        surgery("resource", kind)
        emit("read_z", patch="resource", register=kind + ".raw")
        emit("feedback", delay, raw=kind + ".raw", frame=kind, output=bit)

    if gate == "cx":
        emit("move", steps * d, patch="control", direction="out", steps=steps)
        surgery("target", "CX")
        emit("move", steps * d, patch="control", direction="back", steps=steps)
    elif gate in ("s", "t"):
        if gate == "t":
            emit("take_magic", patch="resource")
            emit("move", steps * d, patch="resource", direction="out", steps=steps)
            inject("A", "need_s")
            guard = "need_s"
        inject("Y", "need_z")
        emit("frame_z", condition="need_z")
    elif gate == "h":
        emit("transversal_h_rotate", patch="control")
        emit(
            "syndrome",
            d,
            stage="rotate",
            checks="patch",
            patches=["control"],
            rounds=d,
            register="H.rotate",
        )
    elif gate in ("i", "x", "y", "z"):
        emit("pauli_frame", 1, pauli=gate)
    else:
        raise ValueError("unknown lowered gate")
    return result


def _key(op: _Row) -> str:
    return f"{op['gate']}/{len(op['corridor'])}"


def _bind(ops: list[_Row], slots: int, levels: list[_Row]) -> None:
    free = [(0, i) for i in range(slots)]
    batch = -1
    lane = 0
    for op in ops:
        until, slot = heapq.heappop(free)
        if until > op["start"]:
            raise ValueError("no free workspace")
        heapq.heappush(free, (op["end"], slot))
        op.update(
            slot=slot,
            template=_key(op),
            wires=list(op["wires"]),
            corridor=list(op["corridor"]),
        )
        if op["gate"] == "t":
            top = levels[-1]
            index = (op["start"] - top["first_output"]) // top["period"]
            if index != batch:
                batch, lane = index, 0
            op.update(batch=batch, lane=lane)
            lane += 1


def compile_surgery_execution(source: object, report: _Row) -> _Row:
    """Rebuild a selected optimizer schedule and bind timed patch operations.

    Pass a Circuit or CircuitIR and the report from optimize_surgery_resources.
    The result is JSON serializable. Syndrome templates describe stabilizer
    supports and feedback registers, without hardware pulses or a live decoder.
    """
    choice = report.get("selected")
    if report.get("status") != "selected" or not choice:
        raise CapabilityError("a selected surgery design is required")
    dag, owners = _prepare(source)
    if report.get("schedule_identity", dag.schedule_identity) != dag.schedule_identity:
        raise ValueError("design belongs to another program")
    placement = choice["layout"]["placement"]
    layout, paths = _layout(dag, placement == "snake")
    d = choice["distance"]
    slots = choice["parallel_slots"]
    feedback = report["feedback_cycles"]
    if (
        type(d) is not int
        or d < 3
        or d % 2 != 1
        or type(slots) is not int
        or not 1 <= slots <= dag.program.n_wires
    ):
        raise ValueError("invalid distance or slot count")
    if type(feedback) is not int or feedback < 0:
        raise ValueError("invalid feedback cycles")
    caps = choice["attempt_limits"]
    fd = choice["factory_distances"]
    counts = choice["factory_counts"]
    demand = sum(g.name == "t" for g in dag.program)
    if (
        not len(caps) == len(fd) == len(counts)
        or bool(demand) != bool(caps)
        or any(type(v) is not int or v < 1 for seq in (caps, fd, counts) for v in seq)
        or any(v < 3 or v % 2 == 0 for v in fd)
    ):
        raise ValueError("invalid factory plan")
    levels = _pipeline(fd, counts, caps)
    timing = _schedule(
        dag, owners, _durations(d, feedback), slots, levels, True, paths, d
    )
    ops = timing.pop("operations")
    risk = _risk(
        levels, caps, timing["output_batches"], demand, report["raw_state_error"]
    )
    parts = _footprint(layout["width"] * layout["height"], d, slots, levels)
    exposure = timing["cycles"] * _tile_rate(parts, d, levels, report["physical_error"])
    error = exposure + risk["magic_error"] + risk["retry_exhaustion"]
    expected = dict(
        **timing,
        **risk,
        layout=layout,
        qubits=parts,
        physical_qubits=sum(parts.values()),
        tile_error=exposure,
        error_score=error,
        status="eligible",
    )
    if (
        any(choice.get(k) != v for k, v in expected.items())
        or report["logical_qubits"] != dag.program.n_wires
        or report["magic_states"] != demand
    ):
        raise ValueError("selected design does not match reconstructed schedule")
    if "operations" in choice and json.loads(
        json.dumps(choice["operations"])
    ) != json.loads(json.dumps(ops)):
        raise ValueError("trace differs from reconstructed schedule")
    if (
        not error <= report["error_budget"]
        or sum(parts.values()) > report["physical_qubit_budget"]
    ):
        raise ValueError("selected design exceeds budget")
    _bind(ops, slots, levels)
    templates = {}
    for op in ops:
        if op["template"] not in templates:
            templates[op["template"]] = _template(
                op["gate"], len(op["corridor"]), d, feedback
            )
    plan = dict(
        format="surgery.patch.v1",
        schedule_identity=dag.schedule_identity,
        logical_qubits=dag.program.n_wires,
        lowered_gates=len(ops),
        magic_states=demand,
        homes=[
            y * layout["width"] + x
            for x, y in _homes(dag.program.n_wires, placement == "snake")[2]
        ],
        raw_state_error=report["raw_state_error"],
        physical_error=report["physical_error"],
        error_budget=report["error_budget"],
        physical_qubit_budget=report["physical_qubit_budget"],
        distance=d,
        feedback_cycles=feedback,
        parallel_slots=slots,
        cycle_ns=report["cycle_ns"],
        **expected,
        templates=templates,
        check_sets=_checks(d),
        operations=ops,
        scope="Patch instructions with repeated syndrome rounds. Ideal bus, local frame decoding and reserved conditional branches. No pulse calibration.",
    )
    plan["validation"] = validate_surgery_execution(plan)
    return plan


def validate_surgery_execution(plan: _Row) -> _Row:
    """Check half-open reservations, magic-state supply and instruction timing."""
    d = plan["distance"]
    slots = plan["parallel_slots"]
    levels = plan["factory_levels"]
    n = plan["logical_qubits"]
    layout = plan["layout"]
    w, h = layout["width"], layout["height"]
    if (
        layout["placement"] not in ("row", "snake")
        or n < 1
        or not 1 <= slots <= n
        or d < 3
        or d % 2 == 0
    ):
        raise ValueError("invalid grid parameters")
    width, height, homes = _homes(n, layout["placement"] == "snake")
    if (width, height) != (w, h) or plan["homes"] != [y * w + x for x, y in homes]:
        raise ValueError("invalid home coordinates")
    caps = tuple(stage["attempt_limit"] for stage in levels)
    if any(k < 1 for k in caps) or bool(levels) != bool(plan["magic_states"]):
        raise ValueError("invalid factory capacity")
    pipeline = _pipeline(
        tuple(stage["distance"] for stage in levels),
        tuple(stage["lanes"] for stage in levels),
        caps,
    )
    expected = _risk(
        pipeline,
        caps,
        plan["output_batches"],
        plan["magic_states"],
        plan["raw_state_error"],
    )
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("invalid factory timing or output capacity")
    if plan["format"] != "surgery.patch.v1" or plan["check_sets"] != _checks(d):
        raise ValueError("invalid format or stabilizer supports")
    if (
        _footprint(w * h, d, slots, levels) != plan["qubits"]
        or sum(plan["qubits"].values()) != plan["physical_qubits"]
    ):
        raise ValueError("footprint mismatch")
    exposure = plan["cycles"] * _tile_rate(
        plan["qubits"], d, levels, plan["physical_error"]
    )
    score = exposure + plan["magic_error"] + plan["retry_exhaustion"]
    if (
        exposure != plan["tile_error"]
        or score != plan["error_score"]
        or score > plan["error_budget"]
        or plan["physical_qubits"] > plan["physical_qubit_budget"]
    ):
        raise ValueError("execution budget mismatch")
    prior: dict[int, int] = {}
    seen: set[int] = set()
    busy: dict[tuple[str, int], int] = {}
    used: set[tuple[int, int]] = set()
    active: list[int] = []
    checked: set[str] = set()
    peak = finish = previous = rounds = moves = feedback = 0
    for op in plan["operations"]:
        i, a, b = op["index"], op["start"], op["end"]
        if (
            any(type(x) is not int for x in (i, a, b))
            or i in seen
            or a < previous
            or b <= a
            or b > plan["cycles"]
        ):
            raise ValueError("invalid operation order or interval")
        previous = a
        seen.add(i)
        finish = max(finish, b)
        while active and active[0] <= a:
            heapq.heappop(active)
        heapq.heappush(active, b)
        peak = max(peak, len(active))
        for kind, limit, ids in (
            ("wire", n, op["wires"]),
            ("workspace", slots, [op["slot"]]),
            ("corridor", w * h, op["corridor"]),
        ):
            for j in ids:
                if (
                    type(j) is not int
                    or not 0 <= j < limit
                    or busy.get((kind, j), 0) > a
                ):
                    raise ValueError(f"invalid or overlapping {kind}")
                busy[kind, j] = b
        if len(op["wires"]) != (2 if op["gate"] == "cx" else 1):
            raise ValueError("invalid operands")
        for q in op["wires"]:
            if prior.get(q, -1) >= i:
                raise ValueError("wire order changed")
            prior[q] = i
        path = op["corridor"]
        if bool(path) != (op["gate"] in ("cx", "t")):
            raise ValueError("missing or unexpected route")
        if path:
            first = plan["homes"][op["wires"][0]]
            last = plan["homes"][op["wires"][-1]]
            if (
                abs(path[-1] - last) not in (1, w)
                or (op["gate"] == "cx" and abs(path[0] - first) not in (1, w))
                or (op["gate"] == "t" and path[0] >= w)
            ):
                raise ValueError("wrong route endpoint")
        for k, cell in enumerate(path):
            y, x = divmod(cell, w)
            if x % 2 and y % 2:
                raise ValueError("route crosses data")
            if k:
                v, u = divmod(path[k - 1], w)
                if abs(x - u) + abs(y - v) != 1:
                    raise ValueError("disconnected route")
        if op["gate"] == "t":
            batch, lane = op["batch"], op["lane"]
            top = levels[-1]
            if (
                (batch, lane) in used
                or not 0 <= lane < top["lanes"]
                or not 0 <= batch < top["batches"]
                or (a - top["first_output"]) // top["period"] != batch
            ):
                raise ValueError("unavailable magic state")
            used.add((batch, lane))
        key = _key(op)
        template = plan["templates"][key]
        if key not in checked:
            if template != _template(op["gate"], len(path), d, plan["feedback_cycles"]):
                raise ValueError("invalid instruction or feedback dependency")
            checked.add(key)
        if op["template"] != key or template[-1]["end"] != b - a:
            raise ValueError("template duration mismatch")
        for instruction in template:
            rounds += instruction.get("rounds", 0)
            moves += instruction.get("steps", 0)
            feedback += instruction["op"] == "feedback"
    if (
        seen != set(range(plan["lowered_gates"]))
        or len(used) != plan["magic_states"]
        or (max((batch for batch, _ in used), default=-1) + 1) != plan["output_batches"]
        or peak != plan["peak_parallel"]
        or finish != plan["cycles"]
        or moves != layout["transfer_steps"]
    ):
        raise ValueError("inconsistent schedule totals")
    return dict(
        gates=len(seen),
        peak_parallel=peak,
        magic_states=len(used),
        transfer_steps=moves,
        syndrome_rounds=rounds,
        feedback_events=feedback,
    )


def iter_surgery_instructions(plan: _Row) -> Iterator[_Row]:
    """Yield absolute events ordered by cycle, keeping repeated rounds compact."""

    validate_surgery_execution(plan)
    yield from _emit_instructions(plan)


def _emit_instructions(plan: _Row, *, retimed: bool = False) -> Iterator[_Row]:
    """Expand checked templates for either static or dispatched operations."""

    def events(op: _Row) -> Iterator[tuple[int, int, int, _Row]]:
        shift = 0
        for ins in plan["templates"][op["template"]]:
            start = op["start"] + ins["start"] + shift
            if retimed and ins["op"] == "feedback":
                shift += op.get("feedback_extension", {}).get(ins["frame"], 0)
            end = op["start"] + ins["end"] + shift
            event = dict(
                ins,
                start=start,
                end=end,
                gate_index=op["index"],
                slot=op["slot"],
                wires=op["wires"],
            )
            if ins["op"] == "move":
                home = plan["homes"][op["wires"][0]]
                route = op["corridor"]
                event["origin"] = (
                    route[-1]
                    if ins["direction"] == "back"
                    else ("bus" if op["gate"] == "t" else home)
                )
                event["destinations"] = (
                    route[-2::-1] + [home] if ins["direction"] == "back" else route
                )
                event["cycles_per_step"] = plan["distance"]
            if ins["op"] == "take_magic":
                event.update(batch=op["batch"], lane=op["lane"])
            yield start, op["start"], op["index"], event

    for _, _, _, event in heapq.merge(*(events(op) for op in plan["operations"])):
        yield event
