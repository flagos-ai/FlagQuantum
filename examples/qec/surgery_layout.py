"""Place static protocol plans and route patch transfers on a finite tile grid."""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.qec.surgery_plan import _compile, _load_machine
from flagquantum.core.ir import CircuitIR
from flagquantum.errors import CapabilityError
from flagquantum.qec.resources.error_model import SurfaceCodeScheme

_Cell = tuple[int, int]


@dataclass(frozen=True)
class _Grid:
    width: int
    blocked: frozenset[_Cell] = frozenset()

    @property
    def homes(self) -> tuple[_Cell, ...]:
        return tuple((2 * i + 1, 1) for i in range(self.width))

    @property
    def cells(self) -> set[_Cell]:
        return {
            (x, y) for x in range(2 * self.width + 1) for y in range(3)
        } - self.blocked


def _path(start: _Cell, end: _Cell, allowed: set[_Cell]) -> list[_Cell]:
    """Shortest four-neighbor path, with deterministic tie breaking."""
    if start not in allowed or end not in allowed:
        return []
    queue = deque([start])
    parents = {start: start}
    while queue:
        x, y = cell = queue.popleft()
        if cell == end:
            route = [cell]
            while route[-1] != start:
                route.append(parents[route[-1]])
            return route[::-1]
        for other in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if other in allowed and other not in parents:
                parents[other] = cell
                queue.append(other)
    return []


def _options(
    grid: _Grid, op: dict[str, Any], busy: set[_Cell]
) -> Iterator[tuple[_Cell | None, list[_Cell], list[_Cell]]]:
    name = op["opcode"]
    data = [grid.homes[w] for w in op["wires"]]
    if busy.intersection(data):
        return
    free = grid.cells - set(grid.homes) - busy
    x, _ = data[0]
    if name not in ("s", "cx", "t"):
        yield None, [], data
        return
    for direction in (1, -1):
        aux = (x, 1 + direction)
        if aux not in free:
            continue
        if name == "s":
            yield aux, [], data + [aux]
            continue
        # The canonical ZZ seam is below the control. The XX seam is
        # left of the auxiliary. A half turn gives the second orientation.
        pad = (x - direction, 1 + direction)
        start = data[1] if name == "cx" else (0, 1)
        path = _path(start, pad, (free - {aux}) | set(data[1:]))
        if path:
            yield aux, path, sorted(set(data + [aux] + path))


def _route(plan: dict[str, Any], grid: _Grid) -> list[dict[str, Any]]:
    if plan["resources"] is None:
        raise CapabilityError(
            f"infeasible source schedule: {plan['estimate']['infeasibility']}"
        )
    if grid.width != plan["source"]["n_wires"] or not set(grid.homes) <= grid.cells:
        raise CapabilityError("data patch placement unavailable")
    if any(not (0 <= x <= 2 * grid.width and 0 <= y < 3) for x, y in grid.blocked):
        raise ValueError("blocked cell outside grid")
    machine = _load_machine(plan["estimate"]["assumptions"])
    stock = machine.initial_inventory
    produced = 0
    last_take = 0
    ends: dict[int, int] = {}
    routed = []
    for op in plan["steps"]:
        # Keep original scheduled starts as release times. Preserve T order
        # while recomputing the actual finite inventory after spatial delays.
        earliest = max([op["start"]] + [ends[i] for i in op["predecessors"]])
        is_t = op["opcode"] == "t"
        if is_t:
            earliest = max(earliest, last_take)
            if not stock:
                earliest = max(
                    earliest,
                    machine.factory_startup + (produced + 1) * machine.factory_period,
                )
        ready = earliest
        candidates = []
        while not candidates:
            occupied = set()
            for prior in routed:
                if prior["end"] > ready:
                    occupied.update(prior["cells"])
            for aux, path, cells in _options(grid, op, occupied):
                hops = max(len(path) - 1, 0) * (1 if is_t else 2)
                candidates.append((hops, aux, path, cells))
            if not candidates:
                later = [prior["end"] for prior in routed if prior["end"] > ready]
                if not later:
                    raise CapabilityError(f"no route for step {op['index']}")
                ready = min(later)
        hops, aux, path, cells = min(candidates, key=lambda option: option[0])
        end = ready + op["end"] - op["start"] + hops
        ends[op["index"]] = end
        inventory = None
        if is_t:
            batches = max(
                0, (ready - machine.factory_startup) // machine.factory_period
            )
            available = stock + (batches - produced) * machine.factory_count
            stock = min(available, machine.inventory_capacity) - 1
            if stock < 0:
                raise RuntimeError("routed injection exhausted inventory")
            inventory = {"after": stock, "discarded": available - stock - 1}
            produced, last_take = batches, ready
        routed.append(
            dict(
                index=op["index"],
                opcode=op["opcode"],
                wires=op["wires"],
                start=ready,
                end=end,
                space_wait=ready - earliest,
                auxiliary=aux,
                path=path,
                cells=cells,
                hops=hops,
                inventory=inventory,
            )
        )
    return sorted(routed, key=lambda row: (row["start"], row["index"]))


def _layout(
    plan: dict[str, Any],
    *,
    physical_error: float = 1e-4,
    budget: float = 0.05,
    blocked: frozenset[_Cell] = frozenset(),
) -> dict[str, Any]:
    scheme = SurfaceCodeScheme.gidney_fowler()
    if not 0 <= physical_error < scheme.error_rate_threshold or not 0 < budget < 1:
        raise ValueError("require subthreshold nonnegative noise and a budget in (0,1)")
    grid = _Grid(plan["source"]["n_wires"], blocked)
    rows = _route(plan, grid)
    duration = max((r["end"] for r in rows), default=0)
    machine = _load_machine(plan["estimate"]["assumptions"])
    tiles = len(grid.cells)
    fixed = (
        machine.factory_count * machine.factory_physical_qubits
        + machine.inventory_capacity * machine.storage_physical_qubits_per_state
    )
    distances = []
    for d in range(3, 64, 2):
        cycles = duration * d
        exposure = tiles * cycles
        bound = exposure * scheme.logical_error_rate(d, physical_error)
        qubits = tiles * scheme.physical_qubits(d) + fixed
        distances.append(
            dict(
                distance=d,
                cycles=cycles,
                physical_qubits=qubits,
                modeled_union_bound=bound,
            )
        )
        if bound <= budget:
            if (
                machine.physical_qubit_budget is not None
                and qubits > machine.physical_qubit_budget
            ):
                raise CapabilityError("routed footprint exceeds physical qubit budget")
            break
    else:
        raise CapabilityError("no distance through 63 meets the requested budget")
    return dict(
        assumptions=plan["estimate"]["assumptions"],
        source=plan["source"],
        grid=[2 * grid.width + 1, 3],
        homes=grid.homes,
        blocked=sorted(blocked),
        factory_port=[0, 1],
        operations=rows,
        completion=duration,
        physical_error=physical_error,
        storage_budget=budget,
        candidates=distances,
        selected=distances[-1],
        gate_export_supported=d == 3,
        scope="Conservative tile storage model, d cycles per tick or hop. Factory and external inventory footprints fixed. No logical operation or injection error guarantee. Template coupling inside adjacent tiles assumed.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="JSON from examples.qec.surgery_plan")
    parser.add_argument("--physical-error", type=float, default=1e-4)
    parser.add_argument("--storage-budget", type=float, default=0.05)
    parser.add_argument(
        "--blocked", type=int, nargs=2, action="append", default=[], metavar=("X", "Y")
    )
    parser.add_argument(
        "--emit", type=Path, help="New JSON file for distance-three Stim fragments"
    )
    args = parser.parse_args()
    saved = json.loads(args.plan.read_text(encoding="utf-8"))
    plan = _compile(
        CircuitIR.from_dict(saved["source"]),
        _load_machine(saved["estimate"]["assumptions"]),
    )
    layout = _layout(
        plan,
        physical_error=args.physical_error,
        budget=args.storage_budget,
        blocked=frozenset((x, y) for x, y in args.blocked),
    )
    if args.emit:
        from examples.qec.surgery_tiles import _emit

        payload = json.dumps(_emit(layout), indent=2, allow_nan=False)
        with args.emit.open("x", encoding="utf-8") as f:
            f.write(payload + "\n")
    print(json.dumps(layout, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
