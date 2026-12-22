"""Select a bounded exact bipartition of a literal real circuit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR
import json
from dataclasses import dataclass
from functools import lru_cache

Step = tuple[int, int, int, str, int]
Runs = tuple[tuple[Step, int], ...]
MetadataItems = tuple[tuple[dict[str, Any], tuple[tuple[str, Any], ...]], ...]


@dataclass(frozen=True)
class Cut:
    split: int
    paths: int
    # Side, target mask, control mask, mode, rotation ordinal.
    steps: tuple[Step, ...]
    complex_path: bool = False
    tail: int = 0


def select(ir: CircuitIR, *, wide: bool = False) -> Cut | None:
    if (
        not 24 <= ir.n_wires <= 30
        or ir.measurements
        or ir.observables
        or not 1 <= len(ir.instructions) <= 256
    ):
        return None
    topology = []
    n = ir.n_wires
    for g in ir.instructions:
        if g.matrix is not None or g.metadata:
            return None
        if g.name == "ry" and len(g.wires) == 1:
            angle = g.params.get("theta")
            if (
                len(g.params) != 1
                or type(angle) not in (float, int)
                or angle is None
                or not abs(angle) <= 1e6
            ):
                return None
        elif (
            g.name != "cx" or len(g.wires) != 2 or g.params or g.wires[0] == g.wires[1]
        ):
            return None
        wires = tuple(g.wires)
        if not 0 <= wires[0] < n or (len(wires) == 2 and not 0 <= wires[1] < n):
            return None
        topology.append(wires)
    plan = _choose(ir.n_wires, tuple(topology))
    if plan is None and wide:
        return _choose(ir.n_wires, tuple(topology), True)
    return plan


@lru_cache(maxsize=128)
def _choose(
    n: int, topology: tuple[tuple[int, ...], ...], wide: bool = False
) -> Cut | None:
    # Bit i denotes gate i. A CX crosses an interval exactly when the
    # interval contains one endpoint. Prefix XOR preserves repeated gates.
    endpoints = [0] * (n + 1)
    targets = [0] * (n + 1)
    rotations = False
    for i, wires in enumerate(topology):
        bit = 1 << i
        targets[wires[-1] + 1] |= bit
        if len(wires) == 1:
            rotations = True
        else:
            endpoints[wires[0] + 1] |= bit
            endpoints[wires[1] + 1] |= bit
    if not rotations:
        return None
    for i in range(n):
        endpoints[i + 1] ^= endpoints[i]
        targets[i + 1] |= targets[i]

    best = score = None
    limit = 1 << (n + 2 if wide else n)
    for split in range(max(10, n - 16), min(16, n - 10) + 1):
        left, right = 1 << split, 1 << (n - split)
        total = left + right
        for start in (range(1, n - split - 3) if wide else (0,)):
            stop = start + split
            cross = endpoints[stop] ^ endpoints[start]
            count = cross.bit_count()
            if count > (8 if wide else 4):
                continue
            paths = 1 << count
            if wide and score is not None and (paths, total) > score[:2]:
                continue
            # Each crossing doubles subsequent traffic. Charge its target
            # before doubling. Extra crossing costs sum to (paths - 1) * total.
            cost = (2 * paths - 1) * total
            local = targets[stop] ^ targets[start]
            begin = 0
            weight = 1
            while True:
                end = (cross & -cross).bit_length() if cross else len(topology)
                hits = ((local >> begin) & ((1 << (end - begin)) - 1)).bit_count()
                cost += weight * (hits * left + (end - begin - hits) * right)
                if not cross:
                    break
                begin = end
                weight *= 2
                cross &= cross - 1
            price = (paths, total, cost) if wide else (cost,)
            if cost <= limit and (score is None or price < score):
                score = price
                best = split, start, paths
    if best is None:
        return None

    split, start, paths = best
    order = (*range(start, start + split), *range(start), *range(start + split, n))
    sides = [0] * n
    masks = [0] * n
    for pos, wire in enumerate(order):
        sides[wire] = int(pos >= split)
        masks[wire] = 1 << ((split if pos < split else n) - pos - 1)
    steps = []
    ordinal = 0
    for wires in topology:
        c, t = wires[0], wires[-1]
        side = sides[t]
        if len(wires) == 1:
            steps.append((side, masks[t], 0, "ry", ordinal))
            ordinal += 1
        elif sides[c] == side:
            steps.append((side, masks[t], masks[c], "cx", 0))
        else:
            steps.append((1 - side, masks[c], 0, "project", 0))
            steps.append((side, masks[t], 0, "branch", 0))
    return Cut(split, paths, tuple(steps), tail=(n - start - split if wide else 0))


def product_prefix(runs: Runs, left: int, right: int) -> Runs:
    """Replace a complete initial RY layer and optional local CX chains."""
    index = 0
    for side, size in enumerate((left, right)):
        remaining = size
        while remaining:
            if index == len(runs):
                return runs
            (s, bit, _, mode, ordinal), width = runs[index]
            if (
                s != side
                or mode != "ry"
                or width > remaining
                or bit != 1 << (remaining - 1)
                or ordinal != (left if side else 0) + size - remaining
            ):
                return runs
            remaining -= width
            index += 1
    prefix = []
    for side, size in enumerate((left, right)):
        mask = 0
        if index < len(runs):
            (s, bit, _, mode, _), width = runs[index]
            if s == side and mode == "cx" and width > 1:
                mask = 2 * bit - (bit >> (width - 1))
                index += 1
        prefix.append(((side, size, mask, "init", left if side else 0), 1))
    return tuple(prefix) + runs[index:]


@lru_cache(maxsize=128)
def fuse_steps(steps: tuple[Step, ...], *, complex_runs: bool = False) -> Runs:
    """Fuse descending bit runs without reordering gates across barriers."""
    runs = []
    i = 0
    while i < len(steps):
        side, bit, control, mode, ordinal = steps[i]
        j = i + 1
        while j < len(steps):
            s, b, c, op, index = steps[j]
            if s != side or op != mode or b << (j - i) != bit:
                break
            if (
                mode == "ry"
                and j - i < 4
                and index == ordinal + j - i
                or (
                    complex_runs
                    and mode == "rotation"
                    and j - i < 5
                    and index == ordinal + j - i
                )
                or mode == "cx"
                and control == bit * 2
                and c == b * 2
            ):
                j += 1
            else:
                break
        runs.append((steps[i], j - i))
        i = j
    return tuple(runs)


def _metadata_items(metadata: object, program: tuple[object, ...]) -> MetadataItems:
    """Remember only bounded trees of plain dictionaries and JSON scalars."""
    if type(metadata) is not dict or not program:
        return ()
    todo = [metadata]
    seen = set()
    groups: list[tuple[dict[str, Any], tuple[tuple[str, Any], ...]]] = []
    while todo:
        mapping = todo.pop()
        if id(mapping) in seen or len(mapping) > 32 or len(groups) == 8:
            return ()
        seen.add(id(mapping))
        items = tuple(mapping.items())
        for key, value in items:
            if type(key) is not str:
                return ()
            if type(value) is dict:
                todo.append(value)
            elif value is not None and type(value) not in (bool, int, float, str):
                return ()
        groups.append((mapping, items))
    try:
        if json.dumps(metadata, sort_keys=True, allow_nan=False) != program[4]:
            return ()
    except (TypeError, ValueError, OverflowError):
        return ()
    return tuple(groups)


@dataclass(frozen=True)
class ProductSnapshot:
    """One validated IR and a detached snapshot of its mutable gate inputs."""

    source: CircuitIR
    plan: Cut
    program: tuple[object, ...]
    empty_inputs: tuple[dict[str, Any], ...]
    rotations: tuple[tuple[dict[str, Any], float], ...]
    metadata_items: MetadataItems = ()

    @classmethod
    def create(
        cls, ir: CircuitIR, plan: Cut, program: tuple[object, ...]
    ) -> ProductSnapshot | None:
        # Only standard frozen IR nodes with ordinary parameter dictionaries.
        from flagquantum.core.ir.circuit import CircuitIR, Instruction

        if type(ir) is not CircuitIR:
            return None
        # Standard frozen nodes retain the same dictionary objects. Check
        # their contents on every replay, without walking all gate fields.
        empty_inputs = []
        rotations = []
        for gate in ir.instructions:
            if (
                type(gate) is not Instruction
                or type(gate.params) is not dict
                or type(gate.metadata) is not dict
                or gate.matrix is not None
            ):
                return None
            empty_inputs.append(gate.metadata)
            if gate.params:
                angle = gate.params.get("theta")
                if (
                    angle is None
                    or len(gate.params) != 1
                    or type(angle) not in (float, int)
                ):
                    return None
                rotations.append((gate.params, angle))
            else:
                empty_inputs.append(gate.params)
        return cls(
            ir,
            plan,
            program,
            tuple(empty_inputs),
            tuple(rotations),
            _metadata_items(ir.metadata, program),
        )

    def validated_structure(self, program: object) -> CircuitIR | None:
        """Reuse only the qubit bounds check on the identical frozen IR."""
        from flagquantum.circuit import Circuit

        if type(program) is Circuit:
            program = program.to_ir()
        # CircuitIR.validate checks only immutable qubit tuples and the qubit count.
        # Mutable gate dictionaries still go through matches before graph use.
        return self.source if program is self.source else None

    def matches(self, ir: CircuitIR | None) -> bool:
        # The IR and qubit tuples are frozen, but params and metadata are not.
        # Exact identity is conservative for replaced floats, including signed zero.
        if ir is not self.source or any(self.empty_inputs):
            return False
        for params, angle in self.rotations:
            if len(params) != 1 or params.get("theta") is not angle:
                return False
        # Check identity rather than equality (False and 0 compare equal).
        # The fallback preserves JSON semantics for edits and other containers.
        groups = self.metadata_items
        if groups and ir.metadata is groups[0][0]:
            for mapping, items in groups:
                if len(mapping) != len(items):
                    break
                for (k, v), (key, value) in zip(mapping.items(), items, strict=True):
                    if k is not key or v is not value:
                        break
                else:
                    continue
                break
            else:
                return True
        try:
            return (
                json.dumps(ir.metadata, sort_keys=True, allow_nan=False)
                == self.program[4]
            )
        except (TypeError, ValueError, OverflowError):
            return False


def window_masks(plan: Cut, world: int, n: int) -> tuple[int, int] | None:
    """Find two independent output parities selecting the last two path bits."""
    if (
        not plan.tail
        or plan.complex_path
        or plan.paths not in (128, 256)
        or world not in (8, 16)
        or (1 << (n - plan.split)) // world < 128
    ):
        return None
    # Each branch doubles the live rows, putting child paths after parents.
    # The last projection must be on the middle factor, the previous one
    # on the outer factor. Follow their supports through the remaining gates.
    masks = [0, 0]
    side = 0
    for i in range(len(plan.steps) - 1, -1, -1):
        s, bit, _, kind, _ = plan.steps[i]
        if kind != "project":
            continue
        if (
            s != side
            or i + 1 == len(plan.steps)
            or plan.steps[i + 1][3] != "branch"
            or plan.steps[i + 1][0] == s
        ):
            return None
        mask = bit
        for target_side, target, control, mode, _ in plan.steps[i + 1 :]:
            if target_side != s or not mask & target:
                continue
            if mode != "cx":
                # A rotation or conditional flip on the support can mix
                # the sectors or couple their labels. Keep the full sum.
                return None
            mask ^= control
        masks[s] = mask
        if side == 1:
            # Do not depend on rank bits when grouping local columns.
            if mask % world or (1 << plan.tail) // world < 2:
                return None
            return masks[0], mask // world
        side = 1
    return None
