"""Contraction orders for nearest-neighbour sweeps and folded grids."""

from functools import lru_cache
from math import isqrt

from flagquantum.simulation.tensor_network.contraction import (
    _pair_steps_from_dynamic_path,
)
from flagquantum.simulation.tensor_network.models import (
    DEFAULT_WRITE_WEIGHT,
    PairContractionStep,
    TensorNetworkExpectationPlan,
)

_Rect = tuple[int, int, int, int]
_GENERAL_NODE_LIMIT = 2048
_SWEEP_NODE_LIMIT = 3072


class _LiveOperands:
    """Map append-only operand slots to positions in the shrinking live list."""

    def __init__(self, leaves: int) -> None:
        self._next = leaves
        self._live = (1 << leaves) - 1
        self.pairs: list[tuple[int, int]] = []

    def merge(self, left: int, right: int) -> int:
        # Both positions refer to the same list before the contraction.
        # Count live slots below each operand, then append the result.
        a, b = 1 << left, 1 << right
        live = self._live
        if left == right or not (live & a and live & b):
            raise ValueError("contraction requires two live operands")
        self.pairs.append(((live & (a - 1)).bit_count(), (live & (b - 1)).bit_count()))
        slot = self._next
        self._next += 1
        self._live = (live ^ a ^ b) | (1 << slot)
        return slot


def diagonal_sweep(
    plan: TensorNetworkExpectationPlan,
) -> tuple[PairContractionStep, ...]:
    """Propose a path without changing operands or assuming any gate values.

    A two-site sweep passes a qubit from gate i to gate i-1 in the
    following layer. Grouping gates by (qubit index + layer) modulo the width
    puts that bond inside one column. Fold the conjugate half in reverse
    order across the observable. The caller scores the actual bonds and
    compares the sliced candidate with the existing plan.
    """
    width = plan.n_qubits
    if width < 2:
        return ()
    # Each half starts with one initial tensor per qubit. Each layer has
    # a row of single-site gates and then a row of neighbouring pairs.
    layers, remainder = divmod(len(plan.nodes) - 3 * width - 1, 4 * width)
    if remainder or not 1 <= layers <= 8 or width <= 2 * layers:
        return ()
    half = (2 * layers + 1) * width
    columns: list[list[tuple[int, int]]] = [[] for _ in range(width)]
    for index, node in enumerate(plan.nodes):
        side, offset = divmod(index, half)
        rank = sum(d == 2 for d in node.tensor.shape)
        if side == 2:
            # The identity joins the batch axes. The closing pair of
            # each sweep supplies both qubit zero and the last qubit.
            if rank != (0 if offset == 0 else 2):
                return ()
            column = (offset - 1 if offset > 1 else width - 1) + layers - 1
            depth = layers
        else:
            row, wire = divmod(offset, width)
            layer = max(0, (row - 1) // 2)
            if row and row % 2 == 0:
                if rank != 4:
                    return ()
                if wire and set(node.labels).isdisjoint(plan.nodes[index - 1].labels):
                    return ()
                column = wire + layer
            else:
                if rank != (2 if row else 1):
                    return ()
                column = max(wire - 1, 0) + layer
            depth = layer if not side else 2 * layers - layer
        # Start just beyond the columns containing the wrap-around bonds.
        columns[(column - layers) % width].append((depth, index))

    active = _LiveOperands(len(plan.nodes))

    def merge(indices: list[int]) -> int:
        left = indices[0]
        for right in indices[1:]:
            left = active.merge(left, right)
        return left

    # Bound local blocks so a full column need not expose all incoming
    # and outgoing bonds at once. Tree refinement can regroup these pairs.
    carry = merge([i for _, i in sorted(columns[0])])
    for column_nodes in columns[1:]:
        ids = [i for _, i in sorted(column_nodes)]
        carry = merge(
            [carry] + [merge(ids[j : j + 16]) for j in range(0, len(ids), 16)]
        )
    return _pair_steps_from_dynamic_path(plan.nodes, plan.output_labels, active.pairs)


def _partition_cells(
    plan: TensorNetworkExpectationPlan,
    cells: list[list[int]],
    side: int,
    active: _LiveOperands,
) -> None:
    """Rank rectangular splits by peak boundary and estimated work."""
    labels: dict[int, int] = {}
    masks = []
    for cell in cells:
        mask = 0
        for i in cell:
            for label, dim in zip(
                plan.nodes[i].labels, plan.nodes[i].tensor.shape, strict=True
            ):
                if dim > 1:
                    mask |= 1 << labels.setdefault(label, len(labels))
        masks.append(mask)
    output = sum(1 << labels[k] for k in plan.output_labels if k in labels)
    splits: dict[_Rect, tuple[_Rect, _Rect]] = {}

    @lru_cache(None)
    def solve(box: _Rect) -> tuple[int, int, int]:
        a, b, c, d = box
        inside, outside = 0, output
        for i, mask in enumerate(masks):
            r, s = divmod(i, side)
            if a <= r < b and c <= s < d:
                inside |= mask
            else:
                outside |= mask
        boundary = inside & outside
        width = boundary.bit_count()
        if b - a == d - c == 1:
            return width, 0, boundary
        options = [((a, j, c, d), (j, b, c, d)) for j in range(a + 1, b)]
        options.extend(((a, b, c, j), (a, b, j, d)) for j in range(c + 1, d))

        def score(pair: tuple[_Rect, _Rect]) -> tuple[int, int]:
            p, x, left = solve(pair[0])
            q, y, right = solve(pair[1])
            return max(p, q, width), x + y + (1 << (left | right).bit_count()) + (
                DEFAULT_WRITE_WEIGHT << width
            )

        splits[box] = min(options, key=score)
        return (*score(splits[box]), boundary)

    def build(box: _Rect) -> int:
        if box in splits:
            left, right = splits[box]
            return active.merge(build(left), build(right))
        cell = cells[box[0] * side + box[2]]
        root = cell[0]
        for i in cell[1:]:
            root = active.merge(root, i)
        return root

    region = (0, side, 0, side)
    solve(region)
    build(region)
    solve.cache_clear()


def paired_row_sweep(
    plan: TensorNetworkExpectationPlan,
    *,
    chain: bool = False,
    partition: bool = False,
    column_first: bool = False,
) -> tuple[PairContractionStep, ...]:
    """Group adjacent chain sites or columns within each pair of grid rows.

    The cone binder orders single-site gates before fused gates. Recover
    qubit positions in ascending output-label order, then group the ket,
    bra and traced targets together. Positions only propose a pair order.
    Contractions and their scores always use the original labels.
    """
    width = plan.n_qubits
    side = width if chain else isqrt(width)
    nodes = plan.nodes
    if side < 2 or (chain and side % 2) or (not chain and side * side != width):
        return ()
    split = next(
        (i for i, node in enumerate(nodes) if node.name == "batch_identity"), -1
    )
    half, rem = divmod(split, 2)
    if (
        rem
        or half <= width
        or not any(node.name.startswith("target:ket:") for node in nodes[split:])
    ):
        return ()
    prepared = [i for i in range(half) if nodes[i].name.endswith(":prepared")]
    positions = list(range(half))
    wire: dict[int, int] = {}
    if prepared:
        if (
            side % 2
            or len(prepared) * 2 != width
            or any(
                nodes[i].tensor.shape != (1, 2, 2) or len(nodes[i].labels) != 3
                for i in prepared
            )
        ):
            return ()
        for j, i in enumerate(prepared):
            _, a, b = nodes[i].labels
            wire[a], wire[b] = 2 * j, 2 * j + 1
            positions[i] = 2 * j
    else:
        if any(node.tensor.shape != (1, 2) for node in nodes[:width]):
            return ()
        wire = {node.labels[-1]: i for i, node in enumerate(nodes[:width])}
    ports: dict[int, int] = {}
    crossing = any(node.name.endswith(":crossing") for node in nodes[:half])

    def order(i: int) -> int:
        labels = nodes[i].labels
        if crossing and len(labels) == 3 and nodes[i].tensor.shape[0] != 1:
            return labels[0]
        return max(labels, default=-1)

    first = 0 if prepared else width
    for i in sorted(range(first, half), key=order):
        if prepared and nodes[i].name.endswith(":prepared"):
            continue
        labels = nodes[i].labels
        if len(labels) == 4:
            a, b, x, y = labels
            if x not in wire or y not in wire:
                return ()
            wire[a], wire[b] = wire[x], wire[y]
        elif len(labels) == 3:
            if nodes[i].tensor.shape[0] == 1:
                _, a, x = labels
            else:
                a, x, _ = labels
            if x not in wire:
                return ()
            wire[a] = wire[x]
            if nodes[i].tensor.shape[0] != 1:
                ports[labels[2]] = wire[x]
        else:
            return ()
        positions[i] = wire[a]

    slots = positions * 2 + [0]
    for node in nodes[split + 1 :]:
        if len(node.labels) == 2:
            position = wire.get(node.labels[1])
        elif len(node.labels) == 3:
            key = node.labels[0]
            position = ports.get(key, wire.get(key))
        else:
            return ()
        if position is None:
            return ()
        slots.append(position)
    # The final unpaired row still contributes one group per column.
    groups = width // 2 if chain else ((side + 1) // 2) * side
    columns: list[list[int]] = [[] for _ in range(groups)]
    for i, slot in enumerate(slots):
        row, col = divmod(slot, side)
        columns[slot // 2 if chain else (row // 2) * side + col].append(i)
    active = _LiveOperands(len(nodes))

    def merge(group: list[int]) -> int:
        first = group[0]
        for other in group[1:]:
            first = active.merge(first, other)
        return first

    if chain:
        if not prepared or not all(columns):
            return ()
        for column in columns:
            column.sort(key=slots.__getitem__)
    elif prepared:
        # Keep each qubit together and alternate the leading column of
        # successive 2x2 cells. Snake across row pairs so the next cell
        # touches the previous one even at a row boundary.
        for column in columns:
            column.sort(key=slots.__getitem__)
        cells: list[list[int]] = []
        for i in range(0, len(columns), 2):
            left, right = columns[i : i + 2]
            if (i // 2) % 2:
                left, right = right, left
            cells.append(left + right)
        stride = side // 2
        if partition:
            _partition_cells(plan, cells, stride, active)
            return _pair_steps_from_dynamic_path(
                nodes, plan.output_labels, active.pairs
            )
        if column_first:
            # Start at the top right. Entering cells from the other axis
            # can close the last CX matching before the next row opens.
            cells = [
                cells[row * stride + col]
                for col in reversed(range(stride))
                for row in range(stride)
            ]
        for i in range(stride, len(cells), side):
            cells[i : i + stride] = reversed(cells[i : i + stride])
        columns = cells
    elif crossing:
        for column in columns:
            column.sort(key=lambda i: len(nodes[i].labels))
    merge([merge(column) for column in columns])
    return _pair_steps_from_dynamic_path(nodes, plan.output_labels, active.pairs)
