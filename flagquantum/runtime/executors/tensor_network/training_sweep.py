"""Diagonal contraction order for repeated nearest-neighbour sweeps."""

from flagquantum.simulation.tensor_network.contraction import (
    _pair_steps_from_dynamic_path,
)
from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkExpectationPlan,
)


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

    A two-site sweep passes a wire from gate i to gate i-1 in the
    following layer. Grouping gates by (wire + layer) modulo the width
    puts that bond inside one column. Fold the conjugate half in reverse
    order across the observable. The caller scores the actual bonds and
    compares the sliced candidate with the existing plan.
    """
    width = plan.n_qubits
    if width < 2:
        return ()
    # Each half starts with one initial tensor per wire. Each layer has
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
            # each sweep supplies both wire zero and the last wire.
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
