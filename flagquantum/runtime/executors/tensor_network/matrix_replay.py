"""Batch independent replay pairs by matrix dimensions across DAG levels."""

from collections import Counter
from collections.abc import Callable
from typing import NamedTuple

import torch

from .compiled_execution import _compile_validated_forward
from .cpu_pair import _adjoint_product, _inverse, _Layout, _layout, _tape_product
from .distributed_dag import DistributedTNContractionDAG
from .reverse_dag import DistributedTNReverseDAG, DistributedTNReverseRecord


class _Pair(NamedTuple):
    record: DistributedTNReverseRecord
    layout: _Layout
    flip: bool
    left: tuple[int, ...]
    right: tuple[int, ...]


_Shape = tuple[int, int, int, int]


class MatrixBatch(NamedTuple):
    shape: _Shape
    pairs: tuple[_Pair, ...]


def split_large_matrix_batches(
    batches: tuple[MatrixBatch, ...],
) -> tuple[MatrixBatch, ...]:
    """Avoid packing large complex128 operands and output cotangents."""
    result: list[MatrixBatch] = []
    for batch in batches:
        g, m, k, n = batch.shape
        # Above 1 MiB per matrix the copies can cost more than separate
        # launches. Pairs in a batch are independent in both directions.
        if len(batch.pairs) > 1 and g * max(m * k, k * n, m * n) > 65536:
            result.extend(MatrixBatch(batch.shape, (pair,)) for pair in batch.pairs)
        else:
            result.append(batch)
    return tuple(result)


def _ordered(shape: tuple[int, ...], axes: tuple[int, ...] | None) -> tuple[int, ...]:
    return shape if axes is None else tuple(shape[i] for i in axes)


def plan_matrix_batches(
    dag: DistributedTNContractionDAG, reverse: DistributedTNReverseDAG
) -> tuple[MatrixBatch, ...]:
    """Accept only validated, single-use binary trees with matching adjoints."""
    values = {v.value_id: v for v in dag.values}
    if reverse.forward_dag_identity != dag.identity or any(
        d not in (1, 2) for v in dag.values for d in v.shape
    ):
        return ()
    operations = {op.operation_id: op for op in dag.operations}
    records = {r.forward_operation_id: r for r in reverse.records}
    if len(records) != len(reverse.records) or records.keys() != operations.keys():
        return ()
    remaining = set(values)
    remaining.remove(dag.output_value_id)
    schedule = _compile_validated_forward(dag)
    batches: list[MatrixBatch] = []
    for stage in schedule.stages:
        groups: dict[_Shape, list[_Pair]] = {}
        for bucket in stage:
            a, b = operations[bucket.operation_ids[0]].input_value_ids
            left, right = values[a].shape, values[b].shape
            layout = _layout(bucket.equation, torch.Size(left), torch.Size(right))
            if layout is None:
                return ()
            g, m, k = layout.lhs
            n = layout.rhs[2]
            # B.T @ A.T shares a batch with the opposite orientation.
            # Leave large products in the original BLAS orientation.
            flip = m > n and max(m, n, k) <= 128
            shape = (g, n, k, m) if flip else (g, m, k, n)
            pairs = groups.setdefault(shape, [])
            for key in bucket.operation_ids:
                op = operations[key]
                record = records[key]
                a, b = op.input_value_ids
                if (
                    a == b
                    or a not in remaining
                    or b not in remaining
                    or record.input_value_ids != op.input_value_ids
                    or record.output_value_id != op.output_value_id
                    or record.output_labels != op.output_labels
                    or record.left_labels != values[a].labels
                    or record.right_labels != values[b].labels
                ):
                    return ()
                remaining.remove(a)
                remaining.remove(b)
                pairs.append(
                    _Pair(
                        record,
                        layout,
                        flip,
                        _ordered(left, layout.left),
                        _ordered(right, layout.right),
                    )
                )
        batches.extend(
            MatrixBatch(shape, tuple(pairs)) for shape, pairs in groups.items()
        )
    if remaining or len(batches) >= schedule.kernel_launch_count:
        return ()
    return _ready_batches(batches)


def _ready_batches(batches: list[MatrixBatch]) -> tuple[MatrixBatch, ...]:
    """Delay partial batches until more independent pairs become available.

    The original levels give a topological order. Each output feeds at most
    one consumer, so releasing a product can unblock only that pair.
    """
    ready: dict[_Shape, list[_Pair]] = {}
    consumer: dict[str, tuple[_Shape, _Pair]] = {}
    pending: dict[str, int] = {}
    remaining: Counter[_Shape] = Counter()
    depth: dict[str, int] = {}
    totals: Counter[_Shape] = Counter()
    for shape, pairs in batches:
        remaining[shape] += len(pairs)
        for pair in pairs:
            key = pair.record.output_value_id
            parents = [v for v in pair.record.input_value_ids if v in depth]
            depth[key] = 1 + max((depth[v] for v in parents), default=0)
            totals[shape] += depth[key]
            pending[key] = len(parents)
            if not parents:
                ready.setdefault(shape, []).append(pair)
            for parent in parents:
                consumer[parent] = shape, pair

    mean_depth = {s: totals[s] / count for s, count in remaining.items()}

    def priority(shape: _Shape) -> tuple[float, float]:
        # Prefer the largest ready fraction, breaking ties toward the leaves.
        return -len(ready[shape]) / remaining[shape], mean_depth[shape]

    result: list[MatrixBatch] = []
    while ready:
        shape = min(ready, key=priority)
        pairs = tuple(ready.pop(shape))
        remaining[shape] -= len(pairs)
        result.append(MatrixBatch(shape, pairs))
        for pair in pairs:
            target = consumer.get(pair.record.output_value_id)
            if target is None:
                continue
            next_shape, child = target
            key = child.record.output_value_id
            pending[key] -= 1
            if not pending[key]:
                ready.setdefault(next_shape, []).append(child)
    if len(result) >= len(batches) or any(remaining.values()):
        return tuple(batches)
    return tuple(result)


def _permute(t: torch.Tensor, axes: tuple[int, ...] | None) -> torch.Tensor:
    return t if axes is None else t.permute(axes)


def _orient(t: torch.Tensor, shape: tuple[int, int, int], flip: bool) -> torch.Tensor:
    """Delay small strided copies until the whole batch can be packed."""
    if t.numel() > 256:
        matrix = t.reshape(shape)
        return matrix.mT if flip else matrix
    t = t.squeeze()
    if not flip:
        return t
    # All nontrivial axes are binary. Swap row and column axis groups
    # without flattening across noncontiguous strides.
    g, m, _ = shape
    start = g.bit_length() - 1
    end = start + m.bit_length() - 1
    return t.permute((*range(start), *range(end, t.ndim), *range(start, end)))


def _pack(parts: list[torch.Tensor], g: int, m: int, k: int) -> torch.Tensor:
    if len(parts) == 1:
        return parts[0].reshape(g, m, k)
    rank = parts[0].ndim
    if rank == 0:
        return torch.stack(parts).view(-1, m, k)
    # Limit the view count while exposing a four-dimensional strided cat.
    if rank > 4 and len(parts) >= 4 and len(parts) * 2 ** (rank - 4) <= 1024:
        for _ in range(rank - 4):
            parts = [row for t in parts for row in t.unbind()]
    return torch.cat(parts).reshape(-1, m, k)


def _forward(
    batch: MatrixBatch, tape: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    g, m, k, n = batch.shape
    xs = []
    ys = []
    for pair in batch.pairs:
        a, b = pair.record.input_value_ids
        layout = pair.layout
        left = _orient(_permute(tape.pop(a), layout.left), layout.lhs, pair.flip)
        right = _orient(_permute(tape.pop(b), layout.right), layout.rhs, pair.flip)
        xs.append(right if pair.flip else left)
        ys.append(left if pair.flip else right)
    x = _pack(xs, g, m, k)
    y = _pack(ys, g, k, n)
    result = x * y if k == 1 else _tape_product(x, y)
    for t, pair in zip(torch.split(result, g), batch.pairs, strict=True):
        layout = pair.layout
        output = (t.mT if pair.flip else t).view(layout.output)
        tape[pair.record.output_value_id] = _permute(output, layout.order)
    return x, y


def _seeds(batch: MatrixBatch, grad: dict[str, torch.Tensor]) -> torch.Tensor:
    g, m, _, n = batch.shape
    parts = []
    for pair in batch.pairs:
        layout = pair.layout
        seed = _permute(grad.pop(pair.record.output_value_id), _inverse(layout.order))
        parts.append(_orient(seed, (g, layout.lhs[1], layout.rhs[2]), pair.flip))
    return _pack(parts, g, m, n)


def _backward(
    batch: MatrixBatch, grad: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor
) -> None:
    g, m, _, n = batch.shape
    z = _seeds(batch, grad)
    dx = z * y.mH if n == 1 else _adjoint_product(z, y.mH)
    dy = x.mH * z if m == 1 else _adjoint_product(x.mH, z)
    for da, db, pair in zip(
        torch.split(dx, g), torch.split(dy, g), batch.pairs, strict=True
    ):
        if pair.flip:
            da, db = db.mT, da.mT
        a, b = pair.record.input_value_ids
        grad[a] = _permute(da.view(pair.left), _inverse(pair.layout.left))
        grad[b] = _permute(db.view(pair.right), _inverse(pair.layout.right))


def shared_matrix_batches(
    batches: tuple[MatrixBatch, ...], shared_inputs: frozenset[str]
) -> tuple[MatrixBatch, ...]:
    """Keep only pairs whose two operands are common to every local row."""
    shared = set(shared_inputs)
    fixed = []
    for batch in batches:
        pairs = tuple(
            pair
            for pair in batch.pairs
            if shared.issuperset(pair.record.input_value_ids)
        )
        if pairs:
            shared.update(pair.record.output_value_id for pair in pairs)
            fixed.append(MatrixBatch(batch.shape, pairs))
    return split_large_matrix_batches(tuple(fixed))


def forward_matrix_batches(
    batches: tuple[MatrixBatch, ...], tape: dict[str, torch.Tensor]
) -> Callable[[dict[str, torch.Tensor]], None]:
    """Leave boundary values in tape and consume their summed seeds once."""
    saved = [_forward(batch, tape) for batch in batches]

    def backward(grad: dict[str, torch.Tensor]) -> None:
        for batch in reversed(batches):
            _backward(batch, grad, *saved.pop())

    return backward


def execute_matrix_batches(
    batches: tuple[MatrixBatch, ...], tape: dict[str, torch.Tensor], root: str
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Consume the input dictionary and release saved matrices at last use."""
    backward = forward_matrix_batches(batches, tape)
    output = tape.pop(root)
    grad = {root: torch.ones_like(output)}
    backward(grad)
    return output, grad
