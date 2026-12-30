"""Dependency-staged tensor-network forward and reverse execution."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from math import prod
from typing import Any

import torch

from flagquantum.simulation.kernels.real_imag import complex_einsum_pair

from ....simulation.tensor_network.stages import (
    batched_pair_equation,
    einsum_pair_pullback_by_equations,
    pair_equation,
)
from .cpu_pair import cpu_pair, cpu_pullback, matrix_pair_with_tape
from .distributed_dag import DistributedTNContractionDAG
from .finite_checks import _count_nonfinite_tensors
from .reverse_dag import (
    DistributedTNReverseDAG,
    DistributedTNReverseResult,
    _accumulate_cotangent,
)


@dataclass(frozen=True)
class _StageSums:
    """Sum partial outputs and apply the same linear map to their adjoints."""

    outputs: frozenset[str]
    reduce: Callable[[torch.Tensor], torch.Tensor]
    checkpoint_depth: int = 0


class _CheckpointTape(dict[str, torch.Tensor]):
    """Rebuild large local products without repeating stage exchanges."""

    minimum_elements = 1 << 22

    def __init__(self, inputs: Mapping[str, torch.Tensor], limit: int) -> None:
        super().__init__(inputs)
        self.limit = limit
        self.recipes: dict[str, tuple[str, str, str]] = {}
        self.depth: dict[str, int] = {}

    def __missing__(self, key: str) -> torch.Tensor:
        if key not in self.recipes:
            raise KeyError(key)
        equation, left, right = self.recipes[key]
        # Preserve the repacked operands for their own pullback. Each
        # reconstruction then executes at most once across the reverse.
        result, self[left], self[right] = matrix_pair_with_tape(
            equation, self[left], self[right]
        )
        return result

    def release(self, key: str, equation: str, left: str, right: str) -> None:
        # Bound recursive reconstruction along each branch.
        # The replay DAG is a tree, so only the pullback needs these operands again.
        depth = max(self.depth.get(left, 0), self.depth.get(right, 0))
        for operand in (left, right):
            if operand in self.recipes:
                self.pop(operand, None)
        if depth < self.limit and self[key].numel() >= self.minimum_elements:
            self.recipes[key] = equation, left, right
            self.depth[key] = depth + 1


@dataclass(frozen=True)
class CompiledTNForwardBucket:
    """Same-shape independent contractions executable as one batched kernel."""

    equation: str
    batched_equation: str
    operation_ids: tuple[str, ...]


@dataclass(frozen=True)
class CompiledTNForwardSchedule:
    """Dependency-level schedule for a fixed contraction DAG."""

    forward_dag_identity: str
    stages: tuple[tuple[CompiledTNForwardBucket, ...], ...]
    operation_count: int
    kernel_launch_count: int


@dataclass(frozen=True)
class CompiledTNReverseBucket:
    left_equation: str
    left_batched_equation: str
    right_equation: str
    right_batched_equation: str
    reverse_ids: tuple[str, ...]


@dataclass(frozen=True)
class CompiledTNReverseSchedule:
    forward_dag_identity: str
    reverse_dag_identity: str
    stages: tuple[tuple[CompiledTNReverseBucket, ...], ...]
    operation_count: int
    kernel_launch_count: int


_FORWARD_SCHEDULE_CACHE: dict[str, CompiledTNForwardSchedule] = {}
_REVERSE_SCHEDULE_CACHE: dict[tuple[str, str, int], CompiledTNReverseSchedule] = {}


def compile_tn_forward_schedule(
    dag: DistributedTNContractionDAG,
) -> CompiledTNForwardSchedule:
    """Group independent same-shape DAG operations into batched stages."""

    dag.validate()
    return _compile_validated_forward(dag)


def _compile_validated_forward(
    dag: DistributedTNContractionDAG,
) -> CompiledTNForwardSchedule:
    cached = _FORWARD_SCHEDULE_CACHE.get(dag.identity)
    if cached is not None:
        return cached
    values = {value.value_id: value for value in dag.values}
    operations = {operation.operation_id: operation for operation in dag.operations}
    value_levels = {
        value.value_id: 0 for value in dag.values if value.producer_id is None
    }
    levels: dict[int, list[Any]] = {}
    for operation in dag.operations:
        level = (
            max(value_levels[value_id] for value_id in operation.input_value_ids) + 1
        )
        value_levels[operation.output_value_id] = level
        levels.setdefault(level, []).append(operation)
    stages: list[tuple[CompiledTNForwardBucket, ...]] = []
    for level in sorted(levels):
        grouped: dict[tuple[Any, ...], list[str]] = {}
        for operation in levels[level]:
            left_id, right_id = operation.input_value_ids
            equation = pair_equation(
                values[left_id].labels,
                values[right_id].labels,
                operation.output_labels,
            )
            key = (
                equation,
                values[left_id].shape,
                values[right_id].shape,
                operation.output_shape,
            )
            grouped.setdefault(key, []).append(operation.operation_id)
        stages.append(
            tuple(
                CompiledTNForwardBucket(
                    equation=key[0],
                    batched_equation=batched_pair_equation(key[0]),
                    operation_ids=tuple(operation_ids),
                )
                for key, operation_ids in grouped.items()
            )
        )
    schedule = CompiledTNForwardSchedule(
        forward_dag_identity=dag.identity,
        stages=tuple(stages),
        operation_count=len(dag.operations),
        kernel_launch_count=sum(len(stage) for stage in stages),
    )
    if {
        operation_id
        for stage in schedule.stages
        for bucket in stage
        for operation_id in bucket.operation_ids
    } != set(operations):
        raise RuntimeError("compiled TN forward schedule does not cover the DAG")
    _FORWARD_SCHEDULE_CACHE[dag.identity] = schedule
    return schedule


def execute_compiled_tn_forward_with_tape(
    dag: DistributedTNContractionDAG,
    inputs: Mapping[str, torch.Tensor],
    schedule: CompiledTNForwardSchedule | None = None,
) -> dict[str, torch.Tensor]:
    """Execute a dependency-staged forward while retaining the exact tape."""

    dag.validate()
    return _execute_validated_forward(dag, inputs, schedule)


# Private to one replay capture. Bound the extra lifetime of forward stacks.
_OperandStacks = dict[tuple[str, ...], tuple[torch.Tensor, torch.Tensor] | None]
_STACK_BYTES = 256 * 1024
_STAGED_STACK_BYTES = 4 * 1024**2


def _stack_replay(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Keep replay packing within four dimensions for small gate blocks."""
    first = tensors[0]
    if first.ndim < 4 or first.numel() == 0:
        return torch.stack(tensors)
    if all(t[0, 0].is_contiguous() for t in tensors):
        # Keep the first two strides, including broadcast or sliced rows.
        # Collapse only the dense suffix, then restore the logical axes.
        rows = [t.view(t.shape[0], t.shape[1], -1) for t in tensors]
        return torch.stack(rows).view(len(rows), *first.shape)
    if len(tensors) >= 4 and first.nbytes * len(tensors) <= _STACK_BYTES:
        # Mixed strides can prevent a common dense suffix. Remove singleton
        # axes and split a small leading prefix into views so one cat can
        # pack the remaining axes in gate-major, then slice-major order.
        shape = tuple(d for d in first.shape if d != 1)
        prefix = shape[:-4]
        views = prod(prefix)
        if views <= 8 and len(tensors) * views <= 256:
            parts = [t.squeeze() for t in tensors]
            for _ in prefix:
                parts = [row for t in parts for row in t.unbind()]
            return torch.cat(parts).contiguous().view(len(tensors), *first.shape)
    return torch.stack(tensors)


def _execute_validated_forward(
    dag: DistributedTNContractionDAG,
    inputs: Mapping[str, torch.Tensor],
    schedule: CompiledTNForwardSchedule | None = None,
    *,
    cpu_bmm: bool = False,
    slice_axis: bool = False,
    shared_inputs: frozenset[str] = frozenset(),
    matrix_tape: bool = False,
    stacks: _OperandStacks | None = None,
    sums: _StageSums | None = None,
) -> dict[str, torch.Tensor]:
    """Run a planner-validated DAG, checking the new inputs on every call."""
    schedule = schedule or _compile_validated_forward(dag)
    if schedule.forward_dag_identity != dag.identity:
        raise ValueError("compiled TN forward schedule does not match the DAG")
    expected = {value.value_id for value in dag.values if value.producer_id is None}
    if {str(value_id) for value_id in inputs} != expected:
        raise ValueError("compiled TN forward requires exactly all raw DAG inputs")
    operations = {operation.operation_id: operation for operation in dag.operations}
    contract = cpu_pair if cpu_bmm else complex_einsum_pair
    # A single-row replay owns the tree tape. Even without checkpointing
    # we can release operands after their only pullback. Public callers
    # retain the full tape for subsequent reverse passes.
    tape = (
        _CheckpointTape(inputs, sums.checkpoint_depth if sums else 0)
        if matrix_tape and not slice_axis and (sums or stacks is not None)
        else dict(inputs)
    )
    stack = _stack_replay if stacks is not None else torch.stack
    # Single-row staged captures can retain more forward matrices for
    # the adjoint products. Keep the packing and scheduling limits separate.
    remaining = _STAGED_STACK_BYTES if sums is not None else _STACK_BYTES
    # Share only subtrees whose leaves never touch a cut. Keep a leading
    # slice dimension on the tape so each reverse seed remains independent.
    shared = {key: inputs[key][0] for key in shared_inputs} if slice_axis else {}
    for stage in schedule.stages:
        for bucket in stage:
            bucket_operations = tuple(
                operations[operation_id] for operation_id in bucket.operation_ids
            )
            reuse = slice_axis and all(
                key in shared
                for operation in bucket_operations
                for key in operation.input_value_ids
            )
            values = shared if reuse else tape
            batched = slice_axis and not reuse
            if len(bucket_operations) == 1:
                operation = bucket_operations[0]
                left_id, right_id = operation.input_value_ids
                equation = bucket.batched_equation if batched else bucket.equation
                if matrix_tape and not reuse:
                    result, tape[left_id], tape[right_id] = matrix_pair_with_tape(
                        equation, tape[left_id], tape[right_id]
                    )
                    tape[operation.output_value_id] = result
                    if (
                        isinstance(tape, _CheckpointTape)
                        and tape.limit
                        and sums
                        and operation.output_value_id not in sums.outputs
                    ):
                        tape.release(
                            operation.output_value_id, equation, left_id, right_id
                        )
                else:
                    values[operation.output_value_id] = contract(
                        equation,
                        values[left_id],
                        values[right_id],
                        compile_cuda=False,
                    )
            else:
                # Independent operations normally appear in reverse order in
                # the pullback. Map outputs using the same order as the stack.
                key: tuple[str, ...] = ()
                if stacks and remaining:
                    key = tuple(op.output_value_id for op in bucket_operations)
                    if key not in stacks and key[::-1] in stacks:
                        key = key[::-1]
                        bucket_operations = bucket_operations[::-1]
                # Budget the actual reverse shape, including both slices.
                # Each bucket has homogeneous left and right shapes.
                save = False
                if stacks and key in stacks:
                    size = len(bucket_operations) * sum(
                        tape[k].nbytes for k in bucket_operations[0].input_value_ids
                    )
                    save = size <= remaining
                    if save:
                        remaining -= size
                # Stack the slice axis once for the reverse. Expanding after
                # stacking forces a copy when einsum flattens both batch axes.
                source = tape if save else values
                left = stack(
                    [source[op.input_value_ids[0]] for op in bucket_operations]
                )
                right = stack(
                    [source[op.input_value_ids[1]] for op in bucket_operations]
                )
                equation = (
                    batched_pair_equation(bucket.batched_equation)
                    if batched
                    else bucket.batched_equation
                )
                if save and matrix_tape and not reuse:
                    outputs, left, right = matrix_pair_with_tape(equation, left, right)
                elif save and reuse:
                    # The shared forward still contracts just one slice.
                    outputs = contract(equation, left[:, 0], right[:, 0])
                else:
                    outputs = contract(equation, left, right)
                if save and stacks is not None:
                    stacks[key] = (left, right)
                for position, operation in enumerate(bucket_operations):
                    values[operation.output_value_id] = outputs[position]
            if sums is not None:
                for op in bucket_operations:
                    key_id = op.output_value_id
                    if key_id in sums.outputs:
                        values[key_id] = sums.reduce(values[key_id])
            if reuse:
                for op in bucket_operations:
                    value = shared[op.output_value_id]
                    width = tape[op.input_value_ids[0]].shape[0]
                    tape[op.output_value_id] = value.expand(width, *value.shape)
    return tape


def compile_tn_reverse_schedule(
    forward: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
) -> CompiledTNReverseSchedule:
    """Group independent reverse records into same-shape batched stages."""

    reverse.validate(forward)
    return _compile_validated_reverse(forward, reverse)


_ReverseGroups = dict[
    int,
    dict[tuple[str, str, tuple[int, ...], tuple[int, ...], tuple[int, ...]], list[str]],
]


def _reverse_batches(
    ids: list[str], sizes: Mapping[str, int], limit: int
) -> Iterator[list[str]]:
    """Keep independent records together up to the operand and seed budget."""
    if not limit:
        yield ids
        return
    start = used = 0
    for i, key in enumerate(ids):
        if i > start and used + sizes[key] > limit:
            yield ids[start:i]
            start, used = i, 0
        used += sizes[key]
    yield ids[start:]


def _reverse_cost(
    groups: _ReverseGroups, sizes: Mapping[str, int], limit: int = 0
) -> tuple[int, int]:
    """Estimate contractions plus stacks and the largest operand/seed group."""
    launches = peak = 0
    for stage in groups.values():
        for ids in stage.values():
            for batch in _reverse_batches(ids, sizes, limit):
                # A batched pullback also stacks both operands and the seed.
                launches += 5 if len(batch) > 1 else 2
                peak = max(peak, sum(sizes[k] for k in batch))
    return launches, peak


def _compile_validated_reverse(
    forward: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    replay_rows: int = 0,
) -> CompiledTNReverseSchedule:
    cache_key = (forward.identity, reverse.identity, replay_rows)
    cached = _REVERSE_SCHEDULE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    values = {value.value_id: value for value in forward.values}
    # Every parent is strictly higher than either child in the forward
    # tree. Descending height is therefore another legal reverse order.
    # It can join matching gates that are far apart in distance from the root.
    heights: dict[str, int] = {}
    for op in forward.operations:
        heights[op.output_value_id] = 1 + max(
            heights.get(k, 0) for k in op.input_value_ids
        )
    depths = {forward.output_value_id: 0}
    by_depth: _ReverseGroups = {}
    by_height: _ReverseGroups = {}
    sizes: dict[str, int] = {}
    for record in reverse.records:
        level = depths[record.output_value_id]
        for value_id in record.input_value_ids:
            depths[value_id] = level + 1
        left_id, right_id = record.input_value_ids
        left_equation = pair_equation(
            record.output_labels,
            record.right_labels,
            record.left_labels,
        )
        right_equation = pair_equation(
            record.left_labels,
            record.output_labels,
            record.right_labels,
        )
        key = (
            left_equation,
            right_equation,
            values[record.output_value_id].shape,
            values[left_id].shape,
            values[right_id].shape,
        )
        sizes[record.reverse_id] = (
            values[record.output_value_id].nbytes
            + values[left_id].nbytes
            + values[right_id].nbytes
        )
        by_depth.setdefault(level, {}).setdefault(key, []).append(record.reverse_id)
        height = heights[record.output_value_id]
        by_height.setdefault(-height, {}).setdefault(key, []).append(record.reverse_id)

    original, peak = _reverse_cost(by_depth, sizes)
    alternative, new_peak = _reverse_cost(by_height, sizes)
    # Matching the forward heights lets replay reuse packed operands. Allow
    # small groups to grow within the stack budget even at four rows per graph.
    limit = max(peak, _STACK_BYTES // replay_rows) if replay_rows else peak
    # One oversized group need not force the entire replay back to depth
    # order. Charge each smaller batch before deciding which order to use.
    split = 0
    if replay_rows == 1 and alternative < original and new_peak > limit:
        split = limit
        alternative, new_peak = _reverse_cost(by_height, sizes, split)
    levels = by_height if alternative < original and new_peak <= limit else by_depth
    if levels is by_depth:
        split = 0
    stages: list[tuple[CompiledTNReverseBucket, ...]] = []
    for level in sorted(levels):
        grouped = levels[level]
        stages.append(
            tuple(
                CompiledTNReverseBucket(
                    left_equation=key[0],
                    left_batched_equation=batched_pair_equation(key[0]),
                    right_equation=key[1],
                    right_batched_equation=batched_pair_equation(key[1]),
                    reverse_ids=tuple(reverse_ids),
                )
                for key, ids in grouped.items()
                for reverse_ids in _reverse_batches(ids, sizes, split)
            )
        )
    schedule = CompiledTNReverseSchedule(
        forward_dag_identity=forward.identity,
        reverse_dag_identity=reverse.identity,
        stages=tuple(stages),
        operation_count=len(reverse.records),
        kernel_launch_count=2 * sum(len(stage) for stage in stages),
    )
    _REVERSE_SCHEDULE_CACHE[cache_key] = schedule
    return schedule


def execute_compiled_tn_reverse_dag(
    forward: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    tape: Mapping[str, torch.Tensor],
    *,
    output_cotangent: torch.Tensor | None = None,
    schedule: CompiledTNReverseSchedule | None = None,
) -> DistributedTNReverseResult:
    """Execute exact explicit reverse using dependency-staged batched kernels."""

    reverse.validate(forward)
    return _execute_validated_compiled_reverse(
        forward, reverse, tape, output_cotangent=output_cotangent, schedule=schedule
    )


def _execute_validated_compiled_reverse(
    forward: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    tape: Mapping[str, torch.Tensor],
    *,
    output_cotangent: torch.Tensor | None = None,
    schedule: CompiledTNReverseSchedule | None = None,
    cpu_bmm: bool = False,
) -> DistributedTNReverseResult:
    input_cotangents, executed, accumulated = _propagate_compiled_cotangents(
        forward,
        reverse,
        tape,
        output_cotangent=output_cotangent,
        schedule=schedule,
        cpu_bmm=cpu_bmm,
    )
    return DistributedTNReverseResult(
        input_cotangents=input_cotangents,
        reverse_dag_identity=reverse.identity,
        executed_reverse_ids=tuple(executed),
        accumulated_cotangent_count=accumulated,
        nonfinite_cotangent_count=_count_nonfinite_tensors(input_cotangents.values()),
    )


def _propagate_compiled_cotangents(
    forward: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    tape: Mapping[str, torch.Tensor],
    *,
    output_cotangent: torch.Tensor | None = None,
    schedule: CompiledTNReverseSchedule | None = None,
    cpu_bmm: bool = False,
    slice_axis: bool = False,
    stacks: _OperandStacks | None = None,
    sums: _StageSums | None = None,
) -> tuple[dict[str, torch.Tensor], list[str], int]:
    """Run the staged reverse without reading device scalars during graph capture."""
    schedule = schedule or _compile_validated_reverse(forward, reverse)
    if (
        schedule.forward_dag_identity != forward.identity
        or schedule.reverse_dag_identity != reverse.identity
    ):
        raise ValueError("compiled TN reverse schedule does not match the DAG")
    pullback = cpu_pullback if cpu_bmm else einsum_pair_pullback_by_equations
    stack = _stack_replay if stacks is not None else torch.stack
    records = {record.reverse_id: record for record in reverse.records}
    output = tape.get(forward.output_value_id)
    if output is None:
        raise ValueError("compiled TN reverse tape is missing the forward output")
    seed = torch.ones_like(output) if output_cotangent is None else output_cotangent
    if tuple(seed.shape) != tuple(output.shape):
        raise ValueError("compiled TN reverse output cotangent shape mismatch")
    cotangents: dict[str, torch.Tensor] = {forward.output_value_id: seed}
    executed: list[str] = []
    accumulated = 0
    for stage in schedule.stages:
        for bucket in stage:
            active = tuple(
                records[reverse_id]
                for reverse_id in bucket.reverse_ids
                if records[reverse_id].output_value_id in cotangents
            )
            if not active:
                continue
            if sums is not None:
                for item in active:
                    key_id = item.output_value_id
                    if key_id in sums.outputs:
                        cotangents[key_id] = sums.reduce(cotangents[key_id])
            if len(active) == 1:
                record = active[0]
                output_cot = cotangents.pop(record.output_value_id)
                left_id, right_id = record.input_value_ids
                left_cot, right_cot = pullback(
                    (
                        bucket.left_batched_equation
                        if slice_axis
                        else bucket.left_equation
                    ),
                    (
                        bucket.right_batched_equation
                        if slice_axis
                        else bucket.right_equation
                    ),
                    output_cot,
                    tape[left_id],
                    tape[right_id],
                    compile_cuda=False,
                )
                if isinstance(tape, _CheckpointTape):
                    tape.pop(left_id, None)
                    tape.pop(right_id, None)
                accumulated += _accumulate_cotangent(cotangents, left_id, left_cot)
                accumulated += _accumulate_cotangent(cotangents, right_id, right_cot)
                executed.append(record.reverse_id)
                continue
            output_cots = stack(
                [cotangents.pop(record.output_value_id) for record in active]
            )
            # Fall back for partial, differently ordered or over-budget buckets.
            operands = (
                stacks.pop(tuple(r.output_value_id for r in active), None)
                if stacks
                else None
            )
            if operands is not None:
                left_values, right_values = operands
            else:
                right_values = stack(
                    [tape[record.input_value_ids[1]] for record in active]
                )
                left_values = stack(
                    [tape[record.input_value_ids[0]] for record in active]
                )
            left_cots, right_cots = pullback(
                (
                    batched_pair_equation(bucket.left_batched_equation)
                    if slice_axis
                    else bucket.left_batched_equation
                ),
                (
                    batched_pair_equation(bucket.right_batched_equation)
                    if slice_axis
                    else bucket.right_batched_equation
                ),
                output_cots,
                left_values,
                right_values,
            )
            for position, record in enumerate(active):
                left_id, right_id = record.input_value_ids
                if isinstance(tape, _CheckpointTape):
                    tape.pop(left_id, None)
                    tape.pop(right_id, None)
                accumulated += _accumulate_cotangent(
                    cotangents, left_id, left_cots[position]
                )
                accumulated += _accumulate_cotangent(
                    cotangents, right_id, right_cots[position]
                )
                executed.append(record.reverse_id)
    input_ids = tuple(
        value.value_id for value in forward.values if value.producer_id is None
    )
    input_cotangents = {
        value_id: cotangents[value_id]
        for value_id in input_ids
        if value_id in cotangents
    }
    return input_cotangents, executed, accumulated


__all__ = (
    "CompiledTNForwardBucket",
    "CompiledTNForwardSchedule",
    "CompiledTNReverseBucket",
    "CompiledTNReverseSchedule",
    "compile_tn_forward_schedule",
    "compile_tn_reverse_schedule",
    "execute_compiled_tn_forward_with_tape",
    "execute_compiled_tn_reverse_dag",
)
