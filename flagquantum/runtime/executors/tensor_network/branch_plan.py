"""Assign complete cut-independent subtrees to individual grid ranks."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .cotangent_packing import _pack_cotangents
from .distributed_dag import DistributedTNContractionDAG
from .matrix_replay import (
    MatrixBatch,
    _backward,
    _forward,
    execute_matrix_batches,
    plan_matrix_batches,
)
from .reverse_dag import DistributedTNReverseDAG
from .slice_replay import _Snapshot


@dataclass(frozen=True)
class BranchPlan:
    upper: tuple[MatrixBatch, ...]
    lower: tuple[tuple[MatrixBatch, ...], ...]
    roots: tuple[str, ...]
    shapes: tuple[torch.Size, ...]
    owners: tuple[int, ...]

    def operations(self, rank: int) -> int:
        return sum(len(b.pairs) for b in (*self.upper, *self.lower[rank]))

    def execute(
        self,
        snapshot: _Snapshot,
        rank: int,
        packed: torch.Tensor,
        output_id: str,
        exchange: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Use two sums, one for subtree values and one for their cotangents."""
        owned = self.lower[rank]
        tape = snapshot.inputs(packed)
        saved = [_forward(batch, tape) for batch in owned]
        sizes = [shape.numel() for shape in self.shapes]
        zeros = packed.new_zeros(max(sizes))
        parts = [
            tape.pop(key).reshape(-1) if owner == rank else zeros[:size]
            for key, owner, size in zip(self.roots, self.owners, sizes, strict=True)
        ]
        shared = exchange(torch.cat(parts))
        for key, shape, part in zip(
            self.roots, self.shapes, shared.split_with_sizes(sizes), strict=True
        ):
            tape[key] = part.view(shape)
        output, grad = execute_matrix_batches(self.upper, tape, output_id)
        seeds = exchange(torch.cat([grad.pop(key).reshape(-1) for key in self.roots]))
        for key, owner, shape, part in zip(
            self.roots,
            self.owners,
            self.shapes,
            seeds.split_with_sizes(sizes),
            strict=True,
        ):
            if owner == rank:
                grad[key] = part.view(shape)
        for batch in reversed(owned):
            _backward(batch, grad, *saved.pop())
        # The existing angle reduction sums all rank contributions. A shared
        # leaf contributes once, on the owner of its summed cotangent.
        zero = packed.new_zeros(())
        leaves = [
            grad[k] if k in grad else zero.expand(shape)
            for k, shape in zip(snapshot.keys, snapshot.shapes, strict=True)
        ]
        return _pack_cotangents([output, *leaves], torch.Size()).unsqueeze(0)


def plan_branches(
    dag: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    fixed: frozenset[str],
    world: int,
    *,
    limit: int = 4096,
) -> BranchPlan | None:
    """Keep cut-dependent operations local and bound both boundary buffers."""
    if world < 2:
        return None
    batches = plan_matrix_batches(dag, reverse)
    if not batches:
        return None
    values = {v.value_id: v for v in dag.values}
    shared = set(fixed)
    children = {op.output_value_id: op.input_value_ids for op in dag.operations}
    if not shared or any(k not in values or k in children for k in shared):
        return None
    for key, (left, right) in children.items():
        if left in shared and right in shared:
            shared.add(key)
    if dag.output_value_id in shared:
        return None
    roots = []
    trunk = set()
    stack = [dag.output_value_id]
    while stack:
        key = stack.pop()
        if key not in children:
            continue
        if key in shared and torch.Size(values[key].shape).numel() <= limit:
            roots.append(key)
        else:
            trunk.add(key)
            stack.extend(reversed(children[key]))
    if len(roots) < world or sum(values[k].nbytes for k in roots) > 3 * 1024**2:
        return None
    # The matrix planner verified single-use inputs. Walk each branch once
    # and charge a batch only when the owner has not already scheduled it.
    ids = {p.record.output_value_id: i for i, b in enumerate(batches) for p in b.pairs}
    costs = {op.output_value_id: op.estimated_cost for op in dag.operations}
    branches = []
    groups = []
    work = []
    for root in roots:
        stack = [root]
        keys = set()
        while stack:
            key = stack.pop()
            if key in children:
                keys.add(key)
                stack.extend(children[key])
        branches.append(keys)
        groups.append({ids[k] for k in keys})
        work.append(sum(costs[k] for k in keys))
    assigned: list[set[str]] = [set() for _ in range(world)]
    taken: list[set[int]] = [set() for _ in range(world)]
    loads = [0] * world
    owners = [0] * len(roots)
    # Heuristic: prioritize distinct launches for small products, then
    # give large contractions additional weight proportional to their cost.
    for j in sorted(
        range(len(roots)), key=lambda j: -(len(groups[j]) + work[j] * 1e-7)
    ):
        rank = min(
            range(world), key=lambda i: len(taken[i] | groups[j]) + loads[i] * 1e-7
        )
        owners[j] = rank
        taken[rank].update(groups[j])
        loads[rank] += work[j]
        assigned[rank].update(branches[j])

    def select(keys: set[str]) -> tuple[MatrixBatch, ...]:
        result = []
        for batch in batches:
            pairs = tuple(p for p in batch.pairs if p.record.output_value_id in keys)
            if pairs:
                result.append(MatrixBatch(batch.shape, pairs))
        return tuple(result)

    upper = select(trunk)
    if not all(assigned) or len(upper) + max(map(len, taken)) >= len(batches):
        return None
    return BranchPlan(
        upper,
        tuple(select(keys) for keys in assigned),
        tuple(roots),
        tuple(torch.Size(values[k].shape) for k in roots),
        tuple(owners),
    )
