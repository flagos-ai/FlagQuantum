"""Rotate binary training trees and emit contraction orders for cut projection."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch

from flagquantum.simulation.tensor_network.contraction import (
    _pair_steps_from_dynamic_path,
)
from flagquantum.simulation.tensor_network.models import (
    DEFAULT_WRITE_WEIGHT,
    PairContractionStep,
)
from flagquantum.simulation.tensor_network.path_search import (
    _DryRunTensor,
    _path_score,
    _SearchNode,
)

from .slice_replay import _EIGHT_RANK_LIMIT
from .training_subtrees import anneal_tree, refine_subtrees
from .training_sweep import _LiveOperands


@dataclass
class _RotationTree:
    leaves: list[_SearchNode]
    links: list[tuple[int, int]]
    masks: list[int]
    peak: int
    changed: bool


def _rotation_tree(
    path: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    cut: frozenset[int],
    write_weight: int = DEFAULT_WRITE_WEIGHT,
) -> _RotationTree | None:
    """Regroup adjacent pairs on an already sliced binary network.

    A bit represents an internal dimension of size two. Since every such
    edge has two endpoints, XOR gives the open edges of a subtree. Singleton
    axes do not affect the score but must be restored for the reverse DAG.
    """
    n = len(operands)
    if n > _EIGHT_RANK_LIMIT or len(path) != n - 1 or not path:
        return None
    leaves = [
        _SearchNode(
            tensor=_DryRunTensor(
                tuple(d for k, d in zip(labels, shape, strict=True) if k not in cut),
                torch.float32,
            ),
            labels=tuple(k for k in labels if k not in cut),
            name=name,
        )
        for name, labels, shape in operands
    ]
    bits: dict[int, int] = {}
    for node in leaves:
        for label, dim in zip(node.labels, node.tensor.shape, strict=True):
            if dim == 2 and label not in bits:
                bits[label] = 1 << len(bits)
    ids = {node.name: i for i, node in enumerate(leaves)}
    if len(ids) != n or any(
        len(set(node.labels)) != len(node.labels) for node in leaves
    ):
        return None
    initial = [sum(bits.get(k, 0) for k in node.labels) for node in leaves]
    tree = [(-1, -1)] * n
    for step in path:
        name = f"({step.left},{step.right})"
        if name in ids or step.left not in ids or step.right not in ids:
            return None
        x, y = ids[step.left], ids[step.right]
        ids[name] = len(tree)
        tree.append((x, y))
        initial.append(initial[x] ^ initial[y])

    peak, cost, writes = _path_score(path)
    best = tree
    best_masks = initial
    best_score = cost + write_weight * writes

    # |A union B| = (|A| + |B| + |A xor B|) / 2. Reuse the
    # boundary ranks so each alternative needs only one large XOR.
    def score(a: int, b: int, c: int, mid: int, out: int, weight: int) -> int:
        return (
            (1 << ((a + b + mid) // 2))
            + (1 << ((mid + c + out) // 2))
            + (weight << mid)
        )

    # Try other write penalties if a lower product count would grow
    # the tape. The original peak is a hard limit at every rotation.
    for weight in dict.fromkeys((write_weight, 32, 64, 128)):
        links = tree.copy()
        masks = initial.copy()

        ranks = [mask.bit_count() for mask in masks]
        parents = [-1] * len(tree)
        for parent in range(n, len(tree)):
            left, right = links[parent]
            parents[left] = parents[right] = parent
        dirty = [True] * len(tree)
        for _ in range(12):
            changed = False
            for root in range(len(links) - 1, n - 1, -1):
                if not dirty[root]:
                    continue
                dirty[root] = False
                i, j = links[root]
                out = ranks[root]
                for child, z in ((i, j), (j, i)):
                    if child < n:
                        continue
                    a, b = links[child]
                    current = score(
                        ranks[a], ranks[b], ranks[z], ranks[child], out, weight
                    )
                    choice = None
                    for x, y in ((a, b), (b, a)):
                        mask = masks[x] ^ masks[z]
                        mid = mask.bit_count()
                        if (1 << mid) > peak:
                            continue
                        value = score(ranks[x], ranks[z], ranks[y], mid, out, weight)
                        if value < current:
                            current = value
                            choice = (x, y, mask, mid)
                    if choice is not None:
                        x, y, masks[child], ranks[child] = choice
                        links[child] = (x, z)
                        links[root] = (child, y)
                        parents[z], parents[y] = child, root
                        # Only these two links and the parent's view of
                        # this root change. The root boundary is invariant.
                        dirty[root] = dirty[child] = True
                        if parents[root] >= 0:
                            dirty[parents[root]] = True
                        changed = True
                        break
            if not changed:
                break
        products = sum(
            1 << ((ranks[x] + ranks[y] + ranks[i]) // 2)
            for i, (x, y) in enumerate(links[n:], n)
        )
        volume = sum(1 << rank for rank in ranks[n:])
        total = products + write_weight * volume
        if products <= cost and volume <= writes and total < best_score:
            best = links
            best_masks = masks
            break
    return _RotationTree(leaves, best, best_masks, peak, best is not tree)


def _rotate_binary_path(
    path: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    cut: frozenset[int],
    refine: bool,
    write_weight: int = DEFAULT_WRITE_WEIGHT,
) -> tuple[PairContractionStep, ...]:
    tree = _rotation_tree(path, operands, cut, write_weight)
    if tree is None:
        return path
    n = len(tree.leaves)
    if refine:
        proposal = tree.links.copy()
        if refine_subtrees(proposal, tree.masks.copy(), n, tree.peak):
            return _emit_path(tree.leaves, outputs, proposal)
    if not tree.changed:
        return path
    return _emit_path(tree.leaves, outputs, tree.links)


_DEFAULT_TRIALS = tuple((i, DEFAULT_WRITE_WEIGHT) for i in range(4))


def _annealed_orders(
    path: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    trials: Sequence[tuple[int, int]] = _DEFAULT_TRIALS,
    *,
    cut: frozenset[int] = frozenset(),
) -> Iterator[tuple[PairContractionStep, ...]]:
    """Share the greedy starting tree but isolate each seed's mutations."""
    tree = _rotation_tree(path, operands, cut, 0)
    for seed, write_weight in trials:
        if tree is None:
            yield path
            continue
        links = anneal_tree(
            tree.links.copy(),
            tree.masks.copy(),
            len(tree.leaves),
            seed,
            write_weight=write_weight,
        )
        yield _emit_path(tree.leaves, outputs, links)


def _emit_path(
    leaves: list[_SearchNode],
    outputs: tuple[int, ...],
    best: list[tuple[int, int]],
) -> tuple[PairContractionStep, ...]:
    n = len(leaves)
    # Rotations can move a later operand below an earlier one. Emit a fresh
    # postorder iteratively, including the original unit and batch axes.
    pending = [len(best) - 1]
    order: list[int] = []
    while pending:
        index = pending.pop()
        if index >= n:
            order.append(index)
            pending.extend(best[index])
    active = _LiveOperands(n)
    slots = list(range(len(best)))
    for index in reversed(order):
        x, y = best[index]
        slots[index] = active.merge(slots[x], slots[y])
    return _pair_steps_from_dynamic_path(leaves, outputs, active.pairs)


def _compact_grid_row(
    path: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    cuts: tuple[int, ...],
) -> tuple[PairContractionStep, ...]:
    """Reduce the retained tape after trading two smaller rows for one."""
    peak, cost, volume = _path_score(path)
    budget = cost + DEFAULT_WRITE_WEIGHT * volume
    penalty = 4 * DEFAULT_WRITE_WEIGHT
    best = cost + penalty * volume
    # When products dominate memory traffic, include a write-oriented
    # search so that a faster but wider rotation cannot crowd it out.
    trials = _DEFAULT_TRIALS
    if cost > 4 * penalty * volume:
        trials += tuple((i, penalty) for i, _ in _DEFAULT_TRIALS)
    roots = [path]
    cut = frozenset(cuts)
    for width in (2, 1, 1):
        choices = []
        for root in roots:
            for trial in _annealed_orders(root, operands, outputs, trials, cut=cut):
                high, work, writes = _path_score(trial)
                score = work + penalty * writes
                if (
                    high <= peak
                    and writes <= volume
                    and work + DEFAULT_WRITE_WEIGHT * writes <= budget
                    and score < best
                ):
                    choices.append((score, trial))
        if not choices:
            break
        choices.sort(key=lambda item: item[0])
        roots = [trial for _, trial in choices[:width]]
        best, path = choices[0]
    return path


def _coarsen_grid(
    wider: Sequence[
        tuple[int, int, int, tuple[int, ...], tuple[PairContractionStep, ...]]
    ],
    path: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]] | None:
    """Halve the slice count without increasing total writes or peak extent."""
    peak, cost, writes = _path_score(path)
    threshold = cost + DEFAULT_WRITE_WEIGHT * writes
    for score, high, volume, cuts, candidate in sorted(wider, key=lambda x: x[0]):
        if high <= peak and volume <= 2 * writes and score <= threshold:
            return cuts, _compact_grid_row(candidate, operands, outputs, cuts)
    return None
