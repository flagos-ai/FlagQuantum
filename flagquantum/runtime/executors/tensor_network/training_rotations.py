"""Rotate binary training trees and emit contraction orders for cut projection."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from flagquantum.simulation.tensor_network.contraction import (
    _pair_steps,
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

from .slice_replay import _EIGHT_RANK_LIMIT, _STREAMED_COMPLEX_LIMIT
from .training_subtrees import anneal_tree, refine_subtrees


@dataclass
class _RotationTree:
    leaves: list[_SearchNode]
    links: list[tuple[int, int]]
    masks: list[int]
    peak: int
    changed: bool


@dataclass(frozen=True)
class _RotationInputs:
    leaves: tuple[_SearchNode, ...]
    masks: tuple[int, ...]
    positions: dict[int, list[int]]
    bits: dict[int, int]


@lru_cache(maxsize=2)
def _rotation_inputs(
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
) -> _RotationInputs:
    """Index shape-only leaves once for all projections of a binary grid."""
    positions: dict[int, list[int]] = {}
    bits: dict[int, int] = {}
    leaves = []
    for i, (name, labels, shape) in enumerate(operands):
        leaves.append(_SearchNode(_DryRunTensor(shape, torch.float32), labels, name))
        for label, dim in zip(labels, shape, strict=True):
            positions.setdefault(label, []).append(i)
            if dim == 2 and label not in bits:
                bits[label] = 1 << len(bits)
    masks = tuple(sum(bits.get(k, 0) for k in node.labels) for node in leaves)
    return _RotationInputs(tuple(leaves), masks, positions, bits)


def _rotation_tree(
    path: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    cut: frozenset[int],
    write_weight: int = DEFAULT_WRITE_WEIGHT,
    *,
    projected_score: tuple[int, int, int] | None = None,
) -> _RotationTree | None:
    """Regroup adjacent pairs on an already sliced binary network.

    A bit represents an internal dimension of size two. Since every such
    edge has two endpoints, XOR gives the open edges of a subtree. Singleton
    axes do not affect the score but must be restored for the reverse DAG.
    """
    n = len(operands)
    if n > _EIGHT_RANK_LIMIT or len(path) != n - 1 or not path:
        return None
    # Bond numbers need not be dense after a cut. Preserve the original
    # bit positions so untouched leaves and their masks stay reusable.
    inputs = _rotation_inputs(operands)
    leaves = list(inputs.leaves)
    initial = list(inputs.masks)
    for i in {i for label in cut for i in inputs.positions.get(label, ())}:
        name, labels, shape = operands[i]
        kept = tuple(k for k in labels if k not in cut)
        dims = tuple(d for k, d in zip(labels, shape, strict=True) if k not in cut)
        leaves[i] = _SearchNode(_DryRunTensor(dims, torch.float32), kept, name)
        initial[i] = sum(inputs.bits.get(k, 0) for k in kept)
    ids = {node.name: i for i, node in enumerate(leaves)}
    if len(ids) != n or any(
        len(set(node.labels)) != len(node.labels) for node in leaves
    ):
        return None
    tree = [(-1, -1)] * n
    for step in path:
        name = f"({step.left},{step.right})"
        if name in ids or step.left not in ids or step.right not in ids:
            return None
        x, y = ids[step.left], ids[step.right]
        ids[name] = len(tree)
        tree.append((x, y))
        initial.append(initial[x] ^ initial[y])

    peak, cost, writes = projected_score or _path_score(path)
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
    return _rotated_path(tree, outputs, refine) or path


def _rotated_path(
    tree: _RotationTree | None, outputs: tuple[int, ...], refine: bool
) -> tuple[PairContractionStep, ...] | None:
    if tree is None:
        return None
    n = len(tree.leaves)
    if refine:
        proposal = tree.links.copy()
        if refine_subtrees(proposal, tree.masks.copy(), n, tree.peak):
            return _emit_path(tree.leaves, outputs, proposal)
    if not tree.changed:
        return None
    return _emit_path(tree.leaves, outputs, tree.links)


_DEFAULT_TRIALS = tuple((i, DEFAULT_WRITE_WEIGHT) for i in range(4))


def _binary_score(
    tree: _RotationTree, links: list[tuple[int, int]]
) -> tuple[int, int, int]:
    """Price a rotated tree before materializing labels and step names."""
    n = len(tree.leaves)
    pending = [len(links) - 1]
    order = []
    while pending:
        i = pending.pop()
        if i >= n:
            order.append(i)
            pending.extend(links[i])
    masks = tree.masks.copy()
    peak = cost = writes = 0
    for i in reversed(order):
        a, b = links[i]
        x, y = masks[a], masks[b]
        masks[i] = x ^ y
        cost += 1 << (x | y).bit_count()
        size = 1 << masks[i].bit_count()
        writes += size
        peak = max(peak, size)
    return peak, cost, writes


def _annealed_orders(
    path: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    trials: Sequence[tuple[int, int]] = _DEFAULT_TRIALS,
    *,
    cut: frozenset[int] = frozenset(),
    accept: Callable[[int, int, int], bool] | None = None,
) -> Iterator[tuple[PairContractionStep, ...]]:
    """Share the greedy starting tree but isolate each seed's mutations."""
    tree = _rotation_tree(path, operands, cut, 0)
    if tree is not None and accept is not None:
        # XOR models only ordinary binary bonds. Use full step construction
        # for open outputs, hyperedges and nonbinary operands.
        positions = _rotation_inputs(operands).positions
        if any(
            dim != 1 and (dim != 2 or label in outputs or len(positions[label]) != 2)
            for leaf in tree.leaves
            for label, dim in zip(leaf.labels, leaf.tensor.shape, strict=True)
        ):
            accept = None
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
        if accept is None or accept(*_binary_score(tree, links)):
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
    pairs: list[tuple[int, int]] = []
    slots = list(range(len(best)))
    for index in reversed(order):
        x, y = best[index]
        slots[index] = n + len(pairs)
        pairs.append((slots[x], slots[y]))
    return _pair_steps(leaves, outputs, pairs, fixed_slots=True)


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

    def improves(high: int, work: int, writes: int) -> bool:
        return (
            high <= peak
            and writes <= volume
            and work + DEFAULT_WRITE_WEIGHT * writes <= budget
            and work + penalty * writes < best
        )

    for width in (2, 1, 1):
        choices = []
        for root in roots:
            for trial in _annealed_orders(
                root, operands, outputs, trials, cut=cut, accept=improves
            ):
                high, work, writes = _path_score(trial)
                if improves(high, work, writes):
                    choices.append((work + penalty * writes, trial))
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


def _restore_bonds(
    projected: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
) -> tuple[PairContractionStep, ...]:
    """Replay the projected tree on uncut leaves before scoring new cuts.

    The projected labels and sizes no longer contain the sliced bonds. Only
    the tree topology may be reused. Ambiguous names cannot identify it.
    """
    leaves = _rotation_inputs(operands).leaves
    slots = {node.name: i for i, node in enumerate(leaves)}
    if len(slots) != len(leaves) or len(projected) != len(leaves) - 1:
        return ()
    pairs: list[tuple[int, int]] = []
    consumed: set[int] = set()
    for step in projected:
        name = f"({step.left},{step.right})"
        if name in slots:
            return ()
        try:
            x, y = slots[step.left], slots[step.right]
        except KeyError:
            return ()
        if x == y or x in consumed or y in consumed:
            return ()
        consumed.update((x, y))
        slots[name] = len(slots)
        pairs.append((x, y))
    return _pair_steps(leaves, outputs, pairs, fixed_slots=True)


def _project_cuts(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    count: int,
    refine: bool,
    *,
    skip_cut: frozenset[int] | None = None,
    prior: frozenset[int] = frozenset(),
    write_weight: int = DEFAULT_WRITE_WEIGHT,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Project new bonds. The path excludes prior cuts, but leaf specs retain them."""
    chosen: list[int] = []
    operands = [set(step.left_labels + step.right_labels) & eligible for step in path]
    # Index the steps touched by each bond. Cutting it halves the products
    # of those steps, and halves writes only where it survives in the output.
    # Update just these contributions instead of rescanning the entire tree.
    uses: dict[int, list[int]] = {}
    savings: dict[int, int] = {}
    products = [step.estimated_cost for step in path]
    writes = [step.intermediate_size for step in path]
    for i, labels in enumerate(operands):
        for label in labels:
            uses.setdefault(label, []).append(i)
            value = products[i]
            if label in path[i].output_labels:
                value += write_weight * writes[i]
            savings[label] = savings.get(label, 0) + value
    if len(savings) < count:
        return (), ()
    for _ in range(count):
        bond = max(savings, key=lambda label: (savings[label], -label))
        chosen.append(bond)
        del savings[bond]
        for i in uses[bond]:
            products[i] >>= 1
            out = path[i].output_labels
            written = bond in out
            if written:
                writes[i] >>= 1
            if len(chosen) == count:
                continue
            for label in operands[i]:
                if label in savings:
                    savings[label] -= products[i]
                    if written and label in out:
                        savings[label] -= write_weight * writes[i]

    cut = frozenset(chosen)
    # Preserve an established execution order when reselection found
    # no new cut. A changed partition may still need a final refinement.
    if cut == skip_cut:
        return (), ()
    # Cutting a bond changes the sizes but preserves the tree's node
    # names. Build the rotated path directly from the sliced leaves.
    tree = _rotation_tree(
        path,
        operands_spec,
        cut | prior,
        write_weight,
        projected_score=(max(writes, default=0), sum(products), sum(writes)),
    )
    rotated = _rotated_path(tree, outputs, refine)
    if rotated is not None:
        return tuple(chosen), rotated

    projected = []
    for i, step in enumerate(path):
        if products[i] == step.estimated_cost:
            projected.append(step)
            continue
        shape = tuple(
            dim
            for label, dim in zip(step.output_labels, step.output_shape, strict=True)
            if label not in cut
        )
        projected.append(
            replace(
                step,
                left_labels=tuple(x for x in step.left_labels if x not in cut),
                right_labels=tuple(x for x in step.right_labels if x not in cut),
                output_labels=tuple(x for x in step.output_labels if x not in cut),
                output_shape=shape,
                estimated_cost=products[i],
                intermediate_size=writes[i],
            )
        )
    return tuple(chosen), tuple(projected)


def _single_grid_row(
    pair: tuple[tuple[int, ...], tuple[PairContractionStep, ...]],
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    inputs: int,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Restore one bond only if a single complex row fits on each of eight ranks."""
    cuts, path = pair
    peak, cost, writes = _path_score(path)
    capacity = _STREAMED_COMPLEX_LIMIT // 16 - inputs
    if len(cuts) != 4 or writes > capacity:
        return pair
    restored = _restore_bonds(path, specs, outputs)
    if not restored:
        return pair
    # Two local rows can already share common subtrees. Allow at most
    # 25% more weighted work per row when eliminating the second row.
    budget = (cost + DEFAULT_WRITE_WEIGHT * writes) * 5 // 4
    best = None
    for bond in cuts:
        labels, trial = _project_cuts(
            restored, specs, outputs, frozenset(cuts) - {bond}, 3, True
        )
        high, work, volume = _path_score(trial)
        score = work + DEFAULT_WRITE_WEIGHT * volume
        if (
            trial
            and high <= peak
            and volume <= capacity
            and score <= budget
            and (best is None or score < best[0])
        ):
            best = score, labels, trial
    if best is None:
        return pair
    _, labels, candidate = best
    _, work, volume = _path_score(candidate)
    if volume <= writes:
        return labels, candidate
    # Crossing the capture limit would lose graph replay. Keep the tighter
    # original write count as the final admission bound, even after search.
    penalty = 4 * DEFAULT_WRITE_WEIGHT
    target = work + penalty * volume
    trials = tuple((i, DEFAULT_WRITE_WEIGHT) for i in range(8))
    for trial in _annealed_orders(
        candidate, specs, outputs, trials, cut=frozenset(labels)
    ):
        high, work, volume = _path_score(trial)
        score = work + penalty * volume
        if (
            high <= peak
            and volume <= writes
            and work + DEFAULT_WRITE_WEIGHT * volume <= budget
            and score < target
        ):
            pair = labels, trial
            target = score
    return pair


def _retune_grid_row(
    path: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    cuts: tuple[int, ...],
) -> tuple[PairContractionStep, ...]:
    """Search for a smaller retained tape at the existing slice count."""
    peak, cost, writes = _path_score(path)
    # Price retained outputs more heavily during replay, but bound
    # additional products independently of the weighted objective.
    penalty = 8 * DEFAULT_WRITE_WEIGHT
    best = cost + penalty * writes
    weight = (16 if len(cuts) == 3 else 4) * DEFAULT_WRITE_WEIGHT
    trials = tuple((seed, weight) for seed, _ in _DEFAULT_TRIALS)
    cut = frozenset(cuts)

    def promising(high: int, work: int, volume: int) -> bool:
        return high <= peak and volume * 8 <= writes * 7 and work * 3 <= cost * 4

    single = len(cuts) == 4
    if single:
        trials += ((7, penalty),)
    for trial in _annealed_orders(
        path, operands, outputs, trials, cut=cut, accept=promising if single else None
    ):
        high, work, volume = _path_score(trial)
        if single:
            # A write-biased search can expose cheaper local groupings.
            # Only refine substantial tape reductions, then try recovering
            # products with one pass at the ordinary write weight.
            if not promising(high, work, volume):
                continue
            trial = _rotate_binary_path(trial, operands, outputs, cut, True, 0)
            high, work, volume = _path_score(trial)
            if work > cost:
                (balanced,) = _annealed_orders(
                    trial, operands, outputs, _DEFAULT_TRIALS[:1], cut=cut
                )
                h, w, v = _path_score(balanced)
                if h <= peak and w <= cost and v * 8 <= writes * 7:
                    high, work, volume, trial = h, w, v, balanced
        score = work + penalty * volume
        if high <= peak and volume < writes and work * 8 <= cost * 9 and score < best:
            path, best = trial, score
            # Bound cold planning once a quarter of the tape is eliminated.
            if single and volume * 4 <= writes * 3:
                break
    # If write-heavy trials stalled on a three-cut grid retaining at least
    # 1 GiB of complex128 outputs, try one more arithmetic-biased tree.
    # Refine only a promising tree and never trade extra products for space.
    if len(cuts) == 3 and writes >= 1 << 26 and best == cost + penalty * writes:
        (trial,) = _annealed_orders(
            path, operands, outputs, ((7, 2 * DEFAULT_WRITE_WEIGHT),), cut=cut
        )
        high, work, volume = _path_score(trial)
        if high <= peak and work <= cost and volume * 8 <= writes * 7:
            trial = _rotate_binary_path(trial, operands, outputs, cut, True, 0)
            high, work, volume = _path_score(trial)
            if high <= peak and work <= cost and volume * 4 <= writes * 3:
                return trial
    return path
