"""Select internal bonds by the work they remove from a training contraction."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from types import MappingProxyType

import torch

from flagquantum.simulation.tensor_network.contraction import (
    _pair_steps_from_dynamic_path,
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.models import (
    DEFAULT_WRITE_WEIGHT,
    PairContractionStep,
    TensorNetworkExpectationPlan,
    TensorNetworkNode,
    TensorNetworkSlicingPlan,
)
from flagquantum.simulation.tensor_network.path_search import (
    _contract_nodes_quality_multistart,
    _DryRunTensor,
    _label_dims,
    _path_score,
    _SearchNode,
)

from .slice_replay import (
    _EIGHT_RANK_LIMIT,
    _LARGE_ROW_LIMIT,
    _PACKED_REPLAY_LIMIT,
    _PACKED_TAPE_LIMIT,
    _PREPARED_GRID_LIMIT,
    _SINGLE_REAL_TAPE_LIMIT,
    _STREAMED_COMPLEX_LIMIT,
)
from .training_subtrees import anneal_tree, refine_subtrees
from .training_sweep import (
    _GENERAL_NODE_LIMIT,
    _SWEEP_NODE_LIMIT,
    _LiveOperands,
    diagonal_sweep,
    paired_row_sweep,
)

# Bound ordinary execution when a wide prepared grid cannot replay.
# Ten binary cuts cap the fallback task list at 1024 assignments.
_WIDE_GRID_BITS = 10
_PROJECTION_NODE_LIMIT = _PACKED_REPLAY_LIMIT


@dataclass(frozen=True)
class _TrainingLayout:
    inputs: tuple[tuple[tuple[int, ...], torch.Size], ...]
    dims: Mapping[int, int]
    internal: tuple[int, ...]
    batch_label: int


_last_layout: ContextVar[_TrainingLayout | None] = ContextVar(
    "tn_training_layout", default=None
)


def _training_layout(nodes: Sequence[TensorNetworkNode]) -> _TrainingLayout:
    """Share the validated label census between cut selection and reverse.

    Only labels and extents determine this metadata. Output labels are
    excluded by the caller, and no tensors or autograd history are cached.
    """
    cached = _last_layout.get()
    if (
        cached is not None
        and len(cached.inputs) == len(nodes)
        and all(
            node.labels == labels and node.tensor.shape == shape
            for node, (labels, shape) in zip(nodes, cached.inputs, strict=True)
        )
    ):
        return cached
    inputs = tuple((tuple(node.labels), node.tensor.shape) for node in nodes)
    dims = _label_dims(nodes)
    counts: Counter[int] = Counter()
    fixed: set[int] = set()
    for labels, shape in inputs:
        counts.update(labels)
        if sum(dim > 1 for dim in shape) < 2:
            fixed.update(labels)
    layout = _TrainingLayout(
        inputs,
        MappingProxyType(dims),
        tuple(k for k, count in counts.items() if count >= 2 and k not in fixed),
        max(dims, default=-1) + 1,
    )
    if len(nodes) <= _PROJECTION_NODE_LIMIT:
        _last_layout.set(layout)
    return layout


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


@lru_cache(maxsize=8)
def _project_binary_cuts(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    count: int,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Score cuts on immutable path metadata without retaining gate tensors."""
    original = _direct_binary_cuts(path, operands_spec, outputs, eligible, count)
    if count <= 2 or not original[1]:
        return original
    previous = _path_score(original[1])
    if previous[0] < 65536:
        return original

    # Wider partitions can lock in an expensive early cut. Try the refined
    # four-slice tree once, restoring all bonds before selecting wider cuts.
    _, seed = _project_binary_cuts(path, operands_spec, outputs, eligible, 2)
    restored = _restore_bonds(seed, operands_spec, outputs)
    if not restored:
        return original
    candidate = _project_cuts(
        restored,
        operands_spec,
        outputs,
        eligible,
        count,
        True,
        skip_cut=frozenset(original[0]),
    )
    if not candidate[1]:
        return original
    current = _path_score(candidate[1])
    if any(x > y for x, y in zip(current, previous, strict=True)):
        return original
    # Keep the existing order for estimated savings below five percent.
    old_cost = previous[1] + DEFAULT_WRITE_WEIGHT * previous[2]
    new_cost = current[1] + DEFAULT_WRITE_WEIGHT * current[2]
    return candidate if new_cost * 100 <= old_cost * 95 else original


def _direct_binary_cuts(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    count: int,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    original = _choose_cuts(path, operands_spec, outputs, eligible, count, False)
    if not original[1] or _path_score(original[1])[0] < 8192:
        return original
    candidate = _choose_cuts(path, operands_spec, outputs, eligible, count, True)
    if candidate[1]:
        previous = _path_score(original[1])
        current = _path_score(candidate[1])
        if current != previous and all(
            x <= y for x, y in zip(current, previous, strict=True)
        ):
            original = candidate
    # Slicing can change the optimal tree, which in turn changes the most
    # useful cuts. Only revisit large intermediates on a cache miss.
    for iteration in range(2):
        labels, projected = original
        score = _path_score(projected)
        if score[0] < 65536:
            break
        restored = _restore_bonds(projected, operands_spec, outputs)
        if not restored:
            break
        candidate = _project_cuts(
            restored,
            operands_spec,
            outputs,
            eligible,
            count,
            True,
            skip_cut=frozenset(labels) if iteration == 0 else None,
        )
        if not candidate[1]:
            break
        updated = _path_score(candidate[1])
        if any(x > y for x, y in zip(updated, score, strict=True)) or updated == score:
            break
        original = candidate
        if set(labels) == set(candidate[0]):
            break
    return original


def _restore_bonds(
    projected: tuple[PairContractionStep, ...],
    operands: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
) -> tuple[PairContractionStep, ...]:
    """Replay the projected tree on uncut leaves before scoring new cuts.

    The projected labels and sizes no longer contain the sliced bonds. Only
    the tree topology may be reused. Ambiguous names cannot identify it.
    """
    leaves = [
        _SearchNode(
            tensor=_DryRunTensor(shape, torch.float32), labels=labels, name=name
        )
        for name, labels, shape in operands
    ]
    slots = {node.name: i for i, node in enumerate(leaves)}
    if len(slots) != len(leaves) or len(projected) != len(leaves) - 1:
        return ()
    active = _LiveOperands(len(leaves))
    for step in projected:
        name = f"({step.left},{step.right})"
        if name in slots:
            return ()
        try:
            slots[name] = active.merge(slots[step.left], slots[step.right])
        except (KeyError, ValueError):
            return ()
    return _pair_steps_from_dynamic_path(leaves, outputs, active.pairs)


@lru_cache(maxsize=2)
def _unsliced_path(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    refine: bool,
) -> tuple[PairContractionStep, ...]:
    """Share the two initial trees across cut counts without caching tensors."""
    return _rotate_binary_path(path, operands_spec, outputs, frozenset(), refine)


def _choose_cuts(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    count: int,
    refine: bool,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Score cuts on immutable path metadata without retaining gate tensors."""
    path = _unsliced_path(path, operands_spec, outputs, refine)
    return _project_cuts(path, operands_spec, outputs, eligible, count, refine)


def _project_cuts(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    count: int,
    refine: bool,
    *,
    skip_cut: frozenset[int] | None = None,
    write_weight: int = DEFAULT_WRITE_WEIGHT,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Project a fixed unsliced topology and optimize its sliced tree."""
    chosen: list[int] = []
    operands = [set(step.left_labels + step.right_labels) for step in path]
    # Index the steps touched by each bond. Cutting it halves the products
    # of those steps, and halves writes only where it survives in the output.
    # Update just these contributions instead of rescanning the entire tree.
    uses: dict[int, list[int]] = {}
    savings: dict[int, int] = {}
    products = [step.estimated_cost for step in path]
    writes = [step.intermediate_size for step in path]
    for i, labels in enumerate(operands):
        for label in labels & eligible:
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
    return tuple(chosen), _rotate_binary_path(
        tuple(projected), operands_spec, outputs, cut, refine, write_weight
    )


def _brickwork_layers(plan: TensorNetworkExpectationPlan) -> bool:
    """Recognize alternating open-chain pairs after complete single-site rows."""
    width = plan.n_qubits
    if width < 2:
        return False
    half, remainder = divmod(len(plan.nodes) - width - 1, 2)
    if remainder or half <= width:
        return False
    for offset in (0, half):
        position = offset + width
        parity = 0
        while position < offset + half:
            row = plan.nodes[position : position + width]
            position += width
            stop = position + (width - parity) // 2
            if stop > offset + half or any(
                sum(dim == 2 for dim in node.tensor.shape) != 2 for node in row
            ):
                return False
            for wire, gate in zip(
                range(parity, width - 1, 2), plan.nodes[position:stop], strict=True
            ):
                if sum(dim == 2 for dim in gate.tensor.shape) != 4:
                    return False
                if gate.labels[-2:] != (row[wire].labels[-2], row[wire + 1].labels[-2]):
                    return False
            position = stop
            parity ^= 1
    return True


def select_training_cuts(
    plan: TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    *,
    wide_sweep: tuple[PairContractionStep, ...] = (),
) -> TensorNetworkSlicingPlan:
    """Keep the existing cut unless work drops without increasing peak or tape."""
    count = len(slicing.sliced_labels)
    if (
        plan.bsz != 1
        or len(plan.nodes) > _PROJECTION_NODE_LIMIT
        or not 1 <= count <= 8
        or slicing.slice_shape != (2,) * count
        or not slicing.budget_satisfied
        or slicing.canonicalize_unit_extent_labels
        or slicing.contraction_path
        or slicing.peak_size < 16384
    ):
        return slicing
    counts: Counter[int] = Counter()
    excluded = set(plan.output_labels)
    binary: set[int] = set()
    for node in plan.nodes:
        if len(set(node.labels)) != len(node.labels):
            return slicing
        counts.update(node.labels)
        if sum(dim > 1 for dim in node.tensor.shape) < 2:
            excluded.update(node.labels)
        for label, dim in zip(node.labels, node.tensor.shape, strict=True):
            if dim == 2:
                binary.add(label)
            elif dim != 1:
                return slicing
    if binary.intersection(plan.output_labels) or any(
        counts[label] != 2 for label in binary
    ):
        return slicing
    eligible = frozenset(binary - excluded)
    if len(eligible) < count:
        return slicing
    specs = tuple(
        (node.name, node.labels, tuple(node.tensor.shape)) for node in plan.nodes
    )
    # Keep general tree refinement bounded. Alternating disjoint pairs
    # have no diagonal sweep, but the unsliced tree is already available.
    wide = (
        len(plan.nodes) > _GENERAL_NODE_LIMIT
        and not _brickwork_layers(plan)
        and not any(
            n.name.startswith(("ket:control:", "target:ket:")) for n in plan.nodes
        )
    )
    if wide and len(plan.nodes) > _SWEEP_NODE_LIMIT:
        return slicing
    labels: tuple[int, ...]
    path: tuple[PairContractionStep, ...]
    if wide:
        sweep = wide_sweep or diagonal_sweep(plan)
        if not sweep:
            return slicing
        labels, path = (), ()
    else:
        initial = plan.quality_multistart_path()
        labels, path = _project_binary_cuts(
            initial, specs, plan.output_labels, eligible, count
        )
        sweep = diagonal_sweep(plan) if path and _path_score(path)[0] >= 65536 else ()
        if (
            not sweep
            and path
            and count in (2, 3)
            and len(plan.nodes) <= _GENERAL_NODE_LIMIT
            and _path_score(path)[0] >= 8192
            # Restrict the extra cold search to low-degree graphs.
            # Dense two-site gates retain the bond restoration strategy.
            and all(sum(d > 1 for d in shape) <= 3 for _, _, shape in specs)
        ):
            # A write penalty can lock in a large product before slicing.
            # Try cheaper products on the original graph and its projection.
            # Keep only Pareto improvements over the existing sliced tree.
            incumbent = _path_score(path)
            for penalty in (0, 1):
                start = _rotate_binary_path(
                    initial, specs, plan.output_labels, frozenset(), True, penalty
                )
                alternative, trial = _project_cuts(
                    start,
                    specs,
                    plan.output_labels,
                    eligible,
                    count,
                    True,
                    write_weight=penalty,
                )
                if not trial:
                    continue
                score = _path_score(trial)
                if score != incumbent and all(
                    x <= y for x, y in zip(score, incumbent, strict=True)
                ):
                    labels, path, incumbent = alternative, trial, score
    if sweep:
        # For wide sweeps the reverse needs each intermediate again.
        # Favor larger matrix products over writing a long chain of
        # nearly identical frontiers. Each binary cut can reduce each
        # write by at most half. Use the strongest rotation penalty if
        # even that optimistic estimate exceeds two GiB per slice.
        weight = (
            128
            if _path_score(sweep)[2] * slicing.element_size_bytes
            > (2 << 30) * slicing.n_slices
            else DEFAULT_WRITE_WEIGHT
        )
        alternative, candidate = _project_cuts(
            sweep,
            specs,
            plan.output_labels,
            eligible,
            count,
            True,
            write_weight=weight,
        )
        if wide:
            labels, path = alternative, candidate
        elif candidate:
            current = _path_score(path)
            proposed = _path_score(candidate)
            if proposed != current and all(
                x <= y for x, y in zip(proposed, current, strict=True)
            ):
                labels, path = alternative, candidate
    if not path:
        return slicing
    peak, cost, writes = _path_score(path)
    if peak > slicing.peak_size or cost >= slicing.per_slice_cost:
        return slicing
    sample = _slice_nodes(plan.nodes, dict.fromkeys(slicing.sliced_labels, 0))
    previous = _contract_nodes_quality_multistart(sample, plan.output_labels)
    if writes > _path_score(previous)[2]:
        return slicing
    # A rank-25 binary intermediate plus the batch label cannot use
    # real replay. Try at most four assignments per original slice and
    # accept only a reduction in total arithmetic and intermediate writes.
    if (
        not sweep
        and count in (2, 3)
        and slicing.element_size_bytes == 16
        and peak >= 1 << 25
    ):
        extra, smaller = _project_binary_cuts(
            plan.quality_multistart_path(), specs, plan.output_labels, eligible, 4
        )
        if smaller:
            new_peak, new_cost, new_writes = _path_score(smaller)
            factor = 1 << (4 - count)
            inputs = sum(node.tensor.numel() for node in plan.nodes)
            if (
                new_peak <= 1 << 24
                and new_cost * factor < cost
                and new_writes * factor < writes
                and (new_writes + inputs) * slicing.element_size_bytes
                <= _SINGLE_REAL_TAPE_LIMIT
            ):
                labels, path = extra, smaller
                peak, cost = new_peak, new_cost
    # An extra binary cut can keep a wide sweep inside one replay tape.
    # Decide from topology alone so all ranks agree, including when their
    # free memory differs. Count unsliced leaves as a conservative bound.
    if (
        sweep
        and path is candidate
        and count <= 2
        and slicing.element_size_bytes == 16
        and writes * slicing.element_size_bytes > _SINGLE_REAL_TAPE_LIMIT
    ):
        extra, smaller = _project_cuts(
            sweep,
            specs,
            plan.output_labels,
            eligible,
            count + 1,
            True,
            write_weight=weight,
        )
        new_peak, new_cost, new_writes = _path_score(smaller)
        inputs = sum(node.tensor.numel() for node in plan.nodes)
        # Bound total writes and allow at most 5% more arithmetic across
        # both children. A lower peak alone cannot justify extra work.
        if (
            smaller
            and new_peak < peak
            and new_writes * 2 <= writes
            and new_cost * 2 < slicing.per_slice_cost
            and new_cost * 2 * 100 <= cost * 105
            and (new_writes + inputs) * slicing.element_size_bytes
            <= _SINGLE_REAL_TAPE_LIMIT
        ):
            labels, path = extra, smaller
            peak, cost = new_peak, new_cost
    # Peak rank alone can hide a large sum of saved intermediates.
    # If a single binary slice still exceeds the real replay budget, try
    # the next four seeded trees before falling back to eager execution.
    # Use only topology metadata so every worker makes the same decision.
    if (
        not sweep
        and len(labels) == count
        and count in (2, 3)
        and slicing.element_size_bytes == 16
        and writes * slicing.element_size_bytes > _SINGLE_REAL_TAPE_LIMIT
    ):
        inputs = sum(node.tensor.numel() for node in plan.nodes)
        for spatial in (False, True):
            alternate = (
                paired_row_sweep(plan)
                if spatial
                else _contract_nodes_quality_multistart(
                    plan.nodes, plan.output_labels, seed=4
                )
            )
            if not alternate or alternate == plan.quality_multistart_path():
                continue
            cuts, retry = _choose_cuts(
                alternate, specs, plan.output_labels, eligible, count, True
            )
            if not retry:
                continue
            rank_peak, work, volume = _path_score(retry)
            # The row sweep can trade arithmetic for a much smaller tape.
            # Require lower weighted cost and cap extra products at 20%.
            if (
                rank_peak <= min(peak, 1 << 24)
                and (volume + inputs) * slicing.element_size_bytes
                <= _SINGLE_REAL_TAPE_LIMIT
                and work < slicing.per_slice_cost
                and work * 5 <= cost * (6 if spatial else 5)
                and work + DEFAULT_WRITE_WEIGHT * volume
                <= cost + DEFAULT_WRITE_WEIGHT * writes
            ):
                labels, path = cuts, retry
                peak, cost = rank_peak, work
                break
    n_slices = 1 << len(labels)
    total = cost * n_slices
    return replace(
        slicing,
        sliced_labels=labels,
        slice_shape=(2,) * len(labels),
        n_slices=n_slices,
        contraction_path=path,
        peak_size=peak,
        peak_bytes=peak * slicing.element_size_bytes,
        per_slice_cost=cost,
        total_estimated_cost=total,
        recomputation_factor=(
            total / slicing.baseline_estimated_cost
            if slicing.baseline_estimated_cost
            else 1.0
        ),
        contraction_path_source="native_training",
    )


# Only immutable layout metadata survives between training calls.
_CutInput = tuple[str, tuple[int, ...], torch.Size, torch.dtype, torch.device]


def _cut_input(node: TensorNetworkNode) -> _CutInput:
    return (
        node.name,
        node.labels,
        node.tensor.shape,
        node.tensor.dtype,
        node.tensor.device,
    )


_last_cuts: ContextVar[
    tuple[tuple[object, ...], tuple[_CutInput, ...], TensorNetworkSlicingPlan] | None
] = ContextVar("tn_training_cuts", default=None)


def _wide_training_cuts(
    plan: TensorNetworkExpectationPlan, labels: tuple[int, ...]
) -> TensorNetworkSlicingPlan | None:
    """Use the actual unsliced sweep as the work reference on wide plans.

    The unsliced multistart path is never projected above the general node
    limit. Search the original sliced network as usual, retaining the same
    acceptance checks. Return to the standard planner on any fallback.
    """
    if (
        not _GENERAL_NODE_LIMIT < len(plan.nodes) <= _SWEEP_NODE_LIMIT
        or plan.bsz != 1
        or not 1 <= len(labels) <= 8
        or len(set(labels)) != len(labels)
    ):
        return None
    layout = _training_layout(plan.nodes)
    if any(k in plan.output_labels or layout.dims.get(k) != 2 for k in labels):
        return None
    sweep = diagonal_sweep(plan)
    if not sweep:
        return None
    sample = _slice_nodes(plan.nodes, dict.fromkeys(labels, 0))
    previous = _contract_nodes_quality_multistart(sample, plan.output_labels)
    peak, cost, _ = _path_score(previous)
    size = max(node.tensor.element_size() for node in plan.nodes)
    count = 1 << len(labels)
    original = TensorNetworkSlicingPlan(
        sliced_labels=labels,
        slice_shape=(2,) * len(labels),
        n_slices=count,
        per_slice_cost=cost,
        total_estimated_cost=cost * count,
        peak_size=peak,
        peak_bytes=peak * size,
        element_size_bytes=size,
        baseline_estimated_cost=_path_score(sweep)[1],
    )
    selected = select_training_cuts(plan, original, wide_sweep=sweep)
    return None if selected is original else selected


def automatic_training_cuts(
    plan: TensorNetworkExpectationPlan,
    labels: tuple[int, ...],
    *,
    materialize: bool = False,
    chain: bool = False,
) -> TensorNetworkSlicingPlan:
    """Reuse the last projected path without retaining the gate tensors."""
    key = (plan.n_qubits, plan.bsz, plan.output_labels, labels, materialize, chain)
    cached = _last_cuts.get()
    # Compare one input at a time. Materializing thousands of temporary
    # tuples on every hit can stall a rank before the next collective.
    if (
        cached is not None
        and cached[0] == key
        and len(cached[1]) == len(plan.nodes)
        and all(
            _cut_input(node) == previous
            for node, previous in zip(plan.nodes, cached[1], strict=True)
        )
    ):
        return cached[2]
    selected = _grid_cuts(plan, labels, chain=chain)
    if selected is None:
        selected = _wide_training_cuts(plan, labels)
    if selected is None:
        selected = select_training_cuts(plan, plan.slicing_plan(sliced_labels=labels))
    if (
        materialize
        and not selected.contraction_path
        and len(plan.nodes) <= _PROJECTION_NODE_LIMIT
    ):
        # A small cone often needs no path refinement. Preserve the default
        # sliced order explicitly so it is eligible for packed graph replay.
        sample = _slice_nodes(plan.nodes, dict.fromkeys(selected.sliced_labels, 0))
        path = replace(plan, nodes=sample, path=()).quality_multistart_path()
        selected = replace(
            selected, contraction_path=path, contraction_path_source="native_training"
        )
    _last_cuts.set((key, tuple(map(_cut_input, plan.nodes)), selected))
    return selected


def training_batch_width(
    plan: TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    tasks: dict[int, int],
) -> int:
    """Batch small projected CPU tapes when every rank has complete batches."""
    if (
        slicing.contraction_path_source != "native_training"
        or not slicing.contraction_path
        or plan.nodes[0].tensor.device.type != "cpu"
        or torch.is_autocast_enabled("cpu")
        or torch.are_deterministic_algorithms_enabled()
    ):
        return 1
    # This bounds logical inputs and forward tape, excluding solver workspace.
    inputs = sum(
        node.tensor.numel() * node.tensor.element_size() for node in plan.nodes
    )
    outputs = sum(pair.intermediate_size for pair in slicing.contraction_path)
    member_bytes = inputs + outputs * slicing.element_size_bytes
    for width in (8, 4, 2):
        if width * member_bytes <= 96 * 1024**2 and all(
            count % width == 0 for count in tasks.values()
        ):
            return width
    return 1


def _group_local_cuts(
    nodes: Sequence[TensorNetworkNode],
    path: tuple[PairContractionStep, ...],
    cuts: tuple[int, ...],
    rank_bits: int,
) -> tuple[int, ...]:
    """Place the cheapest local group just before the rank-owned suffix."""
    bits = {label: 1 << i for i, label in enumerate(cuts)}
    deps = {node.name: sum(bits.get(k, 0) for k in node.labels) for node in nodes}
    costs: Counter[int] = Counter()
    for step in path:
        mask = deps[step.left] | deps[step.right]
        deps[f"({step.left},{step.right})"] = mask
        costs[mask] += (
            step.estimated_cost + DEFAULT_WRITE_WEIGHT * step.intermediate_size
        )

    def repeated(group: tuple[int, ...]) -> int:
        variable = sum(bits[k] for k in group)
        return sum(cost for mask, cost in costs.items() if mask & variable)

    count = min(2, len(cuts) - rank_bits)
    group = min(combinations(cuts, count), key=repeated)
    fixed = tuple(k for k in cuts if k not in group)
    return fixed[:-rank_bits] + group + fixed[-rank_bits:]


def _recover_grid_cuts(
    orders: Sequence[tuple[tuple[PairContractionStep, ...], int]],
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    peak_limit: int,
    inputs: int,
    size: int,
    rank_bits: int,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Compare total work across feasible streamed row and column trees."""
    best = None
    # Each extra bit doubles the assignments. Keep the packed leaf bound
    # even before slicing shrinks the inputs. Capture still streams at most
    # four rows at a time, independently of the number of local assignments.
    max_bits = rank_bits + 4
    while max_bits > rank_bits and (inputs << (max_bits - rank_bits)) > 262144:
        max_bits -= 1
    if max_bits < 5:
        return (), ()
    # If every admissible projection fails, use one extra cut as a
    # search seed only. Restore at least one bond before execution.
    for bits in range(5, min(len(eligible), max_bits + 1) + 1):
        if bits > max_bits and best is not None:
            break
        for order, weight in orders:
            cuts, path = _project_cuts(
                order, specs, outputs, eligible, bits, True, write_weight=weight
            )
            peak, cost, writes = _path_score(path)
            if (
                not path
                or peak > peak_limit
                or (inputs + writes) * size > _LARGE_ROW_LIMIT
            ):
                continue
            score = (cost + DEFAULT_WRITE_WEIGHT * writes) << bits
            if best is None or score < best[0]:
                best = (score, cuts, path)
    if best is None:
        return (), ()
    total, cuts, path = best
    # Only refine expensive streamed recoveries. Wider partitions can
    # hide better local rotations until the cut dimensions disappear.
    if len(cuts) < 6:
        return cuts, path
    seed_only = len(cuts) > max_bits
    _, _, volume = _path_score(path)
    cut = frozenset(cuts)
    roots = [path]
    for _ in range(2):
        candidates = []
        for root in roots:
            for trial in _annealed_orders(root, specs, outputs, cut=cut):
                peak, cost, writes = _path_score(trial)
                score = (cost + DEFAULT_WRITE_WEIGHT * writes) << len(cuts)
                if (
                    peak <= peak_limit
                    and (seed_only or writes <= volume)
                    and score < total
                ):
                    candidates.append((score, trial))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0])
        roots = [trial for _, trial in candidates[:2]]
        total, path = candidates[0]

    # Restore the original axes before trying one fewer cut. Bound both
    # the extra live bytes and the total work, including all assignments.
    if not seed_only and total * 4 > best[0] * 3:
        return best[1], best[2]
    restored = _restore_bonds(path, specs, outputs)
    if restored:
        trial_cuts, trial_path = _project_cuts(
            restored, specs, outputs, eligible, len(cuts) - 1, True
        )
        peak, cost, writes = _path_score(trial_path)
        if (
            trial_path
            and peak <= peak_limit
            and (seed_only or writes * 8 <= volume * 9)
            and (writes + inputs) * size <= _LARGE_ROW_LIMIT
            and (
                seed_only
                or ((cost + DEFAULT_WRITE_WEIGHT * writes) << len(trial_cuts)) < total
            )
        ):
            return trial_cuts, trial_path
    return ((), ()) if seed_only else (cuts, path)


def _column_cuts(
    root: tuple[PairContractionStep, ...],
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    peak_limit: int,
    inputs: int,
    size: int,
    row_orders: Sequence[tuple[PairContractionStep, ...]],
    rank_bits: int,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Find a compact five-cut tree, then trade writes for fewer products."""
    # Start with the existing memory-first search. For ordinary streamed
    # rows, try two lower write penalties on the same starting tree.
    orders = _annealed_orders(root, specs, outputs, ((0, 1024), (0, 32), (1, 64)))
    best = None
    budget = _LARGE_ROW_LIMIT
    for order in orders:
        cuts, path = _project_cuts(
            order, specs, outputs, eligible, 5, True, write_weight=512
        )
        peak, work, writes = _path_score(path)
        row_bytes = (writes + inputs) * size
        if not path or peak > peak_limit or row_bytes > budget:
            if best is None:
                # Preserve every previously accepted plan. Only expand
                # the search when the memory-first column tree also fails.
                candidates = [(row, DEFAULT_WRITE_WEIGHT) for row in row_orders]
                candidates.extend((tree, 512) for tree in (order, *orders))
                return _recover_grid_cuts(
                    candidates,
                    specs,
                    outputs,
                    eligible,
                    peak_limit,
                    inputs,
                    size,
                    rank_bits,
                )
            continue
        score = work + DEFAULT_WRITE_WEIGHT * writes
        if best is None:
            best = (cuts, path)
            if row_bytes > _STREAMED_COMPLEX_LIMIT:
                break
            budget = _STREAMED_COMPLEX_LIMIT
            # Leave headroom for the loss of cross-slice subtree reuse.
            target = 3 * score // 4
        elif score <= target:
            return cuts, path
    return best or ((), ())


def _grid_cuts(
    plan: TensorNetworkExpectationPlan,
    labels: tuple[int, ...],
    *,
    stage_seed: bool = False,
    chain: bool = False,
) -> TensorNetworkSlicingPlan | None:
    """Project exposed control bonds directly without a general tree search.

    A stage seed only supplies topology to the partitioner. It may exceed
    the ordinary tape budget and must never be executed directly. The
    independent fallback and captured schedule each check their own tape.
    """
    prepared = any(node.name.endswith(":prepared") for node in plan.nodes)
    small_grid = not chain and len(plan.nodes) <= min(
        _GENERAL_NODE_LIMIT, _SWEEP_NODE_LIMIT
    )
    if (
        (len(plan.nodes) > _PREPARED_GRID_LIMIT and not stage_seed)
        or len(labels) not in (2, 3)
        or (small_grid and not prepared)
        or not any(x.name.endswith(":crossing") for x in plan.nodes)
    ):
        return None
    sweep = paired_row_sweep(plan, chain=chain)
    if not sweep:
        return None
    layout = _training_layout(plan.nodes)
    eligible = (
        frozenset(k for k, d in layout.dims.items() if d == 2)
        - frozenset(plan.output_labels)
        - frozenset(
            k for node in plan.nodes if node.tensor.numel() < 4 for k in node.labels
        )
    )
    if (
        not set(labels) <= set(layout.dims)
        or len(set(labels)) != len(labels)
        or any(layout.dims[k] != 2 for k in labels)
        or len(eligible) < len(labels)
    ):
        return None
    specs = tuple(
        (node.name, node.labels, tuple(node.tensor.shape)) for node in plan.nodes
    )
    # Compact replay can drop the batch axis even for a rank-25
    # intermediate. Avoid doubling the slice count just to fit that
    # axis. If one row exceeds the replay budget, retry with a third
    # cut. Only use shared layout metadata so all ranks agree.
    size = max(node.tensor.element_size() for node in plan.nodes)
    inputs = sum(node.tensor.numel() for node in plan.nodes)
    peak_limit = 1 << (25 if prepared else 24)
    counts: tuple[int, ...] = (
        (2, 3) if prepared and len(labels) == 2 else (len(labels),)
    )
    if prepared and len(plan.nodes) > _PACKED_REPLAY_LIMIT and not stage_seed:
        counts = (*counts, _WIDE_GRID_BITS)
    # A compact double layer can still overflow the complex replay tape.
    # Score both axes and a product-first rotation before adding a cut.
    tape_limit = _SINGLE_REAL_TAPE_LIMIT
    if small_grid and not stage_seed:
        tape_limit = _PACKED_TAPE_LIMIT
        # One additional cut still fits four assignments per rank.
        counts = (*counts, 4)
    # Changing the number of cuts only changes the projections.
    starts: list[tuple[tuple[PairContractionStep, ...], int]] = []
    for count in counts:
        if len(eligible) < count:
            return None
        if stage_seed:
            # This topology is only scored after independent stage cuts.
            # Minimize products first. The rank cuts shrink the saved
            # intermediates before the replay memory check.
            start = _rotate_binary_path(
                sweep, specs, plan.output_labels, frozenset(), True, 0
            )
            cuts, path = _project_cuts(
                start, specs, plan.output_labels, eligible, count, True
            )
        else:
            cuts, path = _choose_cuts(
                sweep, specs, plan.output_labels, eligible, count, True
            )
        peak, cost, writes = _path_score(path)
        if small_grid and not stage_seed and peak >= 1 << 18:
            if not starts:
                other = paired_row_sweep(plan, column_first=True)
                for order, weight in (
                    (sweep, 0),
                    (sweep, 1),
                    (other, DEFAULT_WRITE_WEIGHT),
                ):
                    if order:
                        starts.append(
                            (
                                _rotate_binary_path(
                                    order,
                                    specs,
                                    plan.output_labels,
                                    frozenset(),
                                    True,
                                    weight,
                                ),
                                weight,
                            )
                        )
            for start, weight in starts:
                trial, candidate = _project_cuts(
                    start,
                    specs,
                    plan.output_labels,
                    eligible,
                    count,
                    True,
                    write_weight=weight,
                )
                if not candidate:
                    continue
                high, work, volume = _path_score(candidate)
                if (
                    high <= min(peak, peak_limit)
                    and (volume + inputs) * size <= tape_limit
                    and (
                        work + DEFAULT_WRITE_WEIGHT * volume
                        < cost + DEFAULT_WRITE_WEIGHT * writes
                        or (writes + inputs) * size > tape_limit
                    )
                ):
                    peak, cost, writes = high, work, volume
                    cuts, path = trial, candidate
        if small_grid and not stage_seed and count == 4:
            # Only pay for wider exploration after both ordinary sweeps
            # failed the packed tape check. Try to recover a cut as well.
            initial = (
                starts[0][0]
                if starts
                else _rotate_binary_path(
                    sweep, specs, plan.output_labels, frozenset(), True, 0
                )
            )
            limit = _STREAMED_COMPLEX_LIMIT
            orders = []
            for order in _annealed_orders(initial, specs, plan.output_labels):
                orders.append(order)
                for bits in (3, 4):
                    trial, candidate = _project_cuts(
                        order, specs, plan.output_labels, eligible, bits, True
                    )
                    if not candidate:
                        continue
                    high, work, volume = _path_score(candidate)
                    if high > peak_limit or (volume + inputs) * size > limit:
                        continue
                    if (
                        (writes + inputs) * size > limit
                        or peak > peak_limit
                        or ((work + DEFAULT_WRITE_WEIGHT * volume) << bits)
                        < ((cost + DEFAULT_WRITE_WEIGHT * writes) << len(cuts))
                    ):
                        cuts, path = trial, candidate
                        peak, cost, writes = high, work, volume
                    break
            # One more bond fits eight streamed rows per rank on four
            # devices. Only try it after every smaller projection failed.
            # Use the unsliced input size as a conservative leaf bound.
            if (
                (peak > peak_limit or (writes + inputs) * size > limit)
                and len(eligible) >= 5
                and inputs * 8 <= 262144
            ):
                for order in orders:
                    trial, candidate = _project_cuts(
                        order, specs, plan.output_labels, eligible, 5, True
                    )
                    if not candidate:
                        continue
                    high, work, volume = _path_score(candidate)
                    if high <= peak_limit and (volume + inputs) * size <= limit:
                        cuts, path = trial, candidate
                        peak, cost, writes = high, work, volume
                        break
                else:
                    # A product-first sweep may keep too many wide boundaries
                    # alive. Retry across columns with a higher write penalty.
                    other = paired_row_sweep(plan, column_first=True)
                    if other:
                        root = _rotate_binary_path(
                            other, specs, plan.output_labels, frozenset(), True, 0
                        )
                        trial, candidate = _column_cuts(
                            root,
                            specs,
                            plan.output_labels,
                            eligible,
                            peak_limit,
                            inputs,
                            size,
                            orders,
                            len(labels),
                        )
                        if candidate:
                            cuts, path = trial, candidate
                            peak, cost, writes = _path_score(path)
                            limit = _LARGE_ROW_LIMIT
            # If only one local bit remains, try to eliminate it. Use
            # the cell boundary tree and favor writes during projection
            # to fit the larger row. Compare total work across all slices.
            if len(cuts) == 3 and len(labels) == 2:
                tree = paired_row_sweep(plan, partition=True)
                root = _rotate_binary_path(
                    tree, specs, plan.output_labels, frozenset(), True, 0
                )
                for order in _annealed_orders(root, specs, plan.output_labels):
                    trial, candidate = _project_cuts(
                        order,
                        specs,
                        plan.output_labels,
                        eligible,
                        2,
                        True,
                        write_weight=16 * DEFAULT_WRITE_WEIGHT,
                    )
                    if not candidate:
                        continue
                    high, work, volume = _path_score(candidate)
                    if (
                        high <= peak_limit
                        and (volume + inputs) * size <= limit
                        and ((work + DEFAULT_WRITE_WEIGHT * volume) << 2)
                        < ((cost + DEFAULT_WRITE_WEIGHT * writes) << len(cuts))
                    ):
                        cuts, path = trial, candidate
                        peak, cost, writes = high, work, volume
            tape_limit = limit
        if stage_seed or (
            peak <= peak_limit and (writes + inputs) * size <= tape_limit
        ):
            break
    else:
        return None
    if (
        not stage_seed
        and small_grid
        and len(labels) < len(cuts) <= 7
        and (writes + inputs) * size > _PACKED_TAPE_LIMIT
    ):
        cuts = _group_local_cuts(plan.nodes, path, cuts, len(labels))
    count = 1 << len(cuts)
    baseline = _path_score(sweep)[1]
    return TensorNetworkSlicingPlan(
        sliced_labels=cuts,
        slice_shape=(2,) * len(cuts),
        n_slices=count,
        per_slice_cost=cost,
        total_estimated_cost=cost * count,
        peak_size=peak,
        peak_bytes=peak * size,
        element_size_bytes=size,
        baseline_estimated_cost=baseline,
        recomputation_factor=cost * count / baseline,
        contraction_path=path,
        contraction_path_source="native_training",
    )
