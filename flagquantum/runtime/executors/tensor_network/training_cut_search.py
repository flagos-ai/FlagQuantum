"""Recover streamed grid cut trees for tensor-network training."""

from collections.abc import Sequence
from typing import Literal

from flagquantum.simulation.tensor_network.models import (
    DEFAULT_WRITE_WEIGHT,
    PairContractionStep,
)
from flagquantum.simulation.tensor_network.path_search import _path_score

from .slice_replay import _LARGE_ROW_LIMIT, _STREAMED_COMPLEX_LIMIT
from .training_rotations import (
    _DEFAULT_TRIALS,
    _annealed_orders,
    _project_cuts,
    _restore_bonds,
)

# Bound ordinary execution when a wide prepared grid cannot replay.
# Ten binary cuts cap the fallback task list at 1024 assignments.
_WIDE_GRID_BITS = 10


def _recover_grid_cuts(
    orders: Sequence[tuple[tuple[PairContractionStep, ...], int]],
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    peak_limit: int,
    inputs: int,
    size: int,
    rank_bits: int,
    *,
    mode: Literal["ordinary", "adaptive", "streamed"] = "ordinary",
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
    # The ordinary search uses one extra cut as a temporary seed. It
    # is also the first executable width for a streamed retry, so project
    # that width only once and share the best tree between refinements.
    wide = mode != "ordinary" and max_bits == rank_bits + 4 and size == 16
    if mode == "streamed" and not wide:
        return (), ()
    first = max_bits + 1 if mode == "streamed" else 5
    limit = _WIDE_GRID_BITS if wide else max_bits
    for bits in range(first, min(len(eligible), limit + 1) + 1):
        if best is not None and bits > max_bits:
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
    args = (best, specs, outputs, eligible, peak_limit, inputs, size)
    bits = len(best[1])
    if mode != "streamed" and bits <= max_bits + 1:
        result = _refine_grid_cuts(*args, seed_only=bits > max_bits, streamed=False)
        if result[1] or not wide:
            return result
    return _refine_grid_cuts(*args, seed_only=bits > limit, streamed=True)


def _refine_grid_cuts(
    best: tuple[int, tuple[int, ...], tuple[PairContractionStep, ...]],
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    peak_limit: int,
    inputs: int,
    size: int,
    *,
    seed_only: bool,
    streamed: bool,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Refine a projected tree, restoring a bond for search-only seeds."""
    total, cuts, path = best
    if len(cuts) < 6:
        return cuts, path
    _, _, volume = _path_score(path)
    cut = frozenset(cuts)
    # Wide partitions replay the same tree many times. Explore rotations
    # with a second write penalty and let intermediate search trees exceed
    # the original volume. Only the final tree is eligible for execution.
    trials = _DEFAULT_TRIALS
    search_volume = volume
    if streamed:
        trials += tuple((seed, 16 * DEFAULT_WRITE_WEIGHT) for seed, _ in trials)
        search_volume = min(2 * volume, _LARGE_ROW_LIMIT // size - inputs)
    roots = [path]
    for _ in range(2):
        candidates = []
        for root in roots:
            for trial in _annealed_orders(root, specs, outputs, trials, cut=cut):
                peak, cost, writes = _path_score(trial)
                score = (cost + DEFAULT_WRITE_WEIGHT * writes) << len(cuts)
                if (
                    peak <= peak_limit
                    and (seed_only or writes <= search_volume)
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
    if streamed and not seed_only and _path_score(path)[2] * 8 > volume * 9:
        return best[1], best[2]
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
                args = (specs, outputs, eligible, peak_limit, inputs, size, rank_bits)
                result = _recover_grid_cuts(candidates, *args, mode="adaptive")
                if result[1] or size != 16 or inputs * 16 > 262144:
                    return result
                # If neither sweep fits even in chunks, restart the first
                # tree from each axis with low and high write penalties.
                restarts = [
                    (trial, DEFAULT_WRITE_WEIGHT)
                    for tree in (*row_orders[:1], order)
                    for trial in _annealed_orders(
                        tree, specs, outputs, ((0, DEFAULT_WRITE_WEIGHT), (0, 512))
                    )
                ]
                return _recover_grid_cuts(restarts, *args, mode="streamed")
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
