"""Bounded deterministic path search for large binary-bond networks."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import torch

from ..models import TensorNetworkContractionPlan
from ._binary_search import (
    Path,
    _BinarySearchState,
    _discard_prewarmed_worker_pool,
    _prepare_binary_search,
    _prewarm_new_worker_pool,
    _randomized_binary_path_with_cost,
    prewarm_worker_pool,
    run_parallel_trials,
)
from .fusion_order import (
    fusion_tree_within_budget,
    rank_fusion_tree_paths,
)
from .tail import _select_search_masks
from .tree_refine import (
    MIN_ROTATION_PEAK_ELEMENTS,
    _binary_masks,
    _path_cost,
    _refine_masks,
    _refine_masks_with_cost,
)

# A fixed seed count makes planning deterministic and bounds work independently
# of wall-clock jitter. H800 replay first showed a gain at W16, where the peak
# intermediate contains 2**16 elements.
BINARY_SEARCH_TRIALS = 64
# Most searches either improve quickly or never replace the incumbent. Stop
# after this many complete trials only when the incumbent still wins; an early
# improvement always continues through the full deterministic budget.
BINARY_SEARCH_EARLY_STOP_TRIALS = 24
BINARY_SEARCH_POOL_SIZE = 4
# Large searches are independent across deterministic seeds. A persistent pool
# of clean, dependency-free workers avoids both the GIL and unsafe post-CUDA
# forks. Small searches stay serial where process startup would dominate.
BINARY_SEARCH_WORKERS = 8
BINARY_SEARCH_PARALLEL_MIN_TRIALS = 16
BINARY_SEARCH_PARALLEL_MIN_NODES = 128
# Tree rotation makes a cheap quality estimate for every randomized seed. Only
# the strongest estimates need the more expensive exact suffix DP.
BINARY_SEARCH_SUFFIX_CANDIDATES = 4
MIN_BINARY_SEARCH_PEAK_ELEMENTS = 1 << 16
# Retain a small, deterministic shortlist of scalar-budgeted search trees for
# exact fusion lowering. The proxy ranking avoids lowering all 64 seeds.
FUSION_TREE_CANDIDATES = 4
_FUSION_TREE_PORTFOLIO_MAXSIZE = 64
_FUSION_TREE_PORTFOLIOS: OrderedDict[
    tuple[tuple[int, ...], Path, bool], tuple[Path, ...]
] = OrderedDict()
_FUSION_TREE_PORTFOLIOS_LOCK = Lock()
_DEFAULT_PATH_COST = _path_cost
_DEFAULT_REFINE_MASKS = _refine_masks
_DEFAULT_REFINE_MASKS_WITH_COST = _refine_masks_with_cost


def _parallel_search_available() -> bool:
    return (
        BINARY_SEARCH_WORKERS > 1
        and _randomized_binary_path is _DEFAULT_RANDOMIZED_BINARY_PATH
        and _randomized_binary_path_with_cost
        is _DEFAULT_RANDOMIZED_BINARY_PATH_WITH_COST
        and _refine_masks is _DEFAULT_REFINE_MASKS
        and _refine_masks_with_cost is _DEFAULT_REFINE_MASKS_WITH_COST
        and _path_cost is _DEFAULT_PATH_COST
    )


def _binary_search_prewarm_eligible(
    plan: TensorNetworkContractionPlan,
    path: Path,
) -> bool:
    first_batch = BINARY_SEARCH_TRIALS
    if 0 < BINARY_SEARCH_EARLY_STOP_TRIALS < BINARY_SEARCH_TRIALS:
        first_batch = BINARY_SEARCH_EARLY_STOP_TRIALS
    if (
        len(path) < 2
        or not _parallel_search_available()
        or first_batch < BINARY_SEARCH_WORKERS
    ):
        return False
    masks = _binary_masks(plan)
    if masks is None or len(masks) < BINARY_SEARCH_PARALLEL_MIN_NODES:
        return False
    if _path_cost(masks, path)[2] < MIN_BINARY_SEARCH_PEAK_ELEMENTS:
        return False
    return True


def prewarm_binary_search(
    plan: TensorNetworkContractionPlan,
    path: Path,
) -> bool:
    """Start persistent workers while the incumbent tail is planned."""
    if not _binary_search_prewarm_eligible(plan, path):
        return False
    return prewarm_worker_pool(BINARY_SEARCH_WORKERS)


def prewarm_binary_search_from_plan(
    plan: TensorNetworkContractionPlan,
) -> object | None:
    """Start workers before path construction when a plan is likely to search.

    This speculative check only overlaps worker startup with greedy and tail
    planning. Search admission still uses the exact constructed-path peak.
    """
    first_batch = BINARY_SEARCH_TRIALS
    if 0 < BINARY_SEARCH_EARLY_STOP_TRIALS < BINARY_SEARCH_TRIALS:
        first_batch = BINARY_SEARCH_EARLY_STOP_TRIALS
    if (
        not _parallel_search_available()
        or first_batch < BINARY_SEARCH_WORKERS
        or len(plan.nodes) < BINARY_SEARCH_PARALLEL_MIN_NODES
    ):
        return None
    if not any(
        node.tensor.numel() >= MIN_BINARY_SEARCH_PEAK_ELEMENTS for node in plan.nodes
    ):
        return None
    return _prewarm_new_worker_pool(BINARY_SEARCH_WORKERS)


def finish_binary_search_prewarm(
    plan: TensorNetworkContractionPlan,
    path: Path,
    pool: object | None,
) -> bool:
    """Keep the exact-path prewarm, dropping a rejected speculative pool."""
    if not _binary_search_prewarm_eligible(plan, path):
        if pool is not None:
            _discard_prewarmed_worker_pool(pool)
        return False
    if pool is None:
        return prewarm_worker_pool(BINARY_SEARCH_WORKERS)
    return True


def search_binary_path(
    plan: TensorNetworkContractionPlan,
    path: Path,
) -> tuple[Path, bool]:
    """Return a lower-cost binary path while retaining the supplied incumbent.

    The incumbent is always part of the portfolio. A candidate must match or
    reduce products, writes and peak intermediate size, then improve
    ``products + writes``. This conservative ordering avoided the FP32 W20
    write-heavier candidate that was slower despite fewer multiply terms.
    """
    if len(path) < 2:
        return path, False
    masks = _binary_masks(plan)
    if masks is None:
        return path, False
    original = _path_cost(masks, path)
    if original[2] < MIN_BINARY_SEARCH_PEAK_ELEMENTS:
        return path, False
    double = plan.nodes[0].tensor.dtype == torch.complex128
    return _search_cached(masks, path, double)


def _remember_fusion_tree_portfolio(
    masks: tuple[int, ...],
    incumbent: Path,
    double: bool,
    candidates: list[Path],
) -> None:
    ranked = rank_fusion_tree_paths(
        masks,
        candidates,
        limit=FUSION_TREE_CANDIDATES,
    )
    if not ranked:
        return
    key = (masks, incumbent, double)
    with _FUSION_TREE_PORTFOLIOS_LOCK:
        _FUSION_TREE_PORTFOLIOS[key] = ranked
        _FUSION_TREE_PORTFOLIOS.move_to_end(key)
        while len(_FUSION_TREE_PORTFOLIOS) > _FUSION_TREE_PORTFOLIO_MAXSIZE:
            _FUSION_TREE_PORTFOLIOS.popitem(last=False)


def search_fusion_candidates(
    plan: TensorNetworkContractionPlan,
    incumbent: Path,
) -> tuple[Path, ...]:
    """Return the shortlisted raw trees from the completed binary search."""
    if len(incumbent) < 2:
        return ()
    masks = _binary_masks(plan)
    if masks is None:
        return ()
    original = _path_cost(masks, incumbent)
    if original[2] < MIN_BINARY_SEARCH_PEAK_ELEMENTS:
        return ()
    double = plan.nodes[0].tensor.dtype == torch.complex128
    key = (masks, incumbent, double)
    with _FUSION_TREE_PORTFOLIOS_LOCK:
        candidates = _FUSION_TREE_PORTFOLIOS.get(key)
        if candidates is not None:
            _FUSION_TREE_PORTFOLIOS.move_to_end(key)
            return candidates
    return ()


@lru_cache(maxsize=64)
def _search_cached(
    masks: tuple[int, ...],
    incumbent: Path,
    double: bool,
) -> tuple[Path, bool]:
    """Cache only immutable masks, pair indices and precision."""
    incumbent_cost = _path_cost(masks, incumbent)
    best = incumbent
    best_cost = incumbent_cost
    raw_best = incumbent
    raw_best_cost = incumbent_cost
    seen = {incumbent}
    initial_state = _prepare_binary_search(masks)
    suffix_candidates: list[tuple[tuple[int, int, int, int], int, Path]] = []
    fusion_candidates: list[Path] = []

    start = 0
    while start < BINARY_SEARCH_TRIALS:
        stop = BINARY_SEARCH_TRIALS
        if start == 0 and 0 < BINARY_SEARCH_EARLY_STOP_TRIALS < BINARY_SEARCH_TRIALS:
            stop = BINARY_SEARCH_EARLY_STOP_TRIALS
        seeds = tuple(range(start, stop))
        rows = None
        if (
            len(seeds) >= BINARY_SEARCH_PARALLEL_MIN_TRIALS
            and len(masks) >= BINARY_SEARCH_PARALLEL_MIN_NODES
            and _parallel_search_available()
        ):
            rows = run_parallel_trials(
                masks,
                initial_state,
                seeds,
                refine=True,
                pool_size=BINARY_SEARCH_POOL_SIZE,
                min_rotation_peak_elements=MIN_ROTATION_PEAK_ELEMENTS,
                workers=BINARY_SEARCH_WORKERS,
            )
        if rows is None:
            rows = []
            for seed in seeds:
                if _randomized_binary_path is _DEFAULT_RANDOMIZED_BINARY_PATH:
                    raw, raw_cost = _randomized_binary_path_with_cost(
                        masks,
                        seed=seed,
                        pool_size=BINARY_SEARCH_POOL_SIZE,
                        initial_state=initial_state,
                    )
                else:
                    raw = _randomized_binary_path(
                        masks,
                        seed=seed,
                        pool_size=BINARY_SEARCH_POOL_SIZE,
                        initial_state=initial_state,
                    )
                    raw_cost = _path_cost(masks, raw)
                if raw_cost[2] >= MIN_ROTATION_PEAK_ELEMENTS:
                    if (
                        _refine_masks is _DEFAULT_REFINE_MASKS
                        and _path_cost is _DEFAULT_PATH_COST
                    ):
                        refined, _, refined_cost = _refine_masks_with_cost(
                            masks, raw, raw_cost
                        )
                    else:
                        refined, _ = _refine_masks(masks, raw, raw_cost)
                        refined_cost = _path_cost(masks, refined)
                else:
                    refined = raw
                    refined_cost = raw_cost
                rows.append((seed, raw, raw_cost, refined, refined_cost))

        for seed, raw, raw_cost, refined, refined_cost in rows:
            suffix_candidates.append((_search_rank(refined_cost), seed, raw))
            if fusion_tree_within_budget(raw_cost, incumbent_cost):
                fusion_candidates.append(raw)

            if refined not in seen:
                seen.add(refined)
                if (
                    refined_cost[2] <= incumbent_cost[2]
                    and refined_cost[0] <= incumbent_cost[0]
                    and refined_cost[1] <= incumbent_cost[1]
                    and _search_rank(refined_cost) < _search_rank(raw_best_cost)
                ):
                    raw_best = refined
                    raw_best_cost = refined_cost

        if stop < BINARY_SEARCH_TRIALS and raw_best != incumbent:
            # A raw-tree improvement already guarantees full-budget
            # continuation, so its suffix ranking can wait for the final pass.
            start = stop
            continue
        best, best_cost = _finish_binary_search(
            masks,
            incumbent,
            incumbent_cost,
            raw_best,
            raw_best_cost,
            seen,
            suffix_candidates,
        )
        if best == incumbent or stop == BINARY_SEARCH_TRIALS:
            _remember_fusion_tree_portfolio(
                masks,
                incumbent,
                double,
                fusion_candidates,
            )
            return best, best != incumbent
        start = stop
    _remember_fusion_tree_portfolio(
        masks,
        incumbent,
        double,
        fusion_candidates,
    )
    return incumbent, False


def _finish_binary_search(
    masks: tuple[int, ...],
    incumbent: Path,
    incumbent_cost: tuple[int, int, int],
    raw_best: Path,
    raw_best_cost: tuple[int, int, int],
    raw_seen: set[Path],
    suffix_candidates: list[tuple[tuple[int, int, int, int], int, Path]],
) -> tuple[Path, tuple[int, int, int]]:
    """Rank and refine candidates accumulated by the deterministic trials."""
    suffix_candidates.sort()
    best = incumbent
    best_cost = incumbent_cost
    seen = set(raw_seen)
    # Reuse the bounded suffix DP without paying for the incumbent-only
    # multistart portfolio or repeating suffix DP for every randomized seed.
    for _, _, raw in suffix_candidates[:BINARY_SEARCH_SUFFIX_CANDIDATES]:
        tail, _ = _select_search_masks(masks, raw)
        tail_cost = _path_cost(masks, tail)
        if tail_cost[2] >= MIN_ROTATION_PEAK_ELEMENTS:
            if (
                _refine_masks is _DEFAULT_REFINE_MASKS
                and _path_cost is _DEFAULT_PATH_COST
            ):
                refined, _, cost = _refine_masks_with_cost(masks, tail, tail_cost)
            else:
                refined, _ = _refine_masks(masks, tail, tail_cost)
                cost = _path_cost(masks, refined)
        else:
            refined = tail
            cost = tail_cost
        if refined in seen:
            continue
        seen.add(refined)
        if (
            cost[2] > incumbent_cost[2]
            or cost[0] > incumbent_cost[0]
            or cost[1] > incumbent_cost[1]
        ):
            continue
        if _search_rank(cost) < _search_rank(best_cost):
            best = refined
            best_cost = cost
    # Preserve the suffix-DP winner when a raw-tree rotation only ties it.
    if _search_rank(raw_best_cost) < _search_rank(best_cost):
        best = raw_best
        best_cost = raw_best_cost
    return best, best_cost


def _search_rank(cost: tuple[int, int, int]) -> tuple[int, int, int, int]:
    """Rank products and writes equally before peak memory and tie-breakers."""
    products, writes, peak = cost
    return products + writes, peak, writes, products


def _randomized_binary_path(
    masks: tuple[int, ...],
    *,
    seed: int,
    pool_size: int,
    initial_state: _BinarySearchState | None = None,
) -> Path:
    """Generate a quality-first randomized greedy contraction path.

    Pair scores keep the connected-first quality order. The random choice uses
    the planner's squared-uniform bias over the best available candidates.
    """
    path, _ = _randomized_binary_path_with_cost(
        masks,
        seed=seed,
        pool_size=pool_size,
        initial_state=initial_state,
    )
    return path


_DEFAULT_RANDOMIZED_BINARY_PATH = _randomized_binary_path
_DEFAULT_RANDOMIZED_BINARY_PATH_WITH_COST = _randomized_binary_path_with_cost
