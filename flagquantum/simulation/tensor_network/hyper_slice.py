"""Budgeted joint greedy, internal slicing and subtree trials."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .auto_slice import plan_rank_slices
from .contraction import _pair_steps_from_dynamic_path
from .models import TensorNetworkNode, TensorNetworkSlicingPlan
from .path_search import _label_dims, _path_score
from .planning import HyperOptimizer


@dataclass(frozen=True)
class HyperSliceResult:
    plan: TensorNetworkSlicingPlan
    trials: int
    elapsed_seconds: float
    winning_trial: int
    parameters: dict[str, Any]


def _native_trial(
    options: dict[str, Any],
    seed: int,
    inputs: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
    dims: dict[int, int],
) -> tuple[Any, dict[str, Any]]:
    method = options["methods"][0]
    optimizer = HyperOptimizer(**options, constants={method: {"seed": seed}})
    tree = optimizer.search(inputs, output, dict(dims.items()))
    return tree, optimizer.best["params"]


def search_hyper_slices(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    world_size: int,
    max_slices: int = 4096,
    max_repeats: int = 64,
    max_time: float | None = None,
    seed: int = 0,
) -> HyperSliceResult:
    """Search serially, finishing an in-flight trial at the soft deadline."""
    return _search(
        nodes,
        output_labels,
        world_size=world_size,
        max_slices=max_slices,
        max_repeats=max_repeats,
        max_time=max_time,
        seed=seed,
        trial=_native_trial,
    )


def _search(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    world_size: int,
    max_slices: int,
    max_repeats: int,
    max_time: float | None,
    seed: int,
    trial: Callable[..., tuple[Any, dict[str, Any]]],
) -> HyperSliceResult:
    if len(nodes) < 2 or not 1 <= world_size <= max_slices or max_repeats < 1:
        raise ValueError("invalid network, rank count or trial budget")
    if max_time is not None and (not math.isfinite(max_time) or max_time <= 0):
        raise ValueError("max_time must be finite and positive")
    start = time.perf_counter()
    rng = random.Random(seed)
    dims = _label_dims(nodes)
    # Unit batch axes are shared by every gate and do not carry work.
    dims = {k: v for k, v in dims.items() if v > 1}
    inputs = tuple(tuple(i for i in node.labels if i in dims) for node in nodes)
    output = tuple(i for i in output_labels if i in dims)
    if math.prod(v for k, v in dims.items() if k not in output) < world_size:
        raise ValueError("too few internal slices for the requested ranks")
    winner = None
    best = None
    for i in range(max_repeats):
        key = rng.getrandbits(32)
        width = (6, 4, 8)[i % 3]
        iterations = (8, 16)[(i // 3) % 2]
        temperature = (0.01, 0.1)[(i // 2) % 2]
        opts = dict(
            methods=[("random-greedy", "greedy")[i % 2]],
            optlib="random-uniform",
            optlib_opts={"seed": key},
            parallel=False,
            max_repeats=1,
            minimize="flops",
            simulated_annealing_opts=None,
            slicing_reconf_opts=None,
            on_trial_error="raise",
            slicing_opts=(
                dict(
                    target_slices=world_size,
                    allow_outer=False,
                    temperature=temperature,
                    seed=key,
                    max_repeats=4,
                )
                if world_size > 1
                else None
            ),
            reconf_opts=dict(subtree_size=width, maxiter=iterations, seed=key),
        )
        tree, params = trial(opts, key, inputs, output, dims)
        labels = tuple(sorted(tree.sliced_inds))
        if world_size <= math.prod(dims[k] for k in labels) <= max_slices and not set(
            labels
        ).intersection(output):
            steps = _pair_steps_from_dynamic_path(nodes, output_labels, tree.get_path())
            plan = plan_rank_slices(
                nodes,
                output_labels,
                steps,
                world_size=world_size,
                max_slices=max_slices,
                sliced_labels=labels,
            )
            waves = (plan.n_slices + world_size - 1) // world_size
            score = (
                plan.peak_size,
                waves * plan.per_slice_cost,
                plan.total_estimated_cost,
                _path_score(plan.contraction_path)[2],
            )
            if best is None or score < best:
                best = score
                winner = (
                    plan,
                    i,
                    dict(
                        params,
                        subtree_size=width,
                        maxiter=iterations,
                        slice_temperature=temperature,
                        seed=key,
                    ),
                )
        elapsed = time.perf_counter() - start
        if max_time is not None and elapsed >= max_time:
            break
    if winner is None:
        raise ValueError("no trial met the slice constraints")
    return HyperSliceResult(
        replace(winner[0], contraction_path_source="hyper_slice"),
        i + 1,
        elapsed,
        winner[1],
        winner[2],
    )
