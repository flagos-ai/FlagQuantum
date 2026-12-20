"""Warm, equal soft deadlines for fused CUDA and serial cotengra grid search."""

from __future__ import annotations

import platform
import random
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import torch

from flagquantum.simulation.tensor_network.device_search import (
    DeviceSearchResult,
    search_device_trials,
)
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.path_search import (
    _contract_nodes_greedy,
    _label_counts,
    _label_dims,
    _path_score,
)


def grid(height: int, width: int) -> TensorNetworkContractionPlan:
    """Build a closed binary grid with one ordinary bond per adjacent pair."""
    count = height * width
    terms: list[list[int]] = [[] for _ in range(count)]
    label = 0
    for i in range(count):
        for j in (i + 1, i + width):
            if j >= count or (j == i + 1 and j % width == 0):
                continue
            terms[i].append(label)
            terms[j].append(label)
            label += 1
    nodes = tuple(
        TensorNetworkNode(
            torch.empty((2,) * len(term), device="meta"), tuple(term), str(i)
        )
        for i, term in enumerate(terms)
    )
    return TensorNetworkContractionPlan(count, 1, nodes, (), ())


def _reference(
    plan: TensorNetworkContractionPlan, seconds: float, seed: int
) -> DeviceSearchResult:
    """Rank independent single-trial paths by peak, cost and writes."""
    import cotengra as ctg

    deadline = time.perf_counter() + seconds
    dims = _label_dims(plan.nodes)
    counts = _label_counts(plan.nodes)
    outputs = set(plan.output_labels)
    for label in plan.output_labels:
        if dims[label] == 1:
            del dims[label]
    if any(
        dim != 2 or counts[label] != (1 if label in outputs else 2)
        for label, dim in dims.items()
    ):
        raise ValueError("reference scoring requires binary bonds and open legs")
    terms = tuple(
        tuple(label for label in node.labels if label in dims) for node in plan.nodes
    )
    output = tuple(label for label in plan.output_labels if label in dims)
    bits = {label: 1 << index for index, label in enumerate(dims)}
    masks = [sum(bits[label] for label in term) for term in terms]
    rng = random.Random(seed)
    trials = 0
    best = None
    while True:
        # A fresh optimizer avoids its persistent lowest-FLOPs incumbent.
        optimizer = ctg.RandomGreedyOptimizer(
            max_repeats=1, seed=rng.getrandbits(32), parallel=False, accel=False
        )
        path = optimizer(terms, output, dims)
        live = masks.copy()
        peak = cost = writes = 0
        for i, j in path:
            a, b = live[i], live[j]
            live.pop(max(i, j))
            live.pop(min(i, j))
            live.append(a ^ b)
            size = 1 << (a ^ b).bit_count()
            peak = max(peak, size)
            cost += 1 << (a | b).bit_count()
            writes += size
        score = peak, cost, writes
        if best is None or score < best:
            best = score
            winner = path
        trials += 1
        if time.perf_counter() >= deadline:
            break
    pairs = [(min(i, j), max(i, j)) for i, j in winner]
    _, steps = _contract_nodes_greedy(
        plan.nodes, plan.output_labels, dry_run=True, replay_pairs=pairs
    )
    if _path_score(steps) != best:
        raise RuntimeError("cotengra winner differs from host replay")
    return DeviceSearchResult(steps, trials)


def measure(
    *, cuda: bool, samples: int = 3, budgets_ms: tuple[int, ...] = (50, 200)
) -> dict[str, Any]:
    """Measure the same grid and seeds, keeping setup and winner replay in scope."""
    try:
        reference = version("cotengra")
    except PackageNotFoundError:
        reference = None
    if not cuda and reference != "0.8.3":
        raise RuntimeError("reference-only benchmark requires cotengra==0.8.3")
    plan = grid(8, 8)
    device = torch.device("cuda")
    rows = []
    backends = []
    if reference == "0.8.3":
        _reference(plan, 0.001, 0)
        backends.append("cotengra")
    if cuda:
        search_device_trials(plan.nodes, (), device=device, repeats=1056, seed=0)
        backends.append("fused")
    for seed in range(samples):
        if cuda:
            baseline = search_device_trials(
                plan.nodes, (), device=device, repeats=32, seed=seed
            )
            initial = _path_score(baseline.steps)
        for budget in budgets_ms:
            for backend in (backends[::-1] if seed % 2 else backends):
                start = time.perf_counter()
                if backend == "fused":
                    result = search_device_trials(
                        plan.nodes,
                        (),
                        device=device,
                        repeats=1_000_000,
                        seed=seed,
                        max_time=budget / 1000,
                    )
                else:
                    result = _reference(plan, budget / 1000, seed)
                elapsed = (time.perf_counter() - start) * 1000
                score = _path_score(result.steps)
                if backend == "fused" and score > initial:
                    raise RuntimeError("expanded search lost the 33-trial incumbent")
                rows.append(
                    dict(
                        backend=backend,
                        seed=seed,
                        budget_ms=budget,
                        elapsed_ms=elapsed,
                        overrun_ms=max(0.0, elapsed - budget),
                        trials=result.trials,
                        score=score,
                        initial_33=initial if backend == "fused" else None,
                    )
                )
    return dict(
        network="8x8 binary grid",
        platform=platform.platform(),
        python=platform.python_version(),
        device=torch.cuda.get_device_name() if cuda else None,
        cotengra_version=reference,
        budget_samples=rows,
    )
