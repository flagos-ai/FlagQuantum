"""Batched connected-first greedy search over binary tensor networks."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from itertools import combinations
from typing import NamedTuple

import torch

from .models import (
    DEFAULT_WRITE_WEIGHT,
    PairContractionStep,
    TensorNetworkNode,
)
from .path_search import (
    _contract_nodes_greedy,
    _label_counts,
    _label_dims,
    _path_score,
    _validate_write_weight,
    _weighted_path_score,
)


def _incidence(
    nodes: Sequence[TensorNetworkNode], outputs: Sequence[int], device: torch.device
) -> torch.Tensor:
    """Encode node membership, protected labels and nontrivial dimensions once."""
    if not 1 <= len(nodes) <= 512:
        raise ValueError("device search requires 1 to 512 nodes")
    dims = _label_dims(nodes)
    if len(dims) > 512 or any(dim not in (1, 2) for dim in dims.values()):
        raise ValueError("device search supports up to 512 labels of dimension 1 or 2")
    if any(len(set(node.labels)) != len(node.labels) for node in nodes):
        raise ValueError("device search requires distinct labels within each node")
    if len(set(outputs)) != len(outputs) or not set(outputs).issubset(dims):
        raise ValueError("device search requires distinct, known outputs")
    rows = [[label in node.labels for label in dims] for node in nodes]
    rows.append([label in outputs for label in dims])
    rows.append([dim == 2 for dim in dims.values()])
    return torch.tensor(rows, dtype=torch.bool, device=device)


def _sparse_edges(
    nodes: Sequence[TensorNetworkNode], device: torch.device
) -> tuple[torch.Tensor, int]:
    """Build the simple graph of pairs sharing a dimension-two label."""
    owners: dict[int, list[int]] = {}
    for i, node in enumerate(nodes):
        for label, dim in zip(node.labels, node.tensor.shape, strict=True):
            if dim == 2:
                owners.setdefault(label, []).append(i)
    edges = sorted(
        {edge for group in owners.values() for edge in combinations(group, 2)}
    )
    # Every connected contraction removes one node without changing the
    # component count. This predicts the outer-product phase without a GPU sync.
    components = list(range(len(nodes)))
    for i, j in edges:
        a, b = components[i], components[j]
        if a != b:
            components = [a if c == b else c for c in components]
    endpoints = torch.tensor(edges, device=device, dtype=torch.int64).reshape(-1, 2)
    return endpoints, len(set(components))


def _bond_masks(
    nodes: Sequence[TensorNetworkNode],
    outputs: Sequence[int],
    graph: tuple[torch.Tensor, int],
) -> torch.Tensor | None:
    """Pack ordinary bonds and open legs. Other networks use general search."""
    edges, components = graph
    if components != 1 or len(nodes) < 2:
        return None
    dims = _label_dims(nodes)
    counts = _label_counts(nodes)
    protected = set(outputs)
    # A protected unit axis (typically the batch) is never eliminated and
    # contributes neither to rank in bits nor to connected-pair selection.
    dims = {
        label: dim for label, dim in dims.items() if dim != 1 or label not in protected
    }
    if any(
        dim != 2 or counts[label] != (1 if label in protected else 2)
        for label, dim in dims.items()
    ):
        return None
    positions = {label: divmod(i, 16) for i, label in enumerate(dims)}
    words = 1 << ((len(dims) - 1) // 16).bit_length()
    masks = [[0] * words for _ in nodes]
    for row, node in zip(masks, nodes, strict=True):
        for label in node.labels:
            if label not in positions:
                continue
            word, bit = positions[label]
            row[word] |= 1 << bit
    return torch.tensor(masks, dtype=torch.int32, device=edges.device)


def _remap_edges(
    left: torch.Tensor, right: torch.Tensor, i: torch.Tensor, j: torch.Tensor, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact endpoints, mapping both contracted nodes to the appended node."""

    def remap(x: torch.Tensor) -> torch.Tensor:
        return torch.where(
            (x == i) | (x == j), n - 2, x - (x > i).long() - (x > j).long()
        )

    a, b = remap(left), remap(right)
    # The selected edge becomes a loop, so at least one slot can be dropped.
    # Keep other loops as zero padding and mask duplicate keys on the next step.
    codes = torch.minimum(a, b) * n + torch.maximum(a, b)
    codes = codes.masked_fill(a == b, 0).sort(1).values[:, 1:]
    return codes // n, codes % n


def _generate(
    network: torch.Tensor,
    draws: torch.Tensor,
    *,
    graph: tuple[torch.Tensor, int] | None = None,
    treewidth_first: bool = False,
    bond_masks: torch.Tensor | None = None,
    write_weight: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate dynamic pairs and [size, cost] rows without host synchronization."""
    if bond_masks is not None and graph is not None:
        from flagquantum.simulation.kernels.triton.numerics.sparse_search import (
            generate_bonds,
        )

        pairs, logs = generate_bonds(
            bond_masks, graph[0], draws, treewidth_first=treewidth_first
        )
        return pairs, _expand_metrics(logs, write_weight)

    device = network.device
    batch, steps = draws.shape
    live = network[:-2].expand(batch, -1, -1)
    protected, binary = network[-2:].unbind()
    pairs = torch.empty((batch, steps, 2), device=device, dtype=torch.int64)
    metrics = torch.empty((batch, 2, steps), device=device, dtype=torch.int64)
    edges = None
    components = 0
    if graph is not None:
        endpoints, components = graph
        edges = (endpoints[:, 0].expand(batch, -1), endpoints[:, 1].expand(batch, -1))
    for step in range(steps):
        n = steps + 1 - step
        if edges is not None and (
            n == components or edges[0].size(1) >= n * (n - 1) // 2
        ):
            edges = None
        if edges is None:
            x, y = torch.triu_indices(n, n, offset=1, device=device)
            a = live.index_select(1, x)
            b = live.index_select(1, y)
            left, right = x.expand(batch, -1), y.expand(batch, -1)
        else:
            left, right = edges
            a = live.gather(1, left.unsqueeze(2).expand(-1, -1, live.size(2)))
            b = live.gather(1, right.unsqueeze(2).expand(-1, -1, live.size(2)))
        union = a | b
        shared = a & b
        counts = live.sum(1, keepdim=True)
        # A shared label disappears only on its final two incidences.
        result = union & (protected | (counts > 2) | ((counts == 2) & ~shared))
        common = (shared & binary).sum(2)
        connected = common > 0
        if edges is not None:
            connected &= left != right
            connected[:, 1:] &= (left[:, 1:] != left[:, :-1]) | (
                right[:, 1:] != right[:, :-1]
            )
        degree = connected.sum(1)
        size = (result & binary).sum(2)
        cost = (union & binary).sum(2)
        eliminated = (union & ~result).sum(2)

        # Base 513 covers counts up to 512. Pair order breaks ties.
        key = (-eliminated * 513 + size) * 513 + cost
        if treewidth_first:
            key[0] = (size[0] * 513 + cost[0]) * 513 - eliminated[0]
        key = (key * 513 - common) * (n * n) + left * n + right
        key.masked_fill_(
            (degree[:, None] > 0) & ~connected, torch.iinfo(torch.int64).max
        )
        pool = min(4, left.size(1))
        best = key.topk(pool, largest=False, sorted=True).indices
        choices = torch.where(degree == 0, pool, degree.clamp_max(pool))
        rank = (draws[:, step].square() * choices).long().unsqueeze(1)
        index = best.gather(1, rank)
        i = left.gather(1, index).flatten()
        j = right.gather(1, index).flatten()
        pairs[:, step, 0] = i
        pairs[:, step, 1] = j
        metrics[:, 0, step] = size.gather(1, index).flatten()
        metrics[:, 1, step] = cost.gather(1, index).flatten()
        if n > 2:
            if edges is not None:
                edges = _remap_edges(left, right, i[:, None], j[:, None], n)
            # Compact the surviving nodes in their original order, then append
            # the new node. Avoid boolean indexing with a data-dependent shape.
            keep = torch.arange(n - 2, device=device).expand(batch, -1)
            keep = keep + (keep >= i[:, None])
            keep = keep + (keep >= j[:, None])
            survivors = live.gather(1, keep.unsqueeze(2).expand(-1, -1, live.size(2)))
            merged = result.gather(1, index.unsqueeze(2).expand(-1, -1, live.size(2)))
            live = torch.cat((survivors, merged), dim=1)
    return pairs, _expand_metrics(metrics, write_weight)


def _expand_metrics(metrics: torch.Tensor, write_weight: int = 0) -> torch.Tensor:
    steps = metrics.size(2)
    # Convert only selected log2 metrics. Zero flags an unsafe exponent
    # without ever shifting out of range or overflowing a later reduction.
    factor = max(1, steps * (1 + write_weight))
    if factor > (1 << 63) - 1:
        return torch.zeros_like(metrics, dtype=torch.int64)
    limit = (((1 << 63) - 1) // factor).bit_length() - 1
    return torch.where(metrics <= limit, 1 << metrics.clamp_max(limit), 0)


def _winner(
    scores: torch.Tensor, write_weight: int = DEFAULT_WRITE_WEIGHT
) -> torch.Tensor:
    """Keep the first minimum of peak, weighted traffic, writes and cost."""
    active = torch.ones_like(scores[:, 0], dtype=torch.bool)
    peak, cost, writes = scores.unbind(1)
    columns = (peak, cost + write_weight * writes, writes, cost)
    for column in columns:
        active &= (
            column == column.masked_fill(~active, torch.iinfo(torch.int64).max).amin()
        )
    return active.long().argmax().reshape(1)


class DeviceSearchResult(NamedTuple):
    """Completed candidate count includes the deterministic baseline."""

    steps: tuple[PairContractionStep, ...]
    trials: int


def search_device_trials(
    nodes: Sequence[TensorNetworkNode],
    outputs: Sequence[int],
    *,
    device: torch.device,
    repeats: int,
    seed: int,
    max_time: float | None = None,
    write_weight: int = DEFAULT_WRITE_WEIGHT,
) -> DeviceSearchResult:
    """Generate device candidates in bounded batches and replay the winner."""
    if max_time is not None and (
        isinstance(max_time, bool) or not math.isfinite(max_time) or max_time <= 0
    ):
        raise ValueError("max_time must be finite and positive")
    deadline = None if max_time is None else time.perf_counter() + max_time
    if device.type != "cuda":
        raise ValueError("device search requires CUDA")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    _validate_write_weight(write_weight)
    from flagquantum.simulation.kernels.triton.numerics.path_scores import reduce_paths

    network = _incidence(nodes, outputs, device)
    if len(nodes) == 1:
        return DeviceSearchResult((), 1)
    rng = torch.Generator(device=device).manual_seed(seed)
    graph = _sparse_edges(nodes, device) if len(nodes) > 32 else None
    masks = _bond_masks(nodes, outputs, graph) if graph is not None else None
    if len(nodes) > 128 and masks is None:
        raise ValueError(
            "device search above 128 nodes requires a connected binary bond network"
        )
    batch_size = 128
    if graph is not None:
        endpoints, components = graph
        slots = max(len(nodes), endpoints.size(0), components * (components - 1) // 2)
        # Budget about four million pair-label entries per temporary.
        batch_size = max(1, min(128, (1 << 22) // (slots * max(1, network.size(1)))))
    # The fused route keeps per-edge state inside the kernel. Seed large
    # searches with the original 32 trials and then fill wider batches.
    if masks is not None:
        batch_size = 1024
    winner = None
    unsafe = torch.zeros((), dtype=torch.bool, device=device)
    start = 0
    while start < repeats:
        count = min(batch_size, repeats - start)
        if start == 0 and masks is not None and repeats > 128:
            count = 32
        draws = torch.rand(
            (count, len(nodes) - 1),
            device=device,
            generator=rng,
            dtype=torch.float64,
        )
        if start == 0:
            draws = torch.cat((torch.zeros_like(draws[:1]), draws))
        pairs, metrics = _generate(
            network,
            draws,
            graph=graph,
            treewidth_first=start == 0 and len(nodes) >= 64,
            bond_masks=masks,
            write_weight=write_weight,
        )
        unsafe |= (metrics == 0).any()
        scores = reduce_paths(metrics)
        index = _winner(scores, write_weight)
        candidate = torch.cat(
            (scores.index_select(0, index), pairs.index_select(0, index).flatten(1)),
            dim=1,
        )[0]
        if winner is None:
            winner = candidate
        else:
            finalists = torch.stack((winner, candidate))
            winner = finalists.index_select(
                0, _winner(finalists[:, :3], write_weight)
            )[0]
        start += count
        if deadline is not None and start < repeats:
            # A scalar read waits for the queued batch before checking the clock.
            if unsafe.item():
                raise OverflowError("unsafe device path metrics, use Python scoring")
            if time.perf_counter() >= deadline:
                break

    assert winner is not None
    overflow, *row = torch.cat((unsafe.long().reshape(1), winner)).tolist()
    if overflow:
        raise OverflowError("unsafe device path metrics, use Python scoring")
    replay = list(zip(row[3::2], row[4::2], strict=True))
    _, steps = _contract_nodes_greedy(nodes, outputs, dry_run=True, replay_pairs=replay)
    if list(_path_score(steps)) != row[:3]:
        raise RuntimeError("device candidate score disagrees with host replay")
    if _weighted_path_score(row[:3], write_weight) != _weighted_path_score(
        list(_path_score(steps)), write_weight
    ):
        raise RuntimeError("device candidate objective disagrees with host replay")
    return DeviceSearchResult(steps, start + 1)
