"""Batched connected-first greedy search over binary tensor networks."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .models import PairContractionStep, TensorNetworkNode
from .path_search import _contract_nodes_greedy, _label_dims, _path_score


def _incidence(
    nodes: Sequence[TensorNetworkNode], outputs: Sequence[int], device: torch.device
) -> torch.Tensor:
    """Encode node membership, protected labels and nontrivial dimensions once."""
    if not 1 <= len(nodes) <= 32:
        raise ValueError("device search requires 1 to 32 nodes")
    dims = _label_dims(nodes)
    if len(dims) > 56 or any(dim not in (1, 2) for dim in dims.values()):
        raise ValueError("device search supports up to 56 labels of dimension 1 or 2")
    if any(len(set(node.labels)) != len(node.labels) for node in nodes):
        raise ValueError("device search requires distinct labels within each node")
    if len(set(outputs)) != len(outputs) or not set(outputs).issubset(dims):
        raise ValueError("device search requires distinct, known outputs")
    rows = [[label in node.labels for label in dims] for node in nodes]
    rows.append([label in outputs for label in dims])
    rows.append([dim == 2 for dim in dims.values()])
    return torch.tensor(rows, dtype=torch.bool, device=device)


def _generate(
    network: torch.Tensor, draws: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate dynamic pairs and [size, cost] rows without host synchronization."""
    device = network.device
    batch, steps = draws.shape
    live = network[:-2].expand(batch, -1, -1)
    protected, binary = network[-2:].unbind()
    pairs = torch.empty((batch, steps, 2), device=device, dtype=torch.int64)
    metrics = torch.empty((batch, 2, steps), device=device, dtype=torch.int64)
    for step in range(steps):
        n = steps + 1 - step
        left, right = torch.triu_indices(n, n, offset=1, device=device)
        a = live.index_select(1, left)
        b = live.index_select(1, right)
        union = a | b
        shared = a & b
        counts = live.sum(1, keepdim=True)
        # A shared label disappears only on its final two incidences.
        result = union & (protected | (counts > 2) | ((counts == 2) & ~shared))
        common = (shared & binary).sum(2)
        connected = common > 0
        degree = connected.sum(1)
        size = (result & binary).sum(2)
        cost = (union & binary).sum(2)
        eliminated = (union & ~result).sum(2)

        # Base 64 fits every label count. The final pair index breaks ties
        # identically to the host's lexicographic (left, right) ordering.
        key = (~connected).long() * 64 - eliminated
        key = ((key * 64 + size) * 64 + cost) * 64 - common
        key = key * (n * n) + left * n + right
        pool = min(4, left.numel())
        best = key.topk(pool, largest=False, sorted=True).indices
        choices = torch.where(degree == 0, pool, degree.clamp_max(pool))
        rank = (draws[:, step].square() * choices).long().unsqueeze(1)
        index = best.gather(1, rank)
        i = left.gather(0, index.flatten())
        j = right.gather(0, index.flatten())
        pairs[:, step, 0] = i
        pairs[:, step, 1] = j
        metrics[:, 0, step] = 1 << size.gather(1, index).flatten()
        metrics[:, 1, step] = 1 << cost.gather(1, index).flatten()
        if n > 2:
            # Compact the surviving nodes in their original order, then append
            # the new node. Avoid boolean indexing with a data-dependent shape.
            keep = torch.arange(n - 2, device=device).expand(batch, -1)
            keep = keep + (keep >= i[:, None])
            keep = keep + (keep >= j[:, None])
            survivors = live.gather(1, keep.unsqueeze(2).expand(-1, -1, live.size(2)))
            merged = result.gather(1, index.unsqueeze(2).expand(-1, -1, live.size(2)))
            live = torch.cat((survivors, merged), dim=1)
    return pairs, metrics


def _winner(scores: torch.Tensor) -> torch.Tensor:
    """Keep the first minimum of (peak, total cost, total writes)."""
    active = torch.ones_like(scores[:, 0], dtype=torch.bool)
    for column in scores.unbind(1):
        active &= (
            column == column.masked_fill(~active, torch.iinfo(torch.int64).max).amin()
        )
    return active.long().argmax().reshape(1)


def device_multistart_path(
    nodes: Sequence[TensorNetworkNode],
    outputs: Sequence[int],
    *,
    device: torch.device,
    repeats: int,
    seed: int,
) -> tuple[PairContractionStep, ...]:
    """Generate device candidates in bounded batches and replay the winner."""
    if device.type != "cuda":
        raise ValueError("device search requires CUDA")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    from flagquantum.simulation.kernels.triton.numerics.path_scores import reduce_paths

    network = _incidence(nodes, outputs, device)
    if len(nodes) == 1:
        return ()
    rng = torch.Generator(device=device).manual_seed(seed)
    winners = []
    for start in range(0, repeats, 128):
        draws = torch.rand(
            (min(128, repeats - start), len(nodes) - 1),
            device=device,
            generator=rng,
            dtype=torch.float64,
        )
        if start == 0:
            draws = torch.cat((torch.zeros_like(draws[:1]), draws))
        pairs, metrics = _generate(network, draws)
        scores = reduce_paths(metrics)
        index = _winner(scores)
        winners.append(
            torch.cat(
                (
                    scores.index_select(0, index),
                    pairs.index_select(0, index).flatten(1),
                ),
                dim=1,
            )
        )
    finalists = torch.cat(winners)
    row = finalists.index_select(0, _winner(finalists[:, :3]))[0].tolist()
    replay = list(zip(row[3::2], row[4::2], strict=True))
    _, steps = _contract_nodes_greedy(nodes, outputs, dry_run=True, replay_pairs=replay)
    if list(_path_score(steps)) != row[:3]:
        raise RuntimeError("device candidate score disagrees with host replay")
    return steps
