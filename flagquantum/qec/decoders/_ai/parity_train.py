"""Nonnegative tensor train for a product of independent XOR faults."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

from flagquantum.qec.dem.model import DetectorErrorModel
from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.path_search import _contract_nodes_greedy


@dataclass(frozen=True)
class ParityTrain:
    """Each core maps an incoming parity state and a detector bit to a new state."""

    cores: tuple[torch.Tensor, ...]
    retained_mass: float
    truncated: bool = False

    @property
    def peak_bond(self) -> int:
        return max(core.shape[2] for core in self.cores)

    def contract(self, bits: torch.Tensor) -> torch.Tensor:
        """Return unnormalized masses for logical zero and one per record."""
        if (
            bits.ndim != 2
            or bits.shape[1] != len(self.cores)
            or not bool(((bits == 0) | (bits == 1)).all())
        ):
            raise ValueError("expected binary records of the detector width")
        state = self.cores[0].new_ones((len(bits), 1))
        for bit, core in zip(bits.T, self.cores, strict=True):
            branches = (state @ core.flatten(1)).view(len(bits), 2, core.shape[-1])
            state = torch.where(bit[:, None].bool(), branches[:, 1], branches[:, 0])
        return state


def compile_train(
    dem: DetectorErrorModel, *, bond: int, device: torch.device
) -> ParityTrain:
    """Eliminate faults at their first detector, merging equal pending parities.

    At each cut retain the highest marginal-mass states. The discarded
    total probability bounds absolute error for every event. No table
    indexed by the complete detector record is constructed.
    """
    if (
        type(bond) is not int
        or bond < 2
        or dem.num_observables != 1
        or dem.exclusive_groups()
    ):
        raise ValueError("requires bond >= 2, independent faults and one observable")
    n = dem.num_detectors
    groups: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for e in dem.errors:
        mask = sum(1 << d for d in e.detectors) | (int(bool(e.observables)) << n)
        groups[min(e.detectors, default=n - 1)].append((mask, e.probability))
    states = {0: 1.0}
    cores = []
    truncated = False
    for i, group in enumerate(groups):
        local = {0: 1.0}
        for mask, p in group:
            updated: dict[int, float] = defaultdict(float)
            for key, w in local.items():
                updated[key] += w * (1 - p)
                updated[key ^ mask] += w * p
            local = updated
            if len(local) > 4096:
                raise ValueError("local parity fanout exceeds 4096")
        pending: dict[int, float] = defaultdict(float)
        rows = []
        for a, (left, weight) in enumerate(states.items()):
            for key, w in local.items():
                combined = left ^ key
                bit = (combined >> i) & 1
                right = combined ^ (bit << i)
                pending[right] += weight * w
                rows.append((a, bit, right, w))
        truncated |= i + 1 < n and len(pending) > bond
        keep = (
            sorted(pending, key=pending.__getitem__, reverse=True)[:bond]
            if i + 1 < n
            else [0, 1 << n]
        )
        columns = {key: b for b, key in enumerate(keep)}
        core = torch.zeros((len(states), 2, len(keep)), dtype=torch.float64)
        for a, bit, right, w in rows:
            if right in columns:
                core[a, bit, columns[right]] = w
        cores.append(core.to(device))
        states = {key: pending[key] for key in keep}
    # Independently contract all detector indices with the repository's
    # tensor network planner to audit retained mass, including truncation.
    nodes = [TensorNetworkNode(core.sum(1), (i, i + 1)) for i, core in enumerate(cores)]
    total, _ = _contract_nodes_greedy(nodes, (0, n))
    mass = float(total.sum())
    if abs(mass - sum(states.values())) > 1e-10:
        raise ArithmeticError("inconsistent tensor network normalization")
    return ParityTrain(tuple(cores), mass, truncated)
