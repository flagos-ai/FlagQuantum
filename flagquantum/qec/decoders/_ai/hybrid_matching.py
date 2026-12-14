"""Syndrome-conditioned edge costs with exact parity-constrained matching."""

from __future__ import annotations

from dataclasses import replace

import torch

from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph
from flagquantum.qec.decoders.matching import (
    MatchingDecodeResult,
    MinimumWeightMatchingDecoder,
)
from flagquantum.qec.dem.graph import DecodingGraph
from flagquantum.qec.dem.model import DetectorErrorModel


def _verify(result: MatchingDecodeResult, defects: list[int], boundary: int) -> None:
    odd: set[int] = set()
    for edge in result.error_edges:
        odd.symmetric_difference_update(edge.detectors)
    odd.discard(boundary)
    if odd != set(defects):
        raise RuntimeError("matched correction violates detector parity")


def _components(graph: DecodingGraph) -> list[int]:
    """Label connected detectors. The virtual boundary is a sink only."""
    adjacency: list[list[int]] = [[] for _ in range(graph.num_detectors)]
    for edge in graph.edges:
        a, b = edge.detectors
        if b != graph.boundary_node:
            adjacency[a].append(b)
            adjacency[b].append(a)
    labels = [-1] * graph.num_detectors
    for root in range(graph.num_detectors):
        if labels[root] >= 0:
            continue
        labels[root] = root
        pending = [root]
        while pending:
            for neighbor in adjacency[pending.pop()]:
                if labels[neighbor] < 0:
                    labels[neighbor] = root
                    pending.append(neighbor)
    return labels


class HybridMatching:
    """Keep original edge identities and use learned costs only when enabled."""

    def __init__(self, model: LogicalGraph) -> None:
        self.model = model
        dem = DetectorErrorModel.from_stim_text(model.dem_text)
        self.base = MinimumWeightMatchingDecoder.from_detector_error_model(dem)
        self.components = _components(self.base.graph)
        # The matcher sorts edges. Map by full signature, including logical labels.
        indices = {(e.detectors, e.observables): i for i, e in enumerate(dem.errors)}
        self.order = [
            indices[
                (tuple(d for d in e.detectors if d != dem.num_detectors), e.observables)
            ]
            for e in self.base.graph.edges
        ]

    @torch.no_grad()
    def costs(self, bits: torch.Tensor) -> torch.Tensor:
        """Blend at most half the cost using the posterior spin magnitude."""
        llr = self.model.edge_llr(bits)
        if not torch.isfinite(llr).all():
            raise ValueError("nonfinite neural edge evidence")
        confidence = (llr / 2).tanh().abs()
        prior = self.model.prior_llr
        # Negative costs are outside the exact matcher's contract. Bound
        # both directions and keep at least half of each original cost.
        target = torch.minimum(llr.clamp_min(0), 2 * prior)
        return (prior + 0.5 * confidence * (target - prior))[:, self.order]

    def _match(
        self, defects: list[int], costs: list[float] | None
    ) -> MatchingDecodeResult:
        backend = self.base
        if costs is not None and defects:
            base = self.base.graph
            probabilities = (
                torch.tensor(costs, dtype=torch.float64).neg().sigmoid().tolist()
            )
            edges = tuple(
                replace(edge, probability=p)
                for edge, p in zip(base.edges, probabilities, strict=True)
            )
            backend = MinimumWeightMatchingDecoder(
                DecodingGraph(base.num_detectors, base.num_observables, edges)
            )
        # Independent detector components cannot trade matching paths.
        groups: dict[int, list[int]] = {}
        for detector in defects:
            groups.setdefault(self.components[detector], []).append(detector)
        parts = [backend.decode(group) for group in groups.values()]
        parity: set[int] = set()
        for part in parts:
            parity.symmetric_difference_update(part.observables)
        result = MatchingDecodeResult(
            tuple(sorted(parity)),
            tuple(edge for part in parts for edge in part.error_edges),
            sum(part.weight for part in parts),
        )
        _verify(result, defects, self.base.graph.boundary_node)
        return result

    def decode(self, bits: torch.Tensor, *, enabled: bool) -> torch.Tensor:
        """Decode each distinct syndrome once. Disabled bypasses neural inference."""
        if (
            bits.ndim != 2
            or bits.shape[1] != self.base.graph.num_detectors
            or not bool(((bits == 0) | (bits == 1)).all())
        ):
            raise ValueError("expected a binary batch with the DEM detector width")
        if type(enabled) is not bool:
            raise ValueError("enabled must be boolean")
        unique, inverse = torch.unique(bits, dim=0, return_inverse=True)
        predictions = torch.zeros(
            (len(unique), 1), dtype=torch.int8, device=bits.device
        )
        for start in range(0, len(unique), 128):
            block = unique[start : start + 128]
            weights = self.costs(block).tolist() if enabled else None
            for i, row in enumerate(block):
                defects = row.nonzero().flatten().tolist()
                result = self._match(defects, None if weights is None else weights[i])
                predictions[start + i, 0] = int(0 in result.observables)
        return predictions[inverse]
