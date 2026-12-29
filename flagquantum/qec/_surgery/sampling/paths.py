"""Directed proposals on shortest boundary paths of a detector error model."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery._arrays import _Bits, _Floats

if TYPE_CHECKING:
    import stim

_Edge = tuple[int, int]
_START = -1
_END = -2


def _distances(adj: dict[int, set[int]], start: int) -> dict[int, int]:
    distance = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for other in adj.get(node, ()):
            if other not in distance:
                distance[other] = distance[node] + 1
                queue.append(other)
    return distance


class _Layer:
    """One step of a random walk on a shortest-path DAG."""

    def __init__(self, edges: list[tuple[int, int, int]], p: _Floats):
        src, dst, self.ids = np.array(sorted(edges), dtype=np.int64).T
        _, self.src = np.unique(src, return_inverse=True)
        _, self.dst = np.unique(dst, return_inverse=True)
        self.src = self.src.ravel()
        self.dst = self.dst.ravel()
        probs = p[self.ids]
        self.log_odds = np.log(probs) - np.log1p(-probs)
        self.log_empty = float(np.log1p(-probs).sum())
        self.prob = probs / np.bincount(self.src, weights=probs)[self.src]
        self.transition = np.zeros((self.src.max() + 1, self.dst.max() + 1))
        np.add.at(self.transition, (self.src, self.dst), self.prob)
        self.offset = np.r_[0, np.bincount(self.src).cumsum()]

    def step(
        self, nodes: NDArray[np.int64], rng: np.random.Generator
    ) -> NDArray[np.int64]:
        choices = np.empty_like(nodes)
        for node in np.unique(nodes):
            group = np.flatnonzero(nodes == node)
            lo, hi = self.offset[node : node + 2]
            choices[group] = lo + rng.choice(hi - lo, len(group), p=self.prob[lo:hi])
        return choices


class _Path:
    """Sample a shortest walk, retaining a uniform subset of its steps."""

    def __init__(self, layers: list[_Layer]):
        self.layers = layers
        self.k = (len(layers) + 1) // 2
        self.ids = np.concatenate([layer.ids for layer in layers])
        self.log_base = -math.log(math.comb(len(layers), self.k)) - sum(
            layer.log_empty for layer in layers
        )

    def force(self, errors: _Bits, rng: np.random.Generator) -> None:
        # Replace only the DAG coordinates. All other mechanisms stay nominal.
        clear = np.zeros(errors.shape[1], dtype=np.uint8)
        np.bitwise_or.at(clear, self.ids // 8, (1 << (self.ids % 8)).astype(np.uint8))
        errors &= ~clear
        n = len(errors)
        ranks = rng.random((n, len(self.layers))).argsort(axis=1).argsort(axis=1)
        nodes = np.zeros(n, dtype=np.int64)
        for i, layer in enumerate(self.layers):
            edge = layer.step(nodes, rng)
            nodes = layer.dst[edge]
            rows = np.flatnonzero(ranks[:, i] < self.k)
            ids = layer.ids[edge[rows]]
            errors[rows, ids // 8] |= (1 << (ids % 8)).astype(np.uint8)

    def log_ratio(self, errors: _Bits) -> _Floats:
        # Marginalize over every compatible walk, including its unobserved steps.
        # A retained edge pins the new frontier to a single vertex.
        n = len(errors)
        frontier = np.ones((n, 1))
        log = np.full(n, self.log_base)
        count = np.zeros(n, dtype=np.int64)
        for layer in self.layers:
            bits = (errors[:, layer.ids // 8] >> (layer.ids % 8).astype(np.uint8)) & 1
            fired = bits.sum(axis=1, dtype=np.int64)
            count += fired
            log[fired > 1] = -np.inf
            rows = np.flatnonzero(fired == 1)
            edge = bits[rows].argmax(axis=1)
            mass = frontier[rows, layer.src[edge]] * layer.prob[edge]
            with np.errstate(divide="ignore"):
                log[rows] += np.log(mass) - layer.log_odds[edge]
            frontier = frontier @ layer.transition
            frontier[rows] = 0
            frontier[rows, layer.dst[edge]] = 1
        log[count != self.k] = -np.inf
        return log


class _Count:
    """Target law conditioned on exactly k active mechanisms in this lane."""

    def __init__(self, p: _Floats, k: int):
        self.k = k
        odds = p / (1 - p)
        # suffix[j][i] sums products of j distinct odds at indices >= i.
        # Scaling each row keeps the inverse CDF stable for rare events.
        self.suffix = [np.ones(len(p) + 1)]
        self.log_mass = float(np.log1p(-p).sum())
        for _ in range(k):
            row = np.r_[np.cumsum((odds * self.suffix[-1][1:])[::-1])[::-1], 0.0]
            self.log_mass += math.log(row[0])
            self.suffix.append(row / row[0])

    def force(self, errors: _Bits, rng: np.random.Generator) -> None:
        errors.fill(0)
        rows = np.arange(len(errors))
        start = np.zeros(len(errors), dtype=np.int64)
        for suffix in self.suffix[:0:-1]:
            value = (1 - rng.random(len(errors))) * suffix[start]
            ids = np.searchsorted(-suffix, -value, side="right") - 1
            errors[rows, ids // 8] |= (1 << (ids % 8)).astype(np.uint8)
            start = ids + 1


def _shortest(edges: dict[_Edge, list[int]], p: _Floats) -> _Path | None:
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    left = _distances(adj, _START)
    if _END not in left:
        return None
    right = _distances(adj, _END)
    length = left[_END]
    layers: list[list[tuple[int, int, int]]] = [[] for _ in range(length)]
    for (u, v), ids in edges.items():
        if u not in left:
            continue
        if left[u] > left[v]:
            u, v = v, u
        if left[u] + 1 + right[v] == length:
            layers[left[u]].extend((u, v, i) for i in ids)
    return _Path([_Layer(layer, p) for layer in layers])


def _paths(circuit: stim.Circuit, model: stim.DetectorErrorModel) -> list[_Path]:
    """Use decomposition for connectivity only. Draw whole original mechanisms."""
    # Resolve connected detector components before attaching boundary nodes.
    adj: dict[int, set[int]] = defaultdict(set)
    labels: dict[_Edge, int] = {}
    conflicts: dict[int, int] = defaultdict(int)
    boundary: dict[int, set[int]] = defaultdict(set)
    for op in circuit.detector_error_model(
        decompose_errors=True, ignore_decomposition_failures=True
    ).flattened():
        if op.type != "error":
            continue
        det: list[int] = []
        mask = 0
        for t in [*op.targets_copy(), None]:
            if t is None or t.is_separator():
                if len(det) == 2:
                    u, v = sorted(det)
                    adj[u].add(v)
                    adj[v].add(u)
                    conflicts[u] |= labels.get((u, v), mask) ^ mask
                    labels[u, v] = mask
                elif len(det) == 1:
                    boundary[det[0]].add(mask)
                    adj[det[0]]
                det = []
                mask = 0
            elif t.is_relative_detector_id():
                det.append(t.val)
            else:
                mask ^= 1 << t.val
    records = []
    for op in model:
        if op.type == "error":
            targets = op.targets_copy()
            ds = tuple(t.val for t in targets if t.is_relative_detector_id())
            obs = sum(1 << t.val for t in targets if t.is_logical_observable_id())
            records.append((ds, obs, op.args_copy()[0]))
    p = np.array([row[2] for row in records])
    paths = []
    seen: set[int] = set()
    for root in sorted(adj):
        if root in seen:
            continue
        # Move internal observable parity to the two boundary classes.
        parity = {root: 0}
        stack = [root]
        conflict = 0
        while stack:
            u = stack.pop()
            conflict |= conflicts[u]
            for v in adj[u]:
                other = parity[u] ^ labels[min(u, v), max(u, v)]
                if v in parity:
                    conflict |= other ^ parity[v]
                else:
                    parity[v] = other
                    stack.append(v)
        seen.update(parity)
        for bit in range(model.num_observables):
            flag = 1 << bit
            if conflict & flag:
                continue
            classes = {
                bool((label ^ parity[u]) & flag)
                for u in parity
                for label in boundary.get(u, ())
            }
            if len(classes) != 2:
                continue
            edges: dict[_Edge, list[int]] = defaultdict(list)
            for i, (ds, obs, prob) in enumerate(records):
                if not 0 < prob < 1:
                    continue
                projected = [q for q in ds if q in parity]
                if len(projected) == 2:
                    u, v = sorted(projected)
                    if v not in adj[u] or (obs ^ parity[u] ^ parity[v]) & flag:
                        continue
                elif len(projected) == 1:
                    v = projected[0]
                    if not any(
                        not (label ^ obs) & flag for label in boundary.get(v, ())
                    ):
                        continue
                    u = _START if (obs ^ parity[v]) & flag else _END
                else:
                    continue
                edges[u, v].append(i)
            path = _shortest(edges, p)
            if path is not None:
                paths.append(path)
    return paths


class _Directed:
    """Mix actual walks with broad coverage at the minimum half-path count."""

    def __init__(self, circuit: stim.Circuit, model: stim.DetectorErrorModel):
        self.paths = _paths(circuit, model)
        self.count_law = None
        if self.paths:
            p = np.array([op.args_copy()[0] for op in model if op.type == "error"])
            if np.all(p < 1):
                self.count_law = _Count(p, min(path.k for path in self.paths))

    def force(
        self, errors: _Bits, rng: np.random.Generator, count_share: float = 0.8
    ) -> None:
        families = rng.integers(len(self.paths), size=len(errors))
        if self.count_law is not None:
            broad = rng.random(len(errors)) < count_share
            group = errors[broad]
            self.count_law.force(group, rng)
            errors[broad] = group
            families[broad] = -1
        for j, path in enumerate(self.paths):
            rows = families == j
            if rows.any():
                group = errors[rows]
                path.force(group, rng)
                errors[rows] = group

    def component_logs(self, errors: _Bits, active: _Floats) -> tuple[_Floats, _Floats]:
        walk = np.asarray(
            np.logaddexp.reduce([path.log_ratio(errors) for path in self.paths], axis=0)
            - math.log(len(self.paths)),
            dtype=np.float64,
        )
        if self.count_law is None:
            return walk, walk
        broad = np.where(active == self.count_law.k, -self.count_law.log_mass, -np.inf)
        return walk, broad
