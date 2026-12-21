"""Monte Carlo search over compressed contraction frontiers.

Derived from ``cotengra/experimental/path_compressed_mcts.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import combinations
from typing import Any

from ..compressed_cost import CompressedPeakObjective
from ..compressed_tree import ContractionTreeCompressed
from ..greedy import ssa_to_linear
from ..hypergraph import get_hypergraph
from ..utils import GumbelBatchedGenerator


class Node:
    __slots__ = (
        "hg",
        "n",
        "graph_key",
        "nid_path",
        "size",
        "local_score",
        "forward_score",
        "mean",
        "count",
        "leaf_score",
    )

    def __init__(
        self,
        hg: Any,
        nid_path: Any,
        size: Any,
        local_score: Any,
        forward_score: Any,
    ) -> None:
        self.hg = hg
        self.n = hg.get_num_nodes()
        self.graph_key = (
            frozenset(hg.nodes.items()),
            frozenset((e, hg.size_dict[e]) for e in hg.edges),
        )
        self.nid_path = nid_path
        self.size = size
        self.local_score = local_score
        self.forward_score = forward_score

        self.count = 0
        self.mean = 0.0
        self.leaf_score = -math.inf

    def update(self, x: Any) -> None:
        """Report the score ``x``, presumably from a child node, updating this
        nodes score.
        """
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count

        phi = math.log2(self.mean)
        phi -= (phi / self.count) ** 0.5
        self.leaf_score = phi

    def __hash__(self) -> int:
        return hash((self.graph_key, self.size))

    def __lt__(self, other: Node) -> bool:
        return self.leaf_score < other.leaf_score

    def __repr__(self) -> str:
        return (
            f"<Node(|V|={self.n}, "
            f"fscore={math.log2(self.forward_score)}, "
            f"lscore={self.leaf_score}, "
            f"count={self.count}, "
            f"id={id(self)})>"
        )


class MCTS:
    """Search compressed paths with stochastic or optimizer-guided completions.

    The score counts peak aggregate tensor elements with late compression.
    Set max_rollouts to limit completed simulations on larger graphs.
    """

    def __init__(
        self,
        chi: Any,
        T: float = 0.1,  # noqa: N803
        prune: Any = True,
        optimize: Any = None,
        optimize_factory: Any = False,
        seed: Any = None,
        *,
        max_rollouts: int | None = None,
        progbar: bool = False,
    ) -> None:
        if chi < 1 or (max_rollouts is not None and max_rollouts < 1):
            raise ValueError("chi and max_rollouts must be positive")
        self.max_rollouts = max_rollouts
        self.progbar = progbar
        self.rollouts = 0
        self.chi = chi
        self.T = T
        self.prune = prune
        self.optimize = optimize
        self.optimize_factory = optimize_factory
        self.best_score = float("inf")
        self.best_nid_path: Any = None
        self.children: dict[Node, set[Node]] = {}
        self.parents: dict[Node, Node] = {}
        self.seen: dict[Any, float] = {}
        self.leaves: set[Node] = set()
        self.root: Node | None = None
        self.N = 0
        self.gmblgen = GumbelBatchedGenerator(seed)

    def __repr__(self) -> str:
        return (
            "<MCTS("
            f"bs: {self.best_score}, "
            f"nT: {len(self.parents)}, "
            f"lq: {len(self.leaves)}"
            ")>"
        )

    def setup(self, inputs: Any, output: Any, size_dict: Any) -> None:
        """Reset all search state, including the incumbent, for this problem."""
        if not inputs:
            raise ValueError("MCTS requires at least one tensor")
        self.children.clear()
        self.parents.clear()
        self.seen.clear()
        self.leaves.clear()
        self.best_score = math.inf
        self.best_nid_path = None
        self.rollouts = 0
        factory: Callable[..., Any] = get_hypergraph
        hg = factory({1 << i: term for i, term in enumerate(inputs)}, output, size_dict)
        self.N = len(inputs)
        size = sum(map(hg.node_size, hg.nodes))
        self.root = Node(hg, (), size, 0, size)
        self.check_node(self.root)

    def get_ssa_path(self) -> list[tuple[int, int]]:
        """Convert unique node identifiers to ssa."""
        if self.best_nid_path is None:
            raise ValueError("No complete path yet")
        ssa_path = []
        ssa = self.N
        ssa_lookup = {1 << i: i for i in range(ssa)}
        for i, j in self.best_nid_path:
            ij = i | j
            ssa_lookup[ij] = ssa
            ssa += 1
            ssa_path.append((ssa_lookup[i], ssa_lookup[j]))
        return ssa_path

    def check_node(self, node: Node) -> None:
        """Expand neighboring pairs and fall back to outer products for disconnected components."""
        if node in self.children:
            return
        hg = node.hg
        children = self.children[node] = set()
        pairs = {
            pair
            for edge in hg.edges.values()
            for pair in combinations(sorted(set(edge)), 2)
        }
        for i, j in sorted(pairs or combinations(sorted(hg.nodes), 2)):
            graph = hg.copy()
            graph.compress(self.chi, graph.get_node(i) + graph.get_node(j))
            graph.contract(i, j, node=i | j)
            size = sum(map(graph.node_size, graph.nodes))
            peak = max(node.forward_score, size)
            child = Node(graph, node.nid_path + ((i, j),), size, size - node.size, peak)
            if self.prune and (
                peak >= self.best_score
                or peak >= self.seen.get(child.graph_key, math.inf)
            ):
                continue
            self.seen[child.graph_key] = peak
            children.add(child)
            self.parents[child] = node

    def delete_node(self, node: Node) -> Node | None:
        """Remove an exhausted subtree and any newly exhausted ancestors."""
        parent = self.parents.get(node)
        queue = [node]
        while queue:
            current = queue.pop()
            queue.extend(self.children.pop(current, ()))
            self.leaves.discard(current)
            self.parents.pop(current, None)
        if parent is not None:
            self.children[parent].discard(node)
            if not self.children[parent]:
                return self.delete_node(parent)
        return parent

    def backprop(self, node: Node) -> None:
        if node.n != 1:
            raise ValueError("Only completed paths have a terminal score")
        score = node.forward_score
        if score < self.best_score:
            self.best_score = score
            self.best_nid_path = node.nid_path
        self.rollouts += 1
        while True:
            node.update(score)
            if node not in self.parents:
                break
            node = self.parents[node]

    def is_deadend(self, node: Node) -> bool:
        if self.prune and (
            node.forward_score >= self.best_score
            or node.forward_score > self.seen.get(node.graph_key, math.inf)
        ):
            return True
        return node.n > 1 and node in self.children and not self.children[node]

    def simulate_node(self, node: Node) -> None:
        """Sample one completion, favoring small local increases in storage."""
        while node.n > 1:
            self.check_node(node)
            if self.is_deadend(node):
                self.delete_node(node)
                return
            node = min(
                sorted(self.children[node], key=lambda c: c.nid_path),
                key=lambda c: c.local_score - self.T * self.gmblgen(),
            )
        self.backprop(node)
        self.delete_node(node)

    def simulate_optimized(self, node: Node) -> None:
        optimize = self.optimize() if self.optimize_factory else self.optimize
        graph = node.hg
        ids = list(graph.nodes)
        if node.n > 1:
            path = optimize(
                inputs=tuple(graph.nodes.values()),
                output=graph.output,
                size_dict=graph.size_dict,
            )
            for step in path:
                if len(step) != 2:
                    break
                i, j = sorted(step, reverse=True)
                pair = tuple(sorted((ids.pop(i), ids.pop(j))))
                self.check_node(node)
                child = next(
                    (c for c in self.children[node] if c.nid_path[-1] == pair), None
                )
                if child is None:
                    break
                ids.append(pair[0] | pair[1])
                node = child
        self.simulate_node(node)

    def descend(self) -> None:
        """Select by the visit-adjusted log peak and roll out one new branch."""
        node = self.root
        if node is None or node not in self.children:
            return
        while node in self.leaves:
            if self.is_deadend(node):
                self.delete_node(node)
                return
            node = min(self.children[node], key=lambda c: (c.leaf_score, c.nid_path))
        self.leaves.add(node)
        if self.optimize is None:
            self.simulate_node(node)
        else:
            self.simulate_optimized(node)

    @property
    def ssa_path(self) -> list[tuple[int, int]]:
        return self.get_ssa_path()

    @property
    def path(self) -> list[list[int]]:
        return ssa_to_linear(self.ssa_path, self.N)

    def run(self, inputs: Any, output: Any, size_dict: Any) -> None:
        self.setup(inputs, output, size_dict)
        progress = None
        if self.progbar:
            from tqdm import tqdm

            progress = tqdm(total=self.max_rollouts)
        try:
            while self.children and (
                self.max_rollouts is None or self.rollouts < self.max_rollouts
            ):
                previous = self.rollouts
                self.descend()
                if progress is not None:
                    progress.update(self.rollouts - previous)
        finally:
            if progress is not None:
                progress.close()

    def search(
        self, inputs: Any, output: Any, size_dict: Any
    ) -> ContractionTreeCompressed:
        self.run(inputs, output, size_dict)
        return ContractionTreeCompressed.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=self.ssa_path,
            objective=CompressedPeakObjective(chi=self.chi, compress_late=True),
        )

    def __call__(self, inputs: Any, output: Any, size_dict: Any) -> list[list[int]]:
        self.run(inputs, output, size_dict)
        return self.path
