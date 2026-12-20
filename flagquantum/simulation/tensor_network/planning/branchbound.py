"""Branch-and-bound search over compressed contractions.

Derived from ``cotengra/experimental/path_compressed_branchbound.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from typing import Any

from .compressed_tree import ContractionTreeCompressed
from .cost import get_score_fn
from .greedy import ssa_to_linear
from .hypergraph import get_hypergraph


class CompressedExhaustive:
    """Exhaustively search all possible contraction orders for a given
    compressed bond dimension, using several forms of pruning and local
    hueristics to accelerate the search.

    Parameters
    ----------
    chi : int
        The max bond dimension of the compressed hypergraph.
    max_nodes : int, optional
        Set the maximum number of contraction steps to consider.
    max_time : float, optional
        Set the maximum time to spend on the search.
    local_score : callable, optional
        A function that assigns a score to a potential contraction, with a
        lower score giving more priority to explore that contraction earlier.
        It should have signature::

            local_score(step : int, tracker: CompressedStatsTracker) -> float

        where ``step`` is the number of steps so far, ``tracker`` is a
        `CompressedStatsTracker` object that tracks various properties
        like flops and peak size.
    exploration_power : float, optional
        If not ``0.0``, the inverse power to which the step is raised in the
        default local score function. Higher values favor exploring more
        promising branches early on - at the cost of increased memory. Ignored
        if ``local_score`` is supplied.
    best_score : float, optional
        Manually specify an upper bound for best score found so far.
    progbar : bool, optional
        If ``True``, display a progress bar.
    """

    def __init__(
        self,
        minimize: Any,
        max_nodes: Any = float("inf"),
        max_time: Any = None,
        local_score: Any = None,
        exploration_power: Any = 0.0,
        best_score: Any = None,
        progbar: Any = False,
    ) -> None:
        if isinstance(minimize, str) and "compressed" not in minimize:
            minimize = minimize + "-compressed"
        self.minimize = get_score_fn(minimize)
        self.chi = self.minimize.chi
        self.compress_late = self.minimize.compress_late

        if best_score is None:
            self.best_score = float("inf")
        else:
            self.best_score = abs(best_score)
        self.best_ssa_path: Any = None
        self.counter: Any = None
        self.queue: list[tuple[Any, int]] = []
        self.cands: dict[int, Any] = {}
        self.seen: dict[Any, float] = {}
        self.max_nodes = max_nodes
        self.max_time = max_time
        self.exploration_power = exploration_power
        self.allow: Any = None

        if local_score is None:
            if exploration_power <= 0:

                def local_score(step: Any, tracker: Any) -> Any:
                    """Default ordering is depth first greedy search based on
                    memory removed.
                    """
                    return -step, tracker.size_change

            else:

                def local_score(step: Any, tracker: Any) -> Any:
                    """Use the actual score to order search, but modified by
                    how 'complete' the contraction is to favor finishing.
                    """
                    return tracker.score / (step + 1) ** (1 / self.exploration_power)

        self.local_score = local_score
        self.progbar = progbar

    def setup(self, inputs: Any, output: Any, size_dict: Any) -> None:
        """Set-up the optimizer with a specific contraction."""
        if self.counter is None:
            factory: Callable[..., Any] = get_hypergraph
            hg = factory(
                inputs,
                output,
                size_dict,
                accel=False,
            )
            # maps node integer to subgraph
            tree_map = {i: frozenset([i]) for i in hg.nodes}
            # keeps track of scores on the fly
            tracker0 = self.minimize.get_compressed_stats_tracker(hg)
            ssa_path0: tuple[Any, ...] = ()
            self.chi = tracker0.chi

            # the actual queue is a heap so need to reference candidates by int
            self.counter = itertools.count()
            c = next(self.counter)

            # our initial search space is the full graph
            self.root = (hg, tree_map, ssa_path0, tracker0)
            self.cands = {c: self.root}
            self.queue = [(self.local_score(0, tracker0), c)]

            self.seen = {}
            self.priority_queue: list[int] = []

    def expand_node(
        self,
        i: Any,
        j: Any,
        hg: Any,
        tree_map: Any,
        ssa_path: Any,
        tracker: Any,
        high_priority: Any = False,
    ) -> Any:
        """Given a current contraction node, expand it by contracting nodes
        ``i`` and ``j``.

        Parameters
        ----------
        i, j : int
            The nodes to contract.
        hg : Hypergraph
            The hypergraph to contract.
        ssa_path : list
            The contraction path so far.
        tracker : CompressedStatsTracker
            Scoring object that tracks costs of current compressed contraction.
        high_priority : bool, optional
            If True, the contraction will be assessed before any other normal
            contractions.

        Returns
        -------
        int or None
            The contraction index, or None if the contraction is guaranteed to
            be worse than another contraction.
        """
        ti = tree_map[i]
        tj = tree_map[j]
        tij = ti | tj
        if (self.allow is not None) and (tij not in self.allow):
            # search is restricted to a subset of pairs excluding tij
            return

        # fork this node
        hg = hg.copy()
        tracker = tracker.copy()

        # simulate a contraction step while tracking costs
        tracker.update_pre_step()

        if self.compress_late:
            tracker.update_pre_compress(hg, i, j)
            # compress late - just before contraction
            hg.compress(self.chi, hg.get_node(i) + hg.get_node(j))
            tracker.update_post_compress(hg, i, j)

        tracker.update_pre_contract(hg, i, j)
        ij = hg.contract(i, j)
        tracker.update_post_contract(hg, ij)

        if not self.compress_late:
            tracker.update_pre_compress(hg, ij)
            # compress early - immediately after contraction
            hg.compress(self.chi, hg.get_node(ij))
            tracker.update_post_compress(hg, ij)

        tracker.update_post_step()

        if tracker.score >= self.best_score:
            # already worse than best score seen -> drop
            return

        tree_map_next = tree_map.copy()
        del tree_map_next[i]
        del tree_map_next[j]
        tree_map_next[ij] = tij

        # uniquely identify partially contracted graph
        graph_key = frozenset(tree_map_next.values())
        if tracker.score >= self.seen.get(graph_key, float("inf")):
            # already reached this exact point with an equal or better score
            return
        # record new or better score
        self.seen[graph_key] = tracker.score

        # construct the next candidate and add to queue
        new_ssa_path = ssa_path + ((j, i) if j < i else (i, j),)
        c = next(self.counter)
        self.cands[c] = (
            hg,
            tree_map_next,
            new_ssa_path,
            tracker,
        )

        if not high_priority:
            # this is used to determine priority within the queue
            step = len(new_ssa_path)
            priority = self.local_score(step, tracker)
            heapq.heappush(self.queue, (priority, c))
        else:
            self.priority_queue.append(c)

        return c

    def _update_progbar(self, pbar: Any, c: Any) -> None:
        if self.progbar:
            pbar.update()
            pbar.set_description(
                f"[{c}] cands:{len(self.cands)} best:{self.best_score:.2f}",
                refresh=False,
            )

    def run(self, inputs: Any, output: Any, size_dict: Any) -> None:
        self.setup(inputs, output, size_dict)

        pbar: Any
        if self.progbar:
            import tqdm

            pbar = tqdm.tqdm()
        else:
            pbar = None

        if self.max_time is not None:
            import time

            time0 = time.time()

            def should_stop(c: Any) -> Any:
                return (time.time() - time0 >= self.max_time) or (
                    self.best_ssa_path and c and (c > self.max_nodes)
                )

        else:

            def should_stop(c: Any) -> Any:
                return self.best_ssa_path and c and (c > self.max_nodes)

        def edge_sort(edge_nodes: Any) -> Any:
            edge, _ = edge_nodes
            return edge
            # return sum(hg.node_size(n) for n in nodes), edge

        try:
            while self.cands:
                if self.priority_queue:
                    c = self.priority_queue.pop()
                else:
                    # get candidate with the best rank
                    _, c = heapq.heappop(self.queue)

                hg, tree_map, ssa_path, tracker = self.cands.pop(c)

                # check if full contraction
                if hg.get_num_nodes() == 1:
                    # ignore unless beats best so far
                    if tracker.score < self.best_score:
                        self.best_score = tracker.score
                        self.best_ssa_path = ssa_path
                        self._update_progbar(pbar, c)
                    continue

                # check next candidate contractions
                for _, nodes in sorted(hg.edges.items(), key=edge_sort):
                    if len(nodes) != 2:
                        continue
                    c = self.expand_node(
                        nodes[0], nodes[1], hg, tree_map, ssa_path, tracker
                    )

                if should_stop(c):
                    break

        except KeyboardInterrupt:
            pass
        finally:
            if self.progbar:
                pbar.close()

    @property
    def ssa_path(self) -> Any:
        return self.best_ssa_path

    @property
    def path(self) -> Any:
        return ssa_to_linear(self.ssa_path)

    def explore_path(
        self, path: Any, high_priority: Any = True, restrict: Any = False
    ) -> None:
        """Explicitly supply a path to be added to the search space, by default
        it is added to the priority queue and will be processed first.

        Parameters
        ----------
        path : sequence[tuple[int]]
            A contraction path to explore.
        high_priority : bool, optional
            If ``True``, the path will be assessed before anything else,
            regardless of cost - the default.
        restrict : bool, optional
            If ``True``, only allow contractions in this path, so only the
            order will be optimized.
        """
        # convert to ssa_path
        hg, tree_map, ssa_path, tracker = self.root

        if restrict and self.allow is None:
            self.allow = set()

        ssas = list(range(hg.get_num_nodes()))
        ssa = ssas[-1]
        for pi, pj in path:
            i, j = map(ssas.pop, sorted((pi, pj), reverse=True))
            ssa += 1
            ij = ssa
            if restrict:
                self.allow.add(tree_map[i] | tree_map[j])
            ssas.append(ij)
            c = self.expand_node(
                i,
                j,
                hg,
                tree_map,
                ssa_path,
                tracker,
                high_priority=high_priority,
            )
            if c is None:
                return

            # descend to the next contraction in the path
            hg, tree_map, ssa_path, tracker = self.cands[c]

    def search(
        self, inputs: Any, output: Any, size_dict: Any
    ) -> ContractionTreeCompressed:
        """Run and return the best ``ContractionTreeCompressed``."""
        self.run(inputs, output, size_dict)
        return ContractionTreeCompressed.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=self.ssa_path,
        )

    def __call__(self, inputs: Any, output: Any, size_dict: Any) -> Any:
        """Run and return the best ``path``."""
        self.run(inputs, output, size_dict)
        return self.path
