"""Windowed refinement and annealing of ordered compressed paths.

Derived from ``cotengra/pathfinders/path_compressed.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from typing import Any

from .cost import get_score_fn
from .hypergraph import get_hypergraph
from .utils import GumbelBatchedGenerator, get_rng


class MiniTree:
    """A very minimal tree data structure for tracking possible contractions
    within a window only.
    """

    __slots__ = ("children", "parents", "leaves", "candidates")

    def __init__(self) -> None:
        self.children: dict[int, tuple[int, int]] = {}
        self.parents: dict[int, int] = {}
        # use these as ordered sets
        self.leaves: dict[int, None] = {}
        self.candidates: dict[int, None] = {}

    def copy(self) -> Any:
        m = object.__new__(MiniTree)
        m.children = self.children.copy()
        m.parents = self.parents.copy()
        m.leaves = self.leaves.copy()
        m.candidates = self.candidates.copy()
        return m

    def add(self, p: int, left: int, right: int) -> None:
        self.children[p] = (left, right)
        self.parents[left] = p
        self.parents[right] = p
        lleaf = left not in self.children
        rleaf = right not in self.children
        if lleaf:
            # add to leaf set
            self.leaves[left] = None
        if rleaf:
            # add to leaf set
            self.leaves[right] = None
        if lleaf and rleaf:
            # both can be contracted
            self.candidates[p] = None

    def contract(self, p: int) -> tuple[int, int]:
        self.candidates.pop(p)
        left, right = self.children.pop(p)
        self.parents.pop(left)
        self.parents.pop(right)
        self.leaves[p] = None
        try:
            pp = self.parents[p]
        except KeyError:
            # one of possibly many root nodes
            return left, right
        psibling = next(i for i in self.children[pp] if i != p)
        if psibling in self.leaves:
            self.candidates[pp] = None
        return left, right

    def __repr__(self) -> str:
        return (
            f"MiniTree("
            f"children={len(self.children)}, "
            f"parents={len(self.parents)}, "
            f"leaves={len(self.leaves)}, "
            f"candidates={len(self.candidates)}"
            ")"
        )


class EmptyMiniTree:
    __slots__ = ("candidates",)

    def __init__(self, hgi: Any, hgf: Any) -> None:
        roots: dict[int, list[int]] = {}

        # find nodes in end but not start hypergraph
        for p in hgf.nodes:
            if p not in hgi.nodes:
                roots[p] = []

        # find nodes in start but not end hypergraph
        # and group them according to root
        for left in hgi.nodes:
            if left not in hgf.nodes:
                for p in roots:
                    # is subset of p
                    if left & p == left:
                        roots[p].append(left)
                        # don't need to check other roots
                        break

        # collect possible candidates
        self.candidates: dict[int, tuple[int, int]] = {}
        # self.siblings = {}
        for p, sg in roots.items():
            # within each subgraph add potential contractions
            if len(sg) == 2:
                # only one ordering possible
                left, right = sg
                self.candidates[p] = (left, right)
            else:
                # add all connected combinations
                for left, right in itertools.combinations(sg, 2):
                    el = hgi.get_node(left)
                    er = hgi.get_node(right)
                    if not set(el).isdisjoint(er):
                        # they share an edge
                        p = left | right
                        self.candidates[p] = (left, right)

    def copy(self) -> Any:
        new = object.__new__(self.__class__)
        new.candidates = self.candidates.copy()
        return new

    def contract(self, p: int) -> tuple[int, int]:
        left, right = self.candidates.pop(p)

        # check other contractions to see if they contained left or right
        for po, (lo, ro) in tuple(self.candidates.items()):
            if lo in (left, right):
                # replace the old left with p
                del self.candidates[po]
                self.candidates[po | p] = (p, ro)
            elif ro in (left, right):
                # replace the old right with p
                del self.candidates[po]
                self.candidates[po | p] = (lo, p)

        return left, right


class Node:
    """A possible intermediate contraction state."""

    __slots__ = ("hg", "plr", "chi", "tracker", "compress_late")

    def __init__(
        self, hg: Any, plr: Any, chi: Any, tracker: Any, compress_late: Any = False
    ) -> None:
        self.hg = hg
        self.plr = plr
        self.chi = chi
        self.tracker = tracker
        self.compress_late = compress_late

    @classmethod
    def first(cls, inputs: Any, output: Any, size_dict: Any, minimize: Any) -> Node:
        factory: Callable[..., Any] = get_hypergraph
        hg = factory(
            # use bit encoding
            inputs={1 << i: term for i, term in enumerate(inputs)},
            output=output,
            size_dict=size_dict,
            # can't use bit encoding in rust
            accel=False,
        )
        plr = None

        minimize = get_score_fn(minimize)

        if minimize.chi == "auto":
            chi = max(size_dict.values()) ** 2
        else:
            chi = minimize.chi

        return cls(
            hg=hg,
            plr=plr,
            chi=chi,
            tracker=minimize.get_compressed_stats_tracker(hg),
            compress_late=minimize.compress_late,
        )

    def next(self, p: int, left: int, right: int) -> Node:
        hg = self.hg.copy()
        tracker = self.tracker.copy()

        # simulate a contraction step while tracking costs
        tracker.update_pre_step()

        if self.compress_late:
            tracker.update_pre_compress(hg, left, right)
            # compress late - just before contraction
            hg.compress(self.chi, hg.get_node(left))
            hg.compress(self.chi, hg.get_node(right))
            tracker.update_post_compress(hg, left, right)

        tracker.update_pre_contract(hg, left, right)
        hg.contract(left, right, node=p)
        tracker.update_post_contract(hg, p)

        if not self.compress_late:
            tracker.update_pre_compress(hg, p)
            # compress early - immediately after contraction
            hg.compress(self.chi, hg.get_node(p))
            tracker.update_post_compress(hg, p)

        tracker.update_post_step()

        return self.__class__(
            hg=hg,
            plr=(p, left, right),
            chi=self.chi,
            tracker=tracker,
            compress_late=self.compress_late,
        )

    def graph_key(self) -> Any:
        return frozenset(self.hg.nodes)

    def __repr__(self) -> str:
        return f"Node(num_nodes={self.hg.num_nodes}, tracker={self.tracker})"


def ssa_path_to_bit_path(path: Any) -> tuple[tuple[int, int, int], ...]:
    count = len(path) + 1
    bitpath = []
    ssa_to_bit = {i: 1 << i for i in range(count)}
    for si, sj in path:
        ni = ssa_to_bit[si]
        nj = ssa_to_bit[sj]
        nij = ni | nj
        ssa_to_bit[len(ssa_to_bit)] = nij
        bitpath.append((nij, ni, nj))

    return tuple(bitpath)


def bit_path_to_ssa_path(bitpath: Any) -> tuple[tuple[int, int], ...]:
    count = len(bitpath) + 1
    bit_to_ssa = {1 << i: i for i in range(count)}
    path = []
    for nij, ni, nj in bitpath:
        path.append((bit_to_ssa[ni], bit_to_ssa[nj]))
        bit_to_ssa[nij] = len(bit_to_ssa)
    return tuple(path)


class WindowedOptimizer:
    """ """

    def __init__(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        minimize: Any,
        ssa_path: Any,
        seed: Any = None,
    ) -> None:
        bitpath = ssa_path_to_bit_path(ssa_path)
        self.nodes = {0: Node.first(inputs, output, size_dict, minimize)}
        for c, (nij, ni, nj) in enumerate(bitpath):
            self.nodes[c + 1] = self.nodes[c].next(nij, ni, nj)
        self.rng = get_rng(seed)
        gumbel: Callable[..., Any] = GumbelBatchedGenerator
        self.gumbel = gumbel(self.rng)

    @property
    def tracker(self) -> Any:
        return self.nodes[len(self.nodes) - 1].tracker

    def plot_size_footprint(self, figsize: Any = (8, 3)) -> Any:
        import math

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        cs = range(len(self.nodes))
        xs0 = [
            math.log2(max(1, self.nodes[c].tracker.total_size_post_contract))
            for c in cs
        ]
        xs1 = [math.log2(max(1, self.nodes[c].tracker.total_size)) for c in cs]
        xs2 = [math.log2(max(1, self.nodes[c].tracker.contracted_size)) for c in cs]
        ax.plot(cs, xs0, label="total size contracted", zorder=4)
        ax.plot(cs, xs1, label="total size compressed", zorder=3)
        ax.plot(cs, xs2, label="single size", zorder=2)
        ax.legend()
        return fig, ax

    def optimize_window(
        self,
        ci: int,
        cf: int,
        order_only: bool = False,
        max_window_tries: int = 1000,
        score_temperature: float = 0.0,
        queue_temperature: float = 1.0,
        scorer: Any = None,
        queue_scorer: Any = None,
    ) -> None:
        if scorer is None:

            def scorer(nodes: Any, temperature: Any = 0.0) -> Any:
                """This is the score we want to minimize overall for the
                window.
                """
                return (
                    nodes[-1].tracker.score - temperature * self.gumbel(),
                    # secondarily try and minimize combo cost
                    nodes[-1].tracker.combo_score,
                )

        if queue_scorer is None:

            def queue_scorer(nodes: Any, temperature: Any) -> Any:
                """This is the score we use to control queue exploration, which
                is called on potentially only a partial window.
                """
                return (
                    # prioritize more complete pats
                    -len(nodes),
                    nodes[-1].tracker.score - temperature * self.gumbel(),
                )

        subtree: MiniTree | EmptyMiniTree
        if order_only:
            subtree = MiniTree()
            for c in range(ci + 1, cf):
                node = self.nodes[c]
                p, left, right = node.plr
                subtree.add(p, left, right)
        else:
            subtree = EmptyMiniTree(self.nodes[ci].hg, self.nodes[cf - 1].hg)

        counter = itertools.count()
        best_score = scorer([self.nodes[c] for c in range(ci, cf)])
        q = next(counter)
        queue: list[tuple[Any, int]] = [(0, q)]
        cands: dict[int, tuple[Any, tuple[Node, ...]]] = {
            q: (subtree, (self.nodes[ci],))
        }
        tries = 0

        while queue and tries < max_window_tries:
            # get the next candidate contraction path
            _, q = heapq.heappop(queue)
            this_subtree, this_subnodes = cands.pop(q)

            # check the next possible contractions
            for p in this_subtree.candidates:
                next_subtree = this_subtree.copy()
                left, right = next_subtree.contract(p)
                next_subnodes = this_subnodes + (
                    this_subnodes[-1].next(p, left, right),
                )
                score = scorer(next_subnodes, score_temperature)

                if score >= best_score:
                    # know no improvement, count as try and terminate
                    tries += 1
                elif next_subtree.candidates:
                    # still more to go -> add to queue
                    q = next(counter)
                    qs = queue_scorer(next_subnodes, queue_temperature)
                    heapq.heappush(queue, (qs, q))
                    cands[q] = (next_subtree, next_subnodes)
                else:
                    # finished the local contraction with good score, check it
                    for c, node in enumerate(next_subnodes[1:], ci + 1):
                        # replace the nodes in the window
                        self.nodes[c] = node
                    best_score = score
                    tries += 1

        # update the later trackers for global score changes
        for c in range(cf, len(self.nodes)):
            self.nodes[c].tracker.update_score(self.nodes[c - 1].tracker)

    def refine(
        self,
        window_size: int = 20,
        max_iterations: int = 100,
        order_only: bool = False,
        max_window_tries: int = 1000,
        score_temperature: float = 0.01,
        queue_temperature: float = 1.0,
        scorer: Any = None,
        queue_scorer: Any = None,
        progbar: bool = False,
        **kwargs: Any,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2")
        if len(self.nodes) < 3:
            return
        window_size = min(window_size, len(self.nodes))
        wl = window_size // 2
        wr = window_size - wl

        its: Any = range(max_iterations)
        if progbar:
            import tqdm

            its = tqdm.tqdm(its)

        cs = list(self.nodes.keys())
        for _ in its:
            p = [n.tracker.total_size for n in self.nodes.values()]
            wc = self.rng.choices(cs, weights=p)[0]

            # window can't extend beyond edges
            wc = min(max(wl, wc), len(self.nodes) - wr)
            self.optimize_window(
                wc - wl,
                wc + wr,
                order_only=order_only,
                max_window_tries=max_window_tries,
                score_temperature=score_temperature,
                queue_temperature=queue_temperature,
                scorer=scorer,
                queue_scorer=queue_scorer,
                **kwargs,
            )

            if progbar:
                its.set_description(f"{self.tracker}", refresh=False)

    def simulated_anneal(
        self,
        tfinal: Any = 0.0001,
        tstart: Any = 0.01,
        tsteps: Any = 50,
        numiter: Any = 50,
        select: str = "descend",
        target_size: Any = None,
        slice_mode: Any = None,
        progbar: bool = False,
    ) -> None:
        import math

        from .anneal import linspace_generator

        pbar: Any
        if progbar:
            import tqdm

            pbar = tqdm.tqdm(total=numiter * tsteps)
        else:
            pbar = None

        count = len(self.nodes)

        ns: Any
        if select == "descend":
            ns = range(count - 2, 0, -1)
        elif select == "ascend":
            ns = range(1, count - 1)
        elif select in ("random", "bounce"):
            ns = list(range(1, count - 1))
        else:
            raise ValueError(f"Unknown select mode: {select}")

        try:
            for temp in linspace_generator(tstart, tfinal, tsteps, log=True):
                for _ in range(numiter):
                    if select == "random":
                        self.rng.shuffle(ns)
                    elif select == "bounce":
                        ns.reverse()

                    for n in ns:
                        node_0 = self.nodes[n - 1]
                        node_1 = self.nodes[n]
                        node_2 = self.nodes[n + 1]

                        pa, la, ra = node_1.plr
                        pb, lb, rb = node_2.plr

                        if (pa == lb) or (pa == rb):
                            # dependent contractions
                            if pa == lb:
                                a, b, c = la, ra, rb
                            else:  # pa == rb
                                a, b, c = la, ra, lb

                            if self.rng.choice([0, 1]) == 0:
                                # propose ((AC)B)
                                x = a | c
                                node_p1 = node_0.next(x, a, c)
                                node_p2 = node_p1.next(pb, x, b)
                            else:
                                # propose (A(BC))
                                x = b | c
                                node_p1 = node_0.next(x, b, c)
                                node_p2 = node_p1.next(pb, x, a)
                        else:
                            # parallel contractions (AB)(CD)
                            node_p1 = node_0.next(pb, lb, rb)
                            node_p2 = node_p1.next(pa, la, ra)

                        current_score = max(node_1.tracker.score, node_2.tracker.score)
                        proposed_score = max(
                            node_p1.tracker.score, node_p2.tracker.score
                        )

                        delta = proposed_score - current_score
                        accept = (delta <= 0) or (
                            math.log(self.rng.random()) < -delta / temp
                        )

                        if accept:
                            self.nodes[n] = node_p1
                            self.nodes[n + 1] = node_p2

                            # # need to update any global score trackers
                            # for c in range(n + 2, len(self.nodes)):
                            #     self.nodes[c].tracker.update_score(
                            #         self.nodes[c - 1].tracker
                            #     )

                    for c in range(1, len(self.nodes)):
                        self.nodes[c].tracker.update_score(self.nodes[c - 1].tracker)

                    if progbar:
                        pbar.update()
                        pbar.set_description(
                            f"temperature={temp:.3g} {self.tracker.describe()}"
                        )

        except KeyboardInterrupt:
            pass
        finally:
            if pbar:
                pbar.close()

    def get_ssa_path(self) -> tuple[tuple[int, int], ...]:
        bitpath = [self.nodes[c].plr for c in range(1, len(self.nodes))]
        return bit_path_to_ssa_path(bitpath)
