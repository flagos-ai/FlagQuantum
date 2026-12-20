"""TreeOrder mixin compatible with cotengra 0.8.3.

Derived from ``cotengra/core.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: separate construction, node accounting, path ordering and
refinement into native planning modules.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import collections
import functools
import itertools
import math
from collections.abc import Callable, Iterable
from typing import Any

from .tree_meta import TreeState, get_with_default
from .utils import (
    deprecated,
)


class TreeOrder:
    def flat_tree(self: TreeState, order: Any = None) -> Any:
        """Create a nested tuple representation of the contraction tree like::

            ((0, (1, 2)), ((3, 4), ((5, (6, 7)), (8, 9))))

        Such that the contraction will progress like::

            ((0, (1, 2)), ((3, 4), ((5, (6, 7)), (8, 9))))
            ((0, 12), (34, ((5, 67), 89)))
            (012, (34, (567, 89)))
            (012, (34, 56789))
            (012, 3456789)
            0123456789

        Where each integer represents a leaf (i.e. single element node).
        """
        tups: dict[Any, Any] = dict(zip(self.gen_leaves(), range(self.N), strict=False))

        for parent, left_child, r in self.traverse(order=order):
            tups[parent] = tups[left_child], tups[r]

        return tups[self.root]

    def get_leaves_ordered(self: TreeState) -> Any:
        """Return the list of leaves as ordered by the contraction tree.

        Returns
        -------
        tuple[node_type]
        """
        if not self.is_complete():
            raise ValueError("Can't order the leaves until tree is complete.")

        return tuple(
            node
            for node in itertools.chain.from_iterable(self.traverse())
            if self.is_leaf(node)
        )

    def get_path(self: TreeState, order: Any = None) -> tuple[tuple[int, int], ...]:
        """Generate a standard path (with linear recycled ids) from the
        contraction tree.

        Parameters
        ----------
        order : None, "dfs", or callable, optional
            How to order the contractions within the tree. If a callable is
            given (which should take a node as its argument), try to contract
            nodes that minimize this function first.

        Returns
        -------
        path: tuple[tuple[int, int]]
        """
        from bisect import bisect_left

        ssa = self.N
        ssas = list(range(ssa))
        node_to_ssa = dict(zip(self.gen_leaves(), ssas, strict=False))
        path = []

        for parent, left, right in self.traverse(order=order):
            # map nodes to ssas
            lssa = node_to_ssa[left]
            rssa = node_to_ssa[right]
            # map ssas to linear indices, using bisection
            i, j = sorted((bisect_left(ssas, lssa), bisect_left(ssas, rssa)))
            # 'contract' nodes
            ssas.pop(j)
            ssas.pop(i)
            path.append((i, j))
            ssas.append(ssa)
            # update mapping
            node_to_ssa[parent] = ssa
            ssa += 1

        return tuple(path)

    path = deprecated(get_path, "path", "get_path")

    def get_numpy_path(self: TreeState, order: Any = None) -> Any:
        """Generate a path compatible with the `optimize` kwarg of
        `numpy.einsum`.
        """
        return ["einsum_path", *self.get_path(order=order)]

    def get_ssa_path(self: TreeState, order: Any = None) -> tuple[tuple[int, int], ...]:
        """Generate a single static assignment path from the contraction tree.

        Parameters
        ----------
        order : None, "dfs", or callable, optional
            How to order the contractions within the tree. If a callable is
            given (which should take a node as its argument), try to contract
            nodes that minimize this function first.

        Returns
        -------
        ssa_path: tuple[tuple[int, int]]
        """
        ssa_path = []
        pos = dict(zip(self.gen_leaves(), range(self.N), strict=False))

        for parent, left_child, r in self.traverse(order=order):
            i, j = sorted((pos[left_child], pos[r]))
            ssa_path.append((i, j))
            pos[parent] = len(ssa_path) + self.N - 1

        return tuple(ssa_path)

    ssa_path = deprecated(get_ssa_path, "ssa_path", "get_ssa_path")

    def _default_surface_order(self: TreeState, node: Any) -> Any:
        return (self.get_extent(node), self.get_centrality(node))

    surface_order: Callable[..., Any] = _default_surface_order

    def set_surface_order_from_path(self: TreeState, ssa_path: Any) -> Any:

        # first get dict from contractions to parents (don't usually store)
        parent_map = {}
        for p, left_child, r in self.traverse():
            parent_map[frozenset([left_child, r])] = p

        # then traverse up in given ssa_path order,
        # assigning parent node ordering 'score' incrementally
        parent_scores = {}
        node_map = {i: n for i, n in enumerate(self.gen_leaves())}
        for j, p in enumerate(ssa_path):
            lr = frozenset(node_map[i] for i in p)
            p = parent_map[lr]
            parent_scores[p] = j
            node_map[self.N + j] = p

        self.surface_order = functools.partial(
            get_with_default, obj=parent_scores, default=float("inf")
        )

    def get_path_surface(self: TreeState) -> Any:
        return self.get_path(order=self.surface_order)

    path_surface = deprecated(get_path_surface, "path_surface", "get_path_surface")

    def get_ssa_path_surface(self: TreeState) -> Any:
        return self.get_ssa_path(order=self.surface_order)

    ssa_path_surface = deprecated(
        get_ssa_path_surface, "ssa_path_surface", "get_ssa_path_surface"
    )

    def get_spans(self: TreeState) -> Any:
        """Get all (which could mean none) potential embeddings of this
        contraction tree into a spanning tree of the original graph.

        Returns
        -------
        tuple[dict[frozenset[int], frozenset[int]]]
        """
        ind_to_term = collections.defaultdict(set)
        for i, term in enumerate(self.inputs):
            for ix in term:
                ind_to_term[ix].add(i)

        def boundary_pairs(node: Any) -> set[tuple[int, int]]:
            """Get nodes along the boundary of the bipartition represented by
            ``node``.
            """
            pairs = set()
            involved = self.get_involved(node)
            legs = self.get_legs(node)
            removed = [ix for ix in involved if ix not in legs]
            for ix in removed:
                # for every index across the contraction
                l1, l2 = ind_to_term[ix]

                # can either span from left to right or right to left
                pairs.add((l1, l2))
                pairs.add((l2, l1))

            return pairs

        # first span choice is any nodes across the top level bipart
        candidates: list[dict[str, Any]] = [
            {
                # which intermedate nodes map to which leaf nodes
                "map": {self.root: self.input_to_node(l2)},
                # the leaf nodes in the spanning tree
                "spine": {l1, l2},
            }
            for l1, l2 in boundary_pairs(self.root)
        ]

        for _, left_child, r in self.descend():
            for child in (r, left_child):
                # for each current candidate check all the possible extensions
                for _ in range(len(candidates)):
                    cand = candidates.pop(0)

                    # don't need to do anything for
                    if self.is_leaf(child):
                        candidates.append(
                            {
                                "map": {child: child, **cand["map"]},
                                "spine": cand["spine"].copy(),
                            }
                        )

                    for l1, l2 in boundary_pairs(child):
                        if (l1 in cand["spine"]) or (l2 not in cand["spine"]):
                            # pair does not merge inwards into spine
                            continue

                        # valid extension of spanning tree
                        candidates.append(
                            {
                                "map": {
                                    child: self.input_to_node(l2),
                                    **cand["map"],
                                },
                                "spine": cand["spine"] | {l1, l2},
                            }
                        )

        return tuple(c["map"] for c in candidates)

    def compute_centralities(self: TreeState, combine: Any = "mean") -> Any:
        """Compute a centrality for every node in this contraction tree."""
        hg = self.get_hypergraph(accel="auto")
        cents = hg.simple_centrality()

        for i, leaf in enumerate(self.gen_leaves()):
            self.info[leaf]["centrality"] = cents[i]

        combine = {
            "mean": lambda x, y: (x + y) / 2,
            "sum": lambda x, y: x + y,
            "max": max,
            "min": min,
        }.get(combine, combine)

        for p, left_child, r in self.traverse("dfs"):
            self.info[p]["centrality"] = combine(
                self.info[left_child]["centrality"], self.info[r]["centrality"]
            )

    def get_hypergraph(self: TreeState, accel: Any = False) -> Any:
        """Get a hypergraph representing the uncontracted network (i.e. the
        leaves).
        """
        if accel is True:
            raise NotImplementedError(
                "The accelerated hypergraph builder is not available in the "
                "native pure-Python planning core."
            )
        from .hypergraph import HyperGraph

        if accel not in (False, "auto", None, 0):
            raise ValueError(f"Unrecognized value for `accel`: {accel}.")

        factory: Callable[..., HyperGraph] = HyperGraph
        return factory(self.inputs, self.output, self.size_dict)

    def reset_contraction_indices(self: TreeState) -> None:
        """Reset all information regarding a) the explicit contraction indices
        ordering and b) cached contraction expressions. This should probably be
        called any time structural changes are made to the tree, e.g.
        reconfiguration.
        """
        # delete all derived information
        # (note legs, involved, etc. are order invariant so we can keep those)
        for node in self.children:
            for k in (
                "inds",
                "einsum_eq",
                "can_dot",
                "tensordot_axes",
                "tensordot_perm",
            ):
                self.info[node].pop(k, None)

        # invalidate any compiled contractions
        self.contraction_cores.clear()

    def sort_contraction_indices(
        self: TreeState,
        priority: Any = "flops",
        make_output_contig: Any = True,
        make_contracted_contig: Any = True,
        reset: Any = True,
    ) -> Any:
        """Set explicit orders for the contraction indices of this self to
        optimize for one of two things: contiguity in contracted ('k') indices,
        or contiguity of left and right output ('m' and 'n') indices.

        Parameters
        ----------
        priority : {'flops', 'size', 'root', 'leaves'}, optional
            Which order to process the intermediate nodes in. Later nodes
            re-sort previous nodes so are more likely to keep their ordering.
            E.g. for 'flops' the mostly costly contracton will be process last
            and thus will be guaranteed to have its indices exactly sorted.
        make_output_contig : bool, optional
            When processing a pairwise contraction, sort the parent contraction
            indices so that the order of indices is the order they appear
            from left to right in the two child (input) tensors.
        make_contracted_contig : bool, optional
            When processing a pairwise contraction, sort the child (input)
            tensor indices so that all contracted indices appear contiguously.
        reset : bool, optional
            Reset all indices to the default order before sorting.
        """
        if reset:
            self.reset_contraction_indices()

        nodes: Iterable[tuple[Any, tuple[Any, ...]]]
        if priority == "flops":
            nodes = sorted(self.children.items(), key=lambda x: self.get_flops(x[0]))
        elif priority == "size":
            nodes = sorted(self.children.items(), key=lambda x: self.get_size(x[0]))
        elif priority == "root":
            nodes = ((p, (left_child, r)) for p, left_child, r in self.traverse())
        elif priority == "leaves":
            nodes = ((p, (left_child, r)) for p, left_child, r in self.descend())
        else:
            raise ValueError(priority)

        for p, (left_child, r) in nodes:
            p_inds, l_inds, r_inds = map(self.get_inds, (p, left_child, r))

            if make_output_contig and not self.is_root(p):
                # sort indices by whether they appear in the left or right
                # whether this happens before or after the sort below depends
                # on the order we are processing the nodes
                # (avoid root as don't want to modify output)

                def psort(
                    ix: str, l_inds: str = l_inds, r_inds: str = r_inds
                ) -> tuple[int, int]:
                    # group by whether in left or right input
                    return (r_inds.find(ix), l_inds.find(ix))

                p_inds = "".join(sorted(p_inds, key=psort))
                self.info[p]["inds"] = p_inds

            if make_contracted_contig:
                # sort indices by:
                # 1. if they are going to be contracted
                # 2. what order they appear in the parent indices
                # (but ignore leaf indices)
                if not self.is_leaf(left_child):

                    def lsort(
                        ix: str, p_inds: str = p_inds, r_inds: str = r_inds
                    ) -> tuple[int, int]:
                        return (r_inds.find(ix), p_inds.find(ix))

                    l_inds = "".join(sorted(self.get_legs(left_child), key=lsort))
                    self.info[left_child]["inds"] = l_inds

                if not self.is_leaf(r):

                    def rsort(
                        ix: str, l_inds: str = l_inds, p_inds: str = p_inds
                    ) -> tuple[int, int]:
                        return (p_inds.find(ix), l_inds.find(ix))

                    r_inds = "".join(sorted(self.get_legs(r), key=rsort))
                    self.info[r]["inds"] = r_inds

        if not reset:
            # still need to invalidate any cached contraction expressions
            self.contraction_cores.clear()

    def print_contractions(
        self: TreeState, sort: Any = None, show_brackets: Any = True
    ) -> None:
        """Print each pairwise contraction, with colorized indices (if
        `colorama` is installed), and other information. The color codes are:

        - blue: index appears on left and is kept
        - green: index appears on right and is kept
        - red: contracted index: appears on both sides and is removed
        - pink: batch index: appears on both sides and is kept

        Any trivial indices that appear only on one term and not in the output
        are removed and shown by the preprocessing steps.

        Parameters
        ----------
        sort : {'flops', 'size'}, optional
            Sort the contractions by either the number of floating point
            operations or the size of the intermediate tensor. By default the
            contraction are show in the order they are performed.
        show_brackets : bool, optional
            Whether to show the brackets around contiguous sections of the same
            type of indices.
        """
        try:
            from colorama import Fore

            reset = Fore.RESET
            grey = Fore.WHITE
            pink = Fore.MAGENTA
            red = Fore.RED
            blue = Fore.BLUE
            green = Fore.GREEN
        except ImportError:
            reset = grey = pink = red = blue = green = ""

        entries = []

        if self.has_preprocessing():
            for pi, eq in self.preprocessing.items():
                # eq is with canonical indices, reinsert original inputs
                replacer = dict(zip(eq.split("->")[0], self.inputs[pi], strict=False))
                eq = "".join(replacer.get(c, c) for c in eq)
                print(f"{grey}preprocess input {pi}: {reset}{eq}")
            print()

        for i, (p, left_child, r) in enumerate(self.traverse()):
            p_legs, l_legs, r_legs = map(self.get_legs, [p, left_child, r])
            p_inds, l_inds, r_inds = map(self.get_inds, [p, left_child, r])

            # print sizes and flops
            p_flops = self.get_flops(p)
            p_sz, l_sz, r_sz = (
                math.log2(self.get_size(node)) for node in [p, left_child, r]
            )
            # print whether tensordottable
            if self.get_can_dot(p):
                type_msg = "tensordot"
                perm = self.get_tensordot_perm(p)
                if perm is not None:
                    # and whether indices match tensordot
                    type_msg += "+perm"
            else:
                type_msg = "einsum"

            kpt_brck_l = "(" if show_brackets else ""
            kpt_brck_r = ")" if show_brackets else ""
            con_brck_l = "[" if show_brackets else ""
            con_brck_r = "]" if show_brackets else ""
            hyp_brck_l = "{" if show_brackets else ""
            hyp_brck_r = "}" if show_brackets else ""

            pa = (
                "".join(
                    (
                        pink + f"{hyp_brck_l}{ix}{hyp_brck_r}"
                        if (ix in l_legs) and (ix in r_legs)
                        else (
                            green + f"{kpt_brck_l}{ix}{kpt_brck_r}"
                            if ix in r_legs
                            else blue + ix
                        )
                    )
                    for ix in p_inds
                )
                .replace(f"){green}(", "")
                .replace(f"}}{pink}{{", "")
            )
            la = (
                "".join(
                    (
                        pink + f"{hyp_brck_l}{ix}{hyp_brck_r}"
                        if (ix in p_legs) and (ix in r_legs)
                        else (
                            red + f"{con_brck_l}{ix}{con_brck_r}"
                            if ix in r_legs
                            else blue + ix
                        )
                    )
                    for ix in l_inds
                )
                .replace(f"]{red}[", "")
                .replace(f"}}{pink}{{", "")
            )
            ra = (
                "".join(
                    (
                        pink + f"{hyp_brck_l}{ix}{hyp_brck_r}"
                        if (ix in p_legs) and (ix in l_legs)
                        else (
                            red + f"{con_brck_l}{ix}{con_brck_r}"
                            if ix in l_legs
                            else green + ix
                        )
                    )
                    for ix in r_inds
                )
                .replace(f"]{red}[", "")
                .replace(f"}}{pink}{{", "")
            )

            entries.append(
                (
                    p,
                    f"{grey}({i}) cost: {reset}{p_flops:.1e} "
                    f"{grey}widths: {reset}{l_sz:.1f},{r_sz:.1f}->{p_sz:.1f} "
                    f"{grey}type: {reset}{type_msg}\n"
                    f"{grey}inputs: {la},{ra}{reset}->\n"
                    f"{grey}output: {pa}\n",
                )
            )

        if sort == "flops":
            entries.sort(key=lambda x: self.get_flops(x[0]), reverse=True)
        if sort == "size":
            entries.sort(key=lambda x: self.get_size(x[0]), reverse=True)

        entries.append((None, f"{reset}"))

        o = "\n".join(entry for _, entry in entries)
        print(o)

    # --------------------- Performing the Contraction ---------------------- #

    def describe(self: TreeState, info: Any = "normal", join: str = " ") -> str | None:
        """Return a string describing the contraction tree."""
        self.contract_stats()
        if info == "normal":
            return join.join(
                (
                    f"log10[FLOPs]={self.total_flops(log=10):.2f}",
                    f"log2[SIZE]={self.max_size(log=2):.2f}",
                )
            )

        if info == "full":
            s = [
                f"log10[FLOPS]={self.total_flops(log=10):.2f}",
                f"log10[COMBO]={self.combo_cost(log=10):.2f}",
                f"log2[SIZE]={self.max_size(log=2):.2f}",
                f"log2[PEAK]={self.peak_size(log=2):.2f}",
            ]
            if self.sliced_inds:
                s.append(f"NSLICES={self.multiplicity:.2f}")
            return join.join(s)

        if info == "concise":
            s = [
                f"F={self.total_flops(log=10):.2f}",
                f"C={self.combo_cost(log=10):.2f}",
                f"S={self.max_size(log=2):.2f}",
                f"P={self.peak_size(log=2):.2f}",
            ]
            if self.sliced_inds:
                s.append(f"$={self.multiplicity:.2f}")
            return join.join(s)

        return None

    def __repr__(self: TreeState) -> str:
        if self.is_complete():
            return f"<{self.__class__.__name__}(N={self.N})>"
        s = "<{}(N={}, branches={}, complete={})>"
        return s.format(
            self.__class__.__name__,
            self.N,
            len(self.children),
            self.is_complete(),
        )

    def __str__(self: TreeState) -> str:
        if not self.is_complete():
            return self.__repr__()
        d = self.describe("concise", join=", ")
        return f"<{self.__class__.__name__}(N={self.N}, {d})>"
