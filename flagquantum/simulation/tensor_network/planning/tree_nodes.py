"""TreeNodes mixin compatible with cotengra 0.8.3.

Derived from ``cotengra/core.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: separate construction, node accounting, path ordering and
refinement into native planning modules.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

from .cost import DEFAULT_COMBO_FACTOR
from .tree_meta import TreeState, TreeStats, cached_node_property, legs_union
from .utils import (
    MaxCounter,
    compute_size_by_dict,
    get_symbol,
    inputs_output_to_eq,
    prod,
    unique,
)


class TreeNodes:
    def _add_node(
        self: TreeState, node: Any, check: bool = False, **kwargs: Any
    ) -> Any:
        """Add a node to this tree, specified either directly as a existing
        node type, or as a subgraph (i.e. a sequence of input positions) which
        is then converted to a node with the corresponding extent and subgraph
        information.

        Note if "ssa" nodes are used, then adding two equivalent subgraphs
        will result in *two* new nodes, since the node labels do not
        themselves encode the subgraph information.

        Parameters
        ----------
        node : node_type or Sequence[int]
            The node to add, either directly as a node type, or as a subgraph
            specified by the sequence of input positions it contains.
        check : bool, optional
            Whether to perform some basic checks on the node and tree state
            before adding the node.
        kwargs : dict, optional
            Additional information to cache about this node, for example its
            'extent' or 'subgraph'. If it is being specified as a sequence of
            input positions, these two will be injected automatically.

        Returns
        -------
        node : node_type
             The node that was added, which may be different from the input if
             the input was specified as a sequence of input positions.
        """
        # first we possibly convert from subgraph spec to node
        if not isinstance(node, self.nodeops.node_type):
            # assume node *has* been specified as sequence of input positions
            subgraph = tuple(node)

            if len(subgraph) == 1:
                # leaf node, for ssa we don't want to generate a new node
                (i,) = subgraph
                node = self.nodeops.node_from_single(i)
            elif len(subgraph) == self.N:
                # root node, for ssa we don't want to generate a new node
                node = self.root
            else:
                # intermediate, assume we can generate new node identifier
                node = self.nodeops.new_node_for_seq(subgraph)
                kwargs.setdefault("extent", len(subgraph))
                kwargs.setdefault("subgraph", subgraph)

        if check:
            if len(self.info) > 2 * self.N - 1:
                raise ValueError("There are too many children already.")
            if len(self.children) > self.N - 1:
                raise ValueError("There are too many branches already.")
            if not self.nodeops.is_valid_node(node):
                raise ValueError(f"{node} is not a valid node.")

        try:
            d = self.info[node]
        except KeyError:
            d = self.info[node] = {}

        if kwargs:
            d.update(kwargs)

        return node

    def _remove_node(self: TreeState, node: Any) -> Any:
        """Remove ``node`` from this tree and update the flops and maximum size
        if tracking them respectively, as well as input pre-processing.
        """
        node_extent = self.get_extent(node)

        if node_extent == 1:
            # leaf nodes should always exist
            self.info[node].clear()
            self.info[node]["extent"] = 1  # leaf extent is always 1
            # input: remove any associated preprocessing
            self.preprocessing.pop(self.nodeops.node_get_single_el(node), None)
        else:
            # only non-leaf nodes contribute to size, flops and write
            if self._track_size:
                self._sizes.discard(self.get_size(node))

            if self._track_flops:
                self._flops -= self.get_flops(node)

            if self._track_write:
                self._write -= self.get_size(node)

            del self.children[node]
            if node_extent == self.N:
                # root node should always exist
                self.info[node].clear()
                self.info[node]["extent"] = self.N  # root extent is always N
            else:
                del self.info[node]

    def compute_leaf_legs(self: TreeState, i: int) -> Any:
        """Compute the effective 'outer' indices for the ith input tensor. This
        is not always simply the ith input indices, due to A) potential slicing
        and B) potential preprocessing.
        """
        # indices of input tensor (after slicing which is done immediately)
        term: Sequence[Any]
        if self.sliced_inds:
            term = tuple(ix for ix in self.inputs[i] if ix not in self.sliced_inds)
        else:
            term = self.inputs[i]

        legs: dict[Any, int] = {}
        for ix in term:
            legs[ix] = legs.get(ix, 0) + 1

        # check for single term simplifications, these are treated as a simple
        # preprocessing step that only is taken into account during actual
        # contraction, and are not represented in the binary tree
        # N.B. need to compute simplifiability *after* slicing
        is_simplifiable = (
            # repeated indices (diag or traces)
            (len(term) != len(legs))
            or
            # reduced indices (are summed immediately)
            any(ix_count == self.appearances[ix] for ix, ix_count in legs.items())
        )

        if is_simplifiable:
            # compute the simplified legs -> the new effective input legs
            legs = {
                ix: ix_count
                for ix, ix_count in legs.items()
                if ix_count != self.appearances[ix]
            }
            # add a preprocessing step to the list of contractions
            eq = inputs_output_to_eq((term,), legs, canonicalize=True)
            self.preprocessing[i] = eq

        return legs

    def has_preprocessing(self: TreeState) -> bool:
        # touch all inputs legs, since preprocessing is lazily computed
        for node in self.gen_leaves():
            self.get_legs(node)
        return bool(self.preprocessing)

    def has_hyper_indices(self: TreeState) -> bool:
        """Check if there are any 'hyper' indices in the contraction, i.e.
        indices that don't appear exactly twice, when considering the inputs
        and output.
        """
        return any(ix_count != 2 for ix_count in self.appearances.values())

    @cached_node_property("extent")
    def get_extent(self: TreeState, node: Any) -> int:
        """Get the number of input tensors contained in the subgraph
        represented by ``node``.

        Parameters
        ----------
        node : node_type
            The node to compute the extent of.

        Returns
        -------
        extent : int
        """
        if node in self.children:
            left_child, r = self.children[node]
            return self.get_extent(left_child) + self.get_extent(r)
        extent: int = self.nodeops.node_size(node)
        return extent

    @cached_node_property("subgraph")
    def get_subgraph(self: TreeState, node: Any) -> tuple[int, ...]:
        """Get the sequence of input tensors contained in subgraph represented
        by ``node``.

        Parameters
        ----------
        node : node_type
            The node to compute the subgraph of.

        Returns
        -------
        subgraph : tuple[int]
            The input tensor indices contained in this subgraph.
        """
        node_extent = self.get_extent(node)
        if node_extent == 1:
            return (self.nodeops.node_get_single_el(node),)
        if node_extent == self.N:
            return tuple(range(self.N))
        try:
            left, right = self.children[node]
            return self.get_subgraph(left) + self.get_subgraph(right)
        except KeyError:
            # this should only happen if directly creating
            # incomplete nodes e.g. not in a bottom up fashion
            # ssa nodes e.g. will not support this operation
            return tuple(node)

    @cached_node_property("legs")
    def get_legs(self: TreeState, node: Any) -> Any:
        """Get the effective 'outer' indices for the collection of tensors
        in ``node``.
        """
        # should this comparison be with self.N for efficiency?
        if node == self.root:
            # root legs are output, after slicing
            # n.b. the index counts are irrelevant for the output
            return {ix: 0 for ix in self.output if ix not in self.sliced_inds}

        node_extent = self.get_extent(node)

        if node_extent == 1:
            # leaf legs are inputs
            return self.compute_leaf_legs(self.nodeops.node_get_single_el(node))

        try:
            involved = self.get_involved(node)
        except KeyError:
            # this should only happen if directly creating
            # incomplete nodes e.g. not in a bottom up fashion
            involved = legs_union(self.node_to_terms(node))

        return {
            ix: ix_count
            for ix, ix_count in involved.items()
            if ix_count < self.appearances[ix]
        }

    @cached_node_property("involved")
    def get_involved(self: TreeState, node: Any) -> Any:
        """Get all the indices involved in the formation of subgraph ``node``."""
        if self.is_leaf(node):
            return {}
        sub_legs = map(self.get_legs, self.children[node])
        return legs_union(sub_legs)

    @cached_node_property("size")
    def get_size(self: TreeState, node: Any) -> int:
        """Get the tensor size of ``node``."""
        return compute_size_by_dict(self.get_legs(node), self.size_dict)

    @cached_node_property("flops")
    def get_flops(self: TreeState, node: Any) -> int:
        """Get the FLOPs for the pairwise contraction that will create
        ``node``.
        """
        if self.is_leaf(node):
            return 0
        involved = self.get_involved(node)
        return compute_size_by_dict(involved, self.size_dict)

    @cached_node_property("can_dot")
    def get_can_dot(self: TreeState, node: Any) -> bool:
        """Get whether this contraction can be performed as a dot product (i.e.
        with ``tensordot``), or else requires ``einsum``, as it has indices
        that don't appear exactly twice in either the inputs or the output.
        """
        left_child, r = self.children[node]
        sp, sl, sr = map(self.get_legs, (node, left_child, r))
        return set(sp) == set(sl).symmetric_difference(sr)

    @cached_node_property("inds")
    def get_inds(self: TreeState, node: Any) -> Any:
        """Get the indices of this node - an ordered string version of
        ``get_legs`` that starts with ``tree.inputs`` and maintains the order
        they appear in each contraction 'ABC,abc->ABCabc', to match tensordot.
        """
        # NB: self.inputs and self.output contain the full (unsliced) indices
        #     thus we filter even the input legs and output legs

        if self.get_extent(node) in (1, self.N):
            return "".join(self.get_legs(node))

        legs = self.get_legs(node)
        l_inds, r_inds = map(self.get_inds, self.children[node])
        # the filter here takes care of contracted indices
        return "".join(
            unique(filter(legs.__contains__, itertools.chain(l_inds, r_inds)))
        )

    @cached_node_property("tensordot_axes")
    def get_tensordot_axes(self: TreeState, node: Any) -> Any:
        """Get the ``axes`` arg for a tensordot ocontraction that produces
        ``node``. The pairs are sorted in order of appearance on the left
        input.
        """
        l_inds, r_inds = map(self.get_inds, self.children[node])
        l_axes, r_axes = [], []
        for i, ind in enumerate(l_inds):
            j = r_inds.find(ind)
            if j != -1:
                l_axes.append(i)
                r_axes.append(j)
        return tuple(l_axes), tuple(r_axes)

    @cached_node_property("tensordot_perm")
    def get_tensordot_perm(self: TreeState, node: Any) -> Any:
        """Get the permutation required, if any, to bring the tensordot output
        of this nodes contraction into line with ``self.get_inds(node)``.
        """
        l_inds, r_inds = map(self.get_inds, self.children[node])
        # the target output inds
        p_inds = self.get_inds(node)
        # the tensordot output inds
        td_inds = "".join(sorted(p_inds, key=f"{l_inds}{r_inds}".find))
        if td_inds == p_inds:
            return None
        return tuple(map(td_inds.find, p_inds))

    @cached_node_property("einsum_eq")
    def get_einsum_eq(self: TreeState, node: Any) -> Any:
        """Get the einsum string describing the contraction that produces
        ``node``, unlike ``get_inds`` the characters are mapped into [a-zA-Z],
        for compatibility with ``numpy.einsum`` for example.
        """
        left_child, r = self.children[node]
        l_inds, r_inds, p_inds = map(self.get_inds, (left_child, r, node))
        # we need to map any extended unicode characters into ascii
        char_mapping = {
            ord(ix): get_symbol(i)
            for i, ix in enumerate(unique(itertools.chain(l_inds, r_inds)))
        }
        return f"{l_inds},{r_inds}->{p_inds}".translate(char_mapping)

    def is_leaf(self: TreeState, node: Any) -> bool:
        """Check if ``node`` is a leaf node in this tree.

        Parameters
        ----------
        node : node_type
            The node to check.

        Returns
        -------
        is_leaf : bool
        """
        return bool(self.nodeops.is_leaf(node))

    def is_root(self: TreeState, node: Any) -> bool:
        """Check if ``node`` is the root node in this tree.

        Parameters
        ----------
        node : node_type
            The node to check.

        Returns
        -------
        is_root : bool
        """
        return bool(self.nodeops.is_supremum(node, self.N))

    def is_descendant(self: TreeState, node: Any, ancestor: Any) -> Any:
        """Check if ``node`` is a descendant of ``ancestor`` in this tree.

        Parameters
        ----------
        node : node_type
            The node to check.
        ancestor : node_type
            The potential ancestor node.

        Returns
        -------
        is_descendant : bool
        """
        return self.nodeops.node_issubset(node, ancestor)

    def get_peak_size(self: TreeState, node: Any) -> Any:
        """Get the peak size for all but only the contractions required to
        produce ``node``. The value for the root note will be the peak size of
        the entire contraction.

        Parameters
        ----------
        node : node_type
            The node to compute the peak size of.

        Returns
        -------
        peak_size : int
        """
        if self.is_leaf(node):
            # leaf node is input
            return self.get_size(node)

        left_child, r = self.children[node]
        # peak either occured while:
        # 1. we were forming left intermediate
        peakleft = self.get_peak_size(left_child)
        # 2. we were forming right intermediate (whilst holding left)
        peakright = self.get_size(left_child) + self.get_peak_size(r)
        # 3. or we were performing this contraction, including output
        peakthis = self.get_size(left_child) + self.get_size(r) + self.get_size(node)

        return max(peakleft, peakright, peakthis)

    def reorder_for_peak_size(self: TreeState) -> Any:
        """This reorders the depth first traversal of the tree to minimize
        the peak size of the contraction.
        """
        changed = False
        for p, left_child, r in self.traverse():
            sl = self.get_size(left_child)
            pl = self.get_peak_size(left_child)
            sr = self.get_size(r)
            pr = self.get_peak_size(r)
            # peak if hold left while we form right
            plr = max(pl, sl + pr)
            # peak if hold right while we form left
            prl = max(pr, sr + pl)
            if prl < plr:
                self.children[p] = r, left_child
                changed = True
        return changed

    def get_centrality(self: TreeState, node: Any) -> Any:
        try:
            return self.info[node]["centrality"]
        except KeyError:
            self.compute_centralities()
            return self.info[node]["centrality"]

    def total_flops(self: TreeState, dtype: Any = None, log: Any = None) -> Any:
        """Sum the flops contribution from every node in the tree.

        Parameters
        ----------
        dtype : {'float', 'complex', None}, optional
            Scale the answer depending on the assumed data type.
        """
        if self.N == 1 and self.sliced_inds:
            # cotengra 0.8.3 can leave ``_flops == -1`` after slicing a
            # single-leaf tree, then multiplies it by multiplicity. Keep the
            # internal state exact while avoiding the nonsensical result.
            cost: float = self.multiplicity
        elif self._track_flops:
            cost = self.multiplicity * self._flops

        else:
            self._flops = 0
            for node, _, _ in self.traverse():
                self._flops += self.get_flops(node)

            self._track_flops = True
            cost = self.multiplicity * self._flops

        if dtype is None:
            pass
        elif "float" in dtype:
            cost *= 2
        elif "complex" in dtype:
            cost *= 4
        else:
            raise ValueError(f"Unknown dtype {dtype}")

        if log is not None:
            cost = math.log(max(cost, 1), log)

        return cost

    def total_write(self: TreeState) -> Any:
        """Sum the total amount of memory that will be created and operated on."""
        if not self._track_write:
            self._write = 0
            for node, _, _ in self.traverse():
                self._write += self.get_size(node)

            self._track_write = True

        return self.multiplicity * self._write

    def combo_cost(
        self: TreeState,
        factor: Any = DEFAULT_COMBO_FACTOR,
        combine: Any = sum,
        log: Any = None,
    ) -> Any:
        t: float = 0
        for p in self.children:
            f = self.get_flops(p)
            w = self.get_size(p)
            t += combine((f, factor * w))

        t *= self.multiplicity

        if log is not None:
            t = math.log(t, log)

        return t

    total_cost = combo_cost

    def max_size(self: TreeState, log: Any = None) -> Any:
        """The size of the largest intermediate tensor."""
        if self.N == 1:
            return self.get_size(self.root)

        if not self._track_size:
            self._sizes = MaxCounter()
            for node, _, _ in self.traverse():
                self._sizes.add(self.get_size(node))
            self._track_size = True

        size = self._sizes.max()

        if log is not None:
            size = math.log(size, log)

        return size

    def max_contraction_size(self: TreeState, log: Any = None) -> Any:
        """The maximum size of a single contraction in the tree. This includes
        the size of the two input tensors and the output tensor, and can be a
        more practical measure of the peak memory required.

        Parameters
        ----------
        log : float, optional
            If provided, return the log of the size to this base.

        Returns
        -------
        size : int or float
            The maximum size of a single contraction in the tree, or its log.
        """
        peak: float = max(
            self.get_size(p) + self.get_size(left_child) + self.get_size(r)
            for p, (left_child, r) in self.children.items()
        )

        if log is not None:
            peak = math.log(peak, log)

        return peak

    def peak_size(self: TreeState, order: Any = None, log: Any = None) -> Any:
        """Get the peak concurrent size of tensors needed - this depends on the
        traversal order, i.e. the exact contraction path, not just the
        contraction tree.
        """
        tot_size = sum(self.get_size(node) for node in self.gen_leaves())
        peak: float = tot_size
        for p, left_child, r in self.traverse(order=order):
            tot_size += self.get_size(p)
            # measure peak assuming we need both inputs and output
            peak = max(peak, tot_size)
            tot_size -= self.get_size(left_child)
            tot_size -= self.get_size(r)

        if log is not None:
            peak = math.log(peak, log)

        return peak

    def contract_stats(self: TreeState, force: bool = False) -> TreeStats:
        """Simulteneously compute the total flops, write and size of the
        contraction tree. This is more efficient than calling each of the
        individual methods separately. Once computed, each quantity is then
        automatically tracked.

        Returns
        -------
        stats : TreeStats
            The total flops, write and size.
        """
        if force or not (self._track_flops and self._track_write and self._track_size):
            self._flops = self._write = 0
            self._sizes = MaxCounter()

            for node, _, _ in self.traverse():
                self._flops += self.get_flops(node)
                node_size = self.get_size(node)
                self._write += node_size
                self._sizes.add(node_size)

            self._track_flops = self._track_write = self._track_size = True

        return TreeStats(
            flops=max(self.multiplicity * self._flops, 1),
            write=max(self.multiplicity * self._write, 1),
            size=max(self._sizes.max(), 1),
        )

    def internal_nodes(self: TreeState) -> Any:
        """Return internal nodes with the root first and intermediates sorted."""
        return (self.root,) + tuple(
            sorted(node for node in self.children if node != self.root)
        )

    def contraction_cost_rows(self: TreeState) -> Any:
        """Return records consumed by :class:`ContractionCosts`."""
        return [
            (
                set(self.get_involved(node)),
                set(self.get_legs(node)),
                self.get_size(node),
                self.get_flops(node),
            )
            for node in self.info
            if not self.is_leaf(node)
        ]

    def arithmetic_intensity(self: TreeState) -> Any:
        """The ratio of total flops to total write - the higher the better for
        extracting good computational performance.
        """
        return self.total_flops(dtype=None) / self.total_write()

    def contraction_scaling(self: TreeState) -> Any:
        """This is computed simply as the maximum number of indices involved
        in any single contraction, which will match the scaling assuming that
        all dimensions are equal.
        """
        return max(len(self.get_involved(node)) for node in self.info)

    def contraction_cost(self: TreeState, log: Any = None) -> Any:
        """Get the total number of scalar operations ~ time complexity."""
        return self.total_flops(dtype=None, log=log)

    def naive_cost(self: TreeState, log: Any = None) -> Any:
        """Get the naive cost of performing this contraction as a single
        einsum summation, without any intermediate contractions. This is given
        the as product of the size of all indices.

        Parameters
        ----------
        log : float, optional
            If provided, return log of the cost to this base.
        """
        if log is None:
            return prod(self.size_dict[ix] for ix in self.appearances)
        return sum(math.log(self.size_dict[ix], log) for ix in self.appearances)

    def speedup(self: TreeState, log: Any = None) -> Any:
        """Speedup compared to naive summation.

        Parameters
        ----------
        log : float, optional
            If provided, return log of the speedup to this base.
        """
        if log is None:
            return self.naive_cost() / self.contraction_cost()
        logc = self.contraction_cost(log=log)
        logn = self.naive_cost(log=log)
        return logn - logc

    def contraction_width(self: TreeState, log: Any = 2) -> Any:
        """Get log2 of the size of the largest tensor."""
        return self.max_size(log=log)

    def _update_tracked(self: TreeState, node: Any) -> None:
        if self._track_flops:
            self._flops += self.get_flops(node)
        if self._track_write:
            self._write += self.get_size(node)
        if self._track_size:
            self._sizes.add(self.get_size(node))
