"""Contraction-tree planning core compatible with cotengra 0.8.3.

Derived from ``cotengra/core.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: separate construction, node accounting, path ordering and
refinement into native planning modules.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from ..tree_execution import TreeExecution
from .compressed import CompressionStats
from .cost import DEFAULT_COMBO_FACTOR, get_score_fn
from .forest import ForestRefinement
from .nodeops import get_nodeops
from .tree_meta import (
    SliceInfo as SliceInfo,
)
from .tree_meta import (
    TreeStats as TreeStats,
)
from .tree_meta import (
    cached_node_property as cached_node_property,
)
from .tree_meta import (
    get_slice_strides as get_slice_strides,
)
from .tree_meta import (
    get_with_default as get_with_default,
)
from .tree_meta import (
    legs_union as legs_union,
)
from .tree_meta import (
    legs_without as legs_without,
)
from .tree_nodes import TreeNodes
from .tree_order import TreeOrder
from .tree_refine import TreeRefinement
from .utils import (
    MaxCounter,
    inputs_output_to_eq,
    oset,
    prod,
)
from .visualization.plot import (
    plot_contractions,
    plot_contractions_alt,
    plot_tree_circuit,
    plot_tree_flat,
    plot_tree_ring,
    plot_tree_rubberband,
    plot_tree_span,
    plot_tree_tent,
)

_Tree = TypeVar("_Tree", bound="ContractionTree")


class ContractionTree(
    TreeExecution,
    TreeNodes,
    TreeOrder,
    TreeRefinement,
    CompressionStats,
    ForestRefinement,
):
    """Binary tree representing a tensor network contraction.

    Parameters
    ----------
    inputs : sequence of str
        The list of input tensor's indices.
    output : str
        The output indices.
    size_dict : dict[str, int]
        The size of each index.
    track_childless : bool, optional
        Whether to dynamically keep track of which nodes are childless. Useful
        if you are 'divisively' building the tree.
    track_flops : bool, optional
        Whether to dynamically keep track of the total number of flops. If
        ``False`` You can still compute this once the tree is complete.
    track_write : bool, optional
        Whether to dynamically keep track of the total number of elements
        written. If ``False`` You can still compute this once the tree is
        complete.
    track_size : bool, optional
        Whether to dynamically keep track of the largest tensor so far. If
        ``False`` You can still compute this once the tree is complete.
    objective : str or Objective, optional
        An default objective function to use for further optimization and
        scoring, for example reconfiguring or computing the combo cost. If not
        supplied the default is to create a flops objective when needed.

    Attributes
    ----------
    children : dict[node, tuple[node]]
        Mapping of each node to two children.
    info : dict[node, dict]
        Information about the tree nodes. The key is the set of inputs (a
        set of inputs indices) the node contains. Or in other words, the
        subgraph of the node. The value is a dictionary to cache information
        about effective 'leg' indices, size, flops of formation etc.
    """

    plot_contractions = plot_contractions
    plot_contractions_alt = plot_contractions_alt
    plot_ring = plot_tree_ring
    plot_tent = plot_tree_tent
    plot_span = plot_tree_span
    plot_flat = plot_tree_flat
    plot_circuit = plot_tree_circuit
    plot_rubberband = plot_tree_rubberband

    def plot_hypergraph(self, **kwargs: Any) -> Any:
        return self.get_hypergraph(accel=False).plot(**kwargs)

    def __init__(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        track_childless: bool = False,
        track_flops: bool = False,
        track_write: bool = False,
        track_size: bool = False,
        objective: Any = None,
        nodeops: Any = "auto",
    ) -> None:
        self.inputs = inputs
        self.output = output

        if isinstance(self.inputs[0], set) or isinstance(self.output, set):
            warnings.warn(
                "The inputs or output of this tree are not ordered."
                "Costs will be accurate but actually contracting requires "
                "ordered indices corresponding to array axes."
            )

        if not isinstance(next(iter(size_dict.values()), 1), int):
            # make sure we are working with python integers to avoid overflow
            # comparison errors with inf etc.
            self.size_dict = {k: int(v) for k, v in size_dict.items()}
        else:
            self.size_dict = size_dict

        self.N = len(self.inputs)

        # the index representation for each input is an ordered mapping of
        # each index to the number of times it has appeared on children. By
        # also tracking the total number of appearances one can efficiently
        # and locally compute which indices should be kept or contracted
        self.appearances: dict[Any, int] = {}
        for term in self.inputs:
            for ix in term:
                self.appearances[ix] = self.appearances.get(ix, 0) + 1
        # adding output appearances ensures these are never contracted away,
        # N.B. if after this step every appearance count is exactly 2,
        # then there are no 'hyper' indices in the contraction
        for ix in self.output:
            self.appearances[ix] = self.appearances.get(ix, 0) + 1

        # this stores potentialy preprocessing steps that are not part of the
        # main contraction tree, but assumed to have been applied, for example
        # tracing or summing over indices that appear only once
        self.preprocessing: dict[Any, Any] = {}

        # mapping of parents to children - the core binary tree object
        self.children: dict[Any, tuple[Any, ...]] = {}

        # information about all the nodes
        self.nodeops = get_nodeops(nodeops, self.N)
        self.info: dict[Any, dict[str, Any]] = {}

        # add constant nodes: the leaves
        for leaf in self.gen_leaves():
            self._add_node(leaf, extent=1)  # leaf extent is always 1

        # and the root or top node
        self.root = self.nodeops.node_supremum(self.N)
        self._add_node(self.root, extent=self.N)  # root extent is always N

        if self.N == 1:
            # trivial 'contraction', single input maps directly to output,
            self.children[self.root] = (leaf,)

        # whether to keep track of dangling nodes/subgraphs
        self.track_childless = track_childless
        if self.track_childless:
            # the set of dangling nodes
            self.childless = oset([self.root])

        # running largest_intermediate and total flops
        self._track_flops = track_flops
        if track_flops:
            self._flops = 0

        self._track_write = track_write
        if track_write:
            self._write = 0

        self._track_size = track_size
        if track_size:
            self._sizes = MaxCounter()

        # container for caching subtree reconfiguration condidates
        self.already_optimized: dict[Any, Any] = {}

        # info relating to slicing (base constructor is always unsliced)
        self.multiplicity = 1
        self.sliced_inds: dict[Any, SliceInfo] = {}
        self.sliced_inputs: frozenset[int] = frozenset()

        # cache for compiled contraction cores
        self.contraction_cores: dict[Any, Any] = {}

        # a default objective function useful for
        # further optimization and scoring
        self._default_objective = objective

    def set_state_from(self, other: Any) -> None:
        """Set the internal state of this tree to that of ``other``."""
        # immutable or never mutated properties
        for attr in (
            "appearances",
            "inputs",
            "multiplicity",
            "N",
            "output",
            "root",
            "size_dict",
            "sliced_inputs",
            "_default_objective",
        ):
            setattr(self, attr, getattr(other, attr))

        # mutable properties
        for attr in (
            "children",
            "contraction_cores",
            "nodeops",
            "sliced_inds",
            "preprocessing",
        ):
            setattr(self, attr, getattr(other, attr).copy())

        # dicts of mutable
        for attr in ("info", "already_optimized"):
            setattr(
                self,
                attr,
                {k: v.copy() for k, v in getattr(other, attr).items()},
            )

        self.track_childless = other.track_childless
        if other.track_childless:
            self.childless = other.childless.copy()

        self._track_flops = other._track_flops
        if other._track_flops:
            self._flops = other._flops

        self._track_write = other._track_write
        if other._track_write:
            self._write = other._write

        self._track_size = other._track_size
        if other._track_size:
            self._sizes = other._sizes.copy()

    def copy(self) -> ContractionTree:
        """Create a copy of this ``ContractionTree``."""
        tree = object.__new__(self.__class__)
        tree.set_state_from(self)
        return tree

    def set_default_objective(self, objective: Any) -> None:
        """Set the objective function for this tree."""
        self._default_objective = get_score_fn(objective)

    def get_default_objective(self) -> Any:
        """Get the objective function for this tree."""
        if self._default_objective is None:
            self._default_objective = get_score_fn("flops")
        return self._default_objective

    def get_default_combo_factor(self) -> Any:
        """Get the default combo factor for this tree."""
        objective = self.get_default_objective()
        try:
            return objective.factor
        except AttributeError:
            return DEFAULT_COMBO_FACTOR

    def get_score(self, objective: Any = None) -> Any:
        """Score this tree using the default objective function."""
        if objective is None:
            objective = self.get_default_objective()

        objective = get_score_fn(objective)

        return objective({"tree": self})

    @property
    def nslices(self) -> int:
        """Simple alias for how many independent contractions this tree
        represents overall.
        """
        return self.multiplicity

    @property
    def nchunks(self) -> int:
        """The number of 'chunks' - determined by the number of sliced output
        indices.
        """
        return int(prod(si.size for si in self.sliced_inds.values() if not si.inner))

    def input_to_node(self, i: Any) -> Any:
        """Create a node from a single input index, i.e. the subgraph that
        only contains the input tensor ``i``.

        Parameters
        ----------
        i : int
            The input index.

        Returns
        -------
        node : node_type
        """
        return self.nodeops.node_from_single(i)

    def node_to_input(self, node: Any) -> Any:
        """Assuming ``node`` has one element, i.e. is a leaf, return the
        corresponding input index.

        Parameters
        ----------
        node : node_type
            The node to convert.

        Returns
        -------
        i : int
        """
        return self.nodeops.node_get_single_el(node)

    def node_to_terms(self, node: Any) -> Any:
        """Turn a node into the corresponding terms a sequence of leaf legs,
        corresponding to input indices.
        """
        return (self.get_legs(self.input_to_node(i)) for i in self.get_subgraph(node))

    def gen_leaves(self) -> Iterator[Any]:
        """Generate the nodes representing leaves of the contraction tree, i.e.
        of size 1 each corresponding to a single input tensor.
        """
        return map(self.input_to_node, range(self.N))

    def get_incomplete_nodes(self) -> Any:
        """Get the set of current nodes that have no children and the set of
        nodes that have no parents. These are the 'childless' and 'parentless'
        nodes respectively, that need to be contracted to complete the tree.
        The parentless nodes are grouped into the childless nodes that contain
        them as subgraphs.

        Returns
        -------
        groups : dict[node_type, list[node_type]]
            A mapping of childless nodes to the list of parentless nodes are
            beneath them.

        See Also
        --------
        autocomplete
        """
        childless = dict.fromkeys(
            node
            for node in self.info
            # start wth all but leaves
            if not self.is_leaf(node)
        )
        parentless = dict.fromkeys(
            node
            for node in self.info
            # start with all but root
            if not self.is_root(node)
        )
        for p, (left_child, r) in self.children.items():
            parentless.pop(left_child)
            parentless.pop(r)
            childless.pop(p)

        groups: dict[Any, list[Any]] = {node: [] for node in childless}
        for node in parentless:
            # get the smallest node that contains this node
            ancestor = min(
                (
                    possible_parent
                    for possible_parent in childless
                    if set(self.get_subgraph(node)).issubset(
                        self.get_subgraph(possible_parent)
                    )
                    # XXX: for non-ssa node types could do:
                    # if self.is_descendant(node, possible_parent)
                ),
                key=self.get_extent,
            )
            groups[ancestor].append(node)

        return groups

    def autocomplete(self, **contract_opts: Any) -> Any:
        """Contract all remaining node groups (as computed by
        ``tree.get_incomplete_nodes``) in the tree to complete it.

        Parameters
        ----------
        contract_opts
            Options to pass to ``tree.contract_nodes``.

        See Also
        --------
        get_incomplete_nodes, contract_nodes
        """
        groups = self.get_incomplete_nodes()
        for grandparent, parentless_subnodes in groups.items():
            self.contract_nodes(
                parentless_subnodes, grandparent=grandparent, **contract_opts
            )

    @classmethod
    def from_path(
        cls: type[_Tree],
        inputs: Any,
        output: Any,
        size_dict: Any,
        *,
        path: Any = None,
        ssa_path: Any = None,
        edge_path: Any = None,
        optimize: Any = "auto",
        autocomplete: Any = "auto",
        check: bool = False,
        **kwargs: Any,
    ) -> _Tree:
        """Create a (completed) ``ContractionTree`` from the usual inputs plus
        a standard contraction path or 'ssa_path' - you need to supply one.

        Parameters
        ----------
        inputs : Sequence[Sequence[str]]
            The input indices of each tensor, as single unicode characters.
        output : Sequence[str]
            The output indices.
        size_dict : dict[str, int]
            The size of each index.
        path : Sequence[Sequence[int]], optional
            The contraction path, a sequence of pairs of tensor ids to
            contract. The ids are linear indices into the list of temporary
            tensors, which are recycled as each contraction pops a pair and
            appends the result. One of ``path``, ``ssa_path`` or ``edge_path``
            must be supplied.
        ssa_path : Sequence[Sequence[int]], optional
            The contraction path, a sequence of pairs of indices to contract.
            The indices are single use, as if the result of each contraction is
            appended to the end of the list of temporary tensors without
            popping. One of ``path``, ``ssa_path`` or ``edge_path`` must be
            supplied.
        edge_path : Sequence[str], optional
            The contraction path, a sequence of indices to contract in order.
            One of ``path``, ``ssa_path`` or ``edge_path`` must be supplied.
        optimize : str, optional
            If a contraction within the path contains 3 or more tensors, how to
            optimize this subcontraction into a binary tree.
        autocomplete : "auto" or bool, optional
            Whether to automatically complete the path, i.e. contract all
            remaining nodes. If "auto" then a warning is issued if the path is
            not complete.
        check : bool, optional
            Whether to perform some basic checks while creating the contraction
            nodes.

        Returns
        -------
        ContractionTree
        """
        if (path is None) + (ssa_path is None) + (edge_path is None) != 2:
            raise ValueError(
                "Exactly one of ``path`` or ``ssa_path`` must be supplied."
            )

        contract_opts = {"optimize": optimize, "check": check}

        if edge_path is not None:
            from .greedy import edge_path_to_ssa

            ssa_path = edge_path_to_ssa(edge_path, inputs)

        if ssa_path is not None:
            path = ssa_path

        tree = cls(inputs, output, size_dict, **kwargs)

        if ssa_path is not None:
            # ssa path ('single static assignment' ids)
            ssa_nodes = dict(enumerate(tree.gen_leaves()))
            ssa = len(ssa_nodes)
            for p in path:
                merge = [ssa_nodes.pop(i) for i in p]
                ssa_nodes[ssa] = tree.contract_nodes(merge, **contract_opts)
                ssa += 1
            nodes = list(ssa_nodes.values())
        else:
            # regular path ('recycled' ids)
            nodes = list(tree.gen_leaves())
            for p in path:
                merge = [nodes.pop(i) for i in sorted(p, reverse=True)]
                nodes.append(tree.contract_nodes(merge, **contract_opts))

        if len(nodes) > 1 and autocomplete:
            if autocomplete == "auto":
                # warn that we are completing
                warnings.warn(
                    "Path was not complete - contracting all remaining. "
                    "You can silence this warning with `autocomplete=True`."
                    "Or produce an incomplete tree with `autocomplete=False`."
                )

            tree.contract_nodes(nodes, grandparent=tree.root, **contract_opts)

        return tree

    @classmethod
    def from_ssa_path(
        cls,
        inputs: Any,
        output: Any,
        size_dict: Any,
        ssa_path: Any,
        **kwargs: Any,
    ) -> ContractionTree:
        """Create a tree from a single-static-assignment contraction path."""
        return cls.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=ssa_path,
            **kwargs,
        )

    @classmethod
    def from_info(cls, info: Any, **kwargs: Any) -> ContractionTree:
        """Create a ``ContractionTree`` from an ``opt_einsum.PathInfo`` object."""
        return cls.from_path(
            inputs=info.input_subscripts.split(","),
            output=info.output_subscript,
            size_dict=info.size_dict,
            path=info.path,
            **kwargs,
        )

    @classmethod
    def from_eq(cls, eq: Any, size_dict: Any, **kwargs: Any) -> ContractionTree:
        """Create a empty ``ContractionTree`` directly from an equation and set
        of shapes.

        Parameters
        ----------
        eq : str
            The einsum string equation.
        size_dict : dict[str, int]
            The size of each index.
        """
        lhs, output = eq.split("->")
        inputs = lhs.split(",")
        return cls(inputs, output, size_dict, **kwargs)

    def _slice_strides(self) -> list[int]:
        return get_slice_strides(self.sliced_inds)

    def get_eq(self) -> str:
        """Get the einsum equation corresponding to this tree. Note that this
        is the total (or original) equation, so includes indices which have
        been sliced.

        Returns
        -------
        eq : str
        """
        return inputs_output_to_eq(self.inputs, self.output)

    def get_shapes(self) -> Any:
        """Get the shapes of the input tensors corresponding to this tree.

        Returns
        -------
        shapes : tuple[tuple[int]]
        """
        return tuple(tuple(self.size_dict[ix] for ix in term) for term in self.inputs)

    def get_inputs_sliced(self) -> Any:
        """Get the input indices corresponding to a single slice of this tree,
        i.e. with sliced indices removed.

        Returns
        -------
        inputs : tuple[tuple[str]]
        """
        return tuple(
            tuple(ix for ix in term if ix not in self.sliced_inds)
            for term in self.inputs
        )

    def get_output_sliced(self) -> Any:
        """Get the output indices corresponding to a single slice of this tree,
        i.e. with sliced indices removed.

        Returns
        -------
        output : tuple[str]
        """
        return tuple(ix for ix in self.output if ix not in self.sliced_inds)

    def get_eq_sliced(self) -> str:
        """Get the einsum equation corresponding to a single slice of this
        tree, i.e. with sliced indices removed.

        Returns
        -------
        eq : str
        """
        return inputs_output_to_eq(self.get_inputs_sliced(), self.get_output_sliced())

    def get_shapes_sliced(self) -> Any:
        """Get the shapes of the input tensors corresponding to a single slice
        of this tree, i.e. with sliced indices removed.

        Returns
        -------
        shapes : tuple[tuple[int]]
        """
        return tuple(
            tuple(self.size_dict[ix] for ix in term if ix not in self.sliced_inds)
            for term in self.inputs
        )

    @classmethod
    def from_edge_path(
        cls,
        edge_path: Any,
        inputs: Any,
        output: Any,
        size_dict: Any,
        optimize: Any = "auto",
        autocomplete: Any = "auto",
        check: bool = False,
        **kwargs: Any,
    ) -> ContractionTree:
        """Create a ``ContractionTree`` from an edge elimination ordering."""
        warnings.warn(
            "ContractionTree.from_edge_path(edge_path, ...) is deprecated. Use"
            " ContractionTree.from_path(edge_path=edge_path, ...) instead."
        )
        return cls.from_path(
            inputs,
            output,
            size_dict,
            edge_path=edge_path,
            optimize=optimize,
            autocomplete=autocomplete,
            check=check,
            **kwargs,
        )

    def contract_nodes_pair(
        self,
        x: Any,
        y: Any,
        legs: Any = None,
        cost: Any = None,
        size: Any = None,
        parent: Any = None,
        check: bool = False,
    ) -> Any:
        """Contract node ``x`` with node ``y`` in the tree to create a new
        parent node, which is returned.

        Parameters
        ----------
        x : node_type
            The first node to contract.
        y : node_type
            The second node to contract.
        legs : dict[str, int], optional
            The effective 'legs' of the new node if already known. If not
            given, this is computed from the inputs of ``x`` and ``y``.
        cost : int, optional
            The cost of the contraction if already known. If not given, this is
            computed from the inputs of ``x`` and ``y``.
        size : int, optional
            The size of the new node if already known. If not given, this is
            computed from the inputs of ``x`` and ``y``.
        check : bool, optional
            Whether to check the inputs are valid.

        Returns
        -------
        parent : node_type
            The new parent node of ``x`` and ``y``.
        """
        self._add_node(x, check=check)
        self._add_node(y, check=check)
        nx, ny = self.get_extent(x), self.get_extent(y)

        if parent is None:
            if nx + ny == self.N:
                parent = self.root
            else:
                parent = self.nodeops.new_node_for_union([x, y])
        self._add_node(parent, check=check)

        # enforce left ordering of 'heaviest' subtrees
        if nx == ny:
            # deterministically break ties
            sortx = self.nodeops.node_tie_breaker(x)
            sorty = self.nodeops.node_tie_breaker(y)
        else:
            sortx = nx
            sorty = ny

        if sortx > sorty:
            lr = (x, y)
        else:
            lr = (y, x)

        self.children[parent] = lr

        if self.track_childless:
            self.childless.discard(parent)
            if x not in self.children and nx > 1:
                self.childless.add(x)
            if y not in self.children and ny > 1:
                self.childless.add(y)

        # pre-computed information
        if legs is not None:
            self.info[parent]["legs"] = legs
        if cost is not None:
            self.info[parent]["flops"] = cost
        if size is not None:
            self.info[parent]["size"] = size

        self._update_tracked(parent)

        return parent

    def contract_nodes(
        self,
        nodes: Any,
        optimize: Any = "auto",
        grandparent: Any = None,
        check: bool = False,
        extra_opts: Any = None,
    ) -> Any:
        """Contract an arbitrary number of ``nodes`` in the tree to build up a
        subtree. The root of this subtree (a new intermediate) is returned.
        """
        # possibly convert from subgraph spec to node types
        nodes = tuple(self._add_node(node, check=check) for node in nodes)

        if len(nodes) == 1:
            return nodes[0]

        if len(nodes) == 2:
            return self.contract_nodes_pair(
                nodes[0], nodes[1], parent=grandparent, check=check
            )

        from .reconfigure import find_path

        # create the bottom and top nodes
        if grandparent is None:
            if sum(map(self.get_extent, nodes)) == self.N:
                # don't generate new node if root
                grandparent = self.root
            else:
                # assume we can generate new node
                grandparent = self.nodeops.new_node_for_union(nodes)

        self._add_node(grandparent, check=check)

        # if more than two nodes need to find the path to fill in between
        #         \
        #         GN             <- 'grandparent'
        #        /  \
        #      ?????????
        #    ?????????????       <- to be filled with 'temp nodes'
        #   /  \    /   / \
        #  N0  N1  N2  N3  N4    <- ``nodes``, or, subgraphs
        #  /    \  /   /    \
        legs_inputs = tuple(map(self.get_legs, nodes))
        path_inputs = tuple(map(tuple, legs_inputs))

        try:
            # output legs of the grandparent (after slicing)
            # we dont' use get_legs since we can do the shortcut below
            grand_legs = self.info[grandparent]["legs"]
        except KeyError:
            # compute legs directly from children
            if grandparent == self.root:
                # special case, need output ordering and sliced indices
                grand_legs = self.get_legs(grandparent)
            else:
                involved = legs_union(legs_inputs)
                grand_legs = {
                    ix: ix_count
                    for ix, ix_count in involved.items()
                    if ix_count < self.appearances[ix]
                }
                self.info[grandparent]["legs"] = grand_legs

        path_output = tuple(grand_legs)

        resolve: Callable[..., Any] = find_path
        path = resolve(
            path_inputs,
            path_output,
            self.size_dict,
            optimize=optimize,
            **(extra_opts or {}),
        )

        # now we have path create the nodes in between
        temp_nodes = list(nodes)
        for p in path[:-1]:
            to_contract = [temp_nodes.pop(i) for i in sorted(p, reverse=True)]
            temp_nodes.append(self.contract_nodes(to_contract, check=check))

        # want to explicitly specify the grandparent node:
        #     so do the final pairwise contraction separately
        self.contract_nodes(temp_nodes, grandparent=grandparent, check=check)

        return grandparent

    def is_complete(self) -> bool:
        """Check every node has two children, unless it is a leaf."""
        if self.N == 1:
            return True

        too_many_nodes = len(self.info) > 2 * self.N - 1
        too_many_branches = len(self.children) > self.N - 1

        if too_many_nodes or too_many_branches:
            raise ValueError("Contraction tree seems to be over complete!")

        queue = [self.root]
        while queue:
            node = queue.pop()
            if self.is_leaf(node):
                continue
            try:
                queue.extend(self.children[node])
            except KeyError:
                return False

        return True

    def get_default_order(self) -> Any:
        return "dfs"

    def _traverse_dfs(self) -> Any:
        """Traverse the tree in a depth first, non-recursive, order."""
        ready = set(self.gen_leaves())
        queue = [self.root]

        while queue:
            node = queue[-1]
            left_child, r = self.children[node]

            # both node's children are ready -> we can yield this contraction
            if (left_child in ready) and (r in ready):
                ready.add(queue.pop())
                yield node, left_child, r
                continue

            if r not in ready:
                queue.append(r)
            if left_child not in ready:
                queue.append(left_child)

    def _traverse_ordered(self, order: Any) -> Any:
        """Traverse the tree in the order that minimizes ``order(node)``, but
        still constrained to produce children before parents.
        """
        from bisect import bisect

        if order == "surface_order":
            order = self.surface_order

        seen: set[Any] = set()
        queue = [self.root]
        scores = [order(self.root)]

        while len(seen) != len(self.children):
            i = 0
            while i < len(queue):
                node = queue[i]
                if node not in seen:
                    for child in self.children[node]:
                        if self.get_extent(child) > 1:
                            # insert child into queue by score + before parent
                            score = order(child)
                            ci = bisect(scores[:i], score)
                            scores.insert(ci, score)
                            queue.insert(ci, child)
                            # parent moves extra place to right
                            i += 1
                    seen.add(node)
                i += 1

        for node in queue:
            yield (node, *self.children[node])

    def traverse(self, order: Any = None) -> Iterator[tuple[Any, Any, Any]]:
        """Generate, in order, all the node merges in this tree. Non-recursive!
        This ensures children are always visited before their parent.

        Parameters
        ----------
        order : None, "dfs", or callable, optional
            How to order the contractions within the tree. If a callable is
            given (which should take a node as its argument), try to contract
            nodes that minimize this function first.

        Returns
        -------
        generator[tuple[node]]
            The bottom up ordered sequence of tree merges, each a
            tuple of ``(parent, left_child, right_child)``.

        See Also
        --------
        descend
        """
        if self.N == 1:
            return

        if order is None:
            order = self.get_default_order()

        if order == "dfs":
            yield from self._traverse_dfs()
        else:
            yield from self._traverse_ordered(order=order)

    def descend(self, mode: Any = "dfs") -> Iterator[tuple[Any, Any, Any]]:
        """Generate, from root to leaves, all the node merges in this tree.
        Non-recursive! This ensures parents are visited before their children.

        Parameters
        ----------
        mode : {'dfs', bfs}, optional
            How expand from a parent.

        Returns
        -------
        generator[tuple[node]
            The top down ordered sequence of tree merges, each a
            tuple of ``(parent, left_child, right_child)``.

        See Also
        --------
        traverse
        """
        queue = [self.root]
        while queue:
            if mode == "dfs":
                parent = queue.pop(-1)
            elif mode == "bfs":
                parent = queue.pop(0)
            left_child, r = self.children[parent]
            yield parent, left_child, r
            if self.get_extent(left_child) > 1:
                queue.append(left_child)
            if self.get_extent(r) > 1:
                queue.append(r)
