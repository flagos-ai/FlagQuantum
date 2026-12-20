"""Contraction-tree planning core compatible with cotengra 0.8.3.

Derived from ``cotengra/core.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: execution, plotting and parallel code
has been removed; the pure-Python planning, slicing, and subtree
reconfiguration surface has been retained and adapted to FlagQuantum.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import collections
import functools
import itertools
import math
import warnings
from dataclasses import dataclass

from .compressed import CompressionStats
from .cost import DEFAULT_COMBO_FACTOR, get_score_fn
from .nodeops import get_nodeops
from .utils import (
    MaxCounter,
    compute_size_by_dict,
    deprecated,
    get_rng,
    get_symbol,
    inputs_output_to_eq,
    oset,
    prod,
    unique,
)


@dataclass(frozen=True)
class TreeStats:
    flops: int
    write: int
    size: int


def cached_node_property(name):
    """Decorator for caching information about nodes."""

    def wrapper(meth):
        @functools.wraps(meth)
        def getter(self, node):
            try:
                return self.info[node][name]
            except KeyError:
                self.info[node][name] = value = meth(self, node)
                return value

        return getter

    return wrapper


def legs_union(legs_seq):
    """Combine a sequence of legs into a single set of legs, summing their
    appearances.
    """
    new_legs, *rem_legs = legs_seq
    new_legs = new_legs.copy()
    for legs in rem_legs:
        for ix, ix_count in legs.items():
            new_legs[ix] = new_legs.get(ix, 0) + ix_count
    return new_legs


def legs_without(legs, ind):
    """Discard ``ind`` from legs to create a new set of legs."""
    new_legs = legs.copy()
    new_legs.pop(ind, None)
    return new_legs


def get_with_default(k, obj, default):
    return obj.get(k, default)


@dataclass(order=True, frozen=True)
class SliceInfo:
    inner: bool
    ind: str
    size: int
    project: int | None

    @property
    def sliced_range(self):
        if self.project is None:
            return range(self.size)
        return [self.project]


def get_slice_strides(sliced_inds):
    """Compute the 'strides' given the (ordered) dictionary of sliced indices."""
    slice_infos = list(sliced_inds.values())
    nsliced = len(slice_infos)
    strides = [1] * nsliced
    # backwards cumulative product
    for i in range(nsliced - 2, -1, -1):
        strides[i] = strides[i + 1] * slice_infos[i + 1].size
    return strides


class ContractionTree(CompressionStats):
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

    def __init__(
        self,
        inputs,
        output,
        size_dict,
        track_childless=False,
        track_flops=False,
        track_write=False,
        track_size=False,
        objective=None,
        nodeops="auto",
    ):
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
        self.appearances = {}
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
        self.preprocessing = {}

        # mapping of parents to children - the core binary tree object
        self.children = {}

        # information about all the nodes
        self.nodeops = get_nodeops(nodeops, self.N)
        self.info = {}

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
        self.already_optimized = {}

        # info relating to slicing (base constructor is always unsliced)
        self.multiplicity = 1
        self.sliced_inds = {}
        self.sliced_inputs = frozenset()

        # cache for compiled contraction cores
        self.contraction_cores = {}

        # a default objective function useful for
        # further optimization and scoring
        self._default_objective = objective

    def set_state_from(self, other):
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

    def copy(self):
        """Create a copy of this ``ContractionTree``."""
        tree = object.__new__(self.__class__)
        tree.set_state_from(self)
        return tree

    def set_default_objective(self, objective):
        """Set the objective function for this tree."""
        self._default_objective = get_score_fn(objective)

    def get_default_objective(self):
        """Get the objective function for this tree."""
        if self._default_objective is None:
            self._default_objective = get_score_fn("flops")
        return self._default_objective

    def get_default_combo_factor(self):
        """Get the default combo factor for this tree."""
        objective = self.get_default_objective()
        try:
            return objective.factor
        except AttributeError:
            return DEFAULT_COMBO_FACTOR

    def get_score(self, objective=None):
        """Score this tree using the default objective function."""
        if objective is None:
            objective = self.get_default_objective()

        objective = get_score_fn(objective)

        return objective({"tree": self})

    @property
    def nslices(self):
        """Simple alias for how many independent contractions this tree
        represents overall.
        """
        return self.multiplicity

    @property
    def nchunks(self):
        """The number of 'chunks' - determined by the number of sliced output
        indices.
        """
        return prod(si.size for si in self.sliced_inds.values() if not si.inner)

    def input_to_node(self, i):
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

    def node_to_input(self, node):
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

    def node_to_terms(self, node):
        """Turn a node into the corresponding terms a sequence of leaf legs,
        corresponding to input indices.
        """
        return (self.get_legs(self.input_to_node(i)) for i in self.get_subgraph(node))

    def gen_leaves(self):
        """Generate the nodes representing leaves of the contraction tree, i.e.
        of size 1 each corresponding to a single input tensor.
        """
        return map(self.input_to_node, range(self.N))

    def get_incomplete_nodes(self):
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

        groups = {node: [] for node in childless}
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

    def autocomplete(self, **contract_opts):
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
        cls,
        inputs,
        output,
        size_dict,
        *,
        path=None,
        ssa_path=None,
        edge_path=None,
        optimize="auto",
        autocomplete="auto",
        check=False,
        **kwargs,
    ):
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
            nodes = dict(enumerate(tree.gen_leaves()))
            ssa = len(nodes)
            for p in path:
                merge = [nodes.pop(i) for i in p]
                nodes[ssa] = tree.contract_nodes(merge, **contract_opts)
                ssa += 1
            nodes = nodes.values()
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
        inputs,
        output,
        size_dict,
        ssa_path,
        **kwargs,
    ):
        """Create a tree from a single-static-assignment contraction path."""
        return cls.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=ssa_path,
            **kwargs,
        )

    @classmethod
    def from_info(cls, info, **kwargs):
        """Create a ``ContractionTree`` from an ``opt_einsum.PathInfo`` object."""
        return cls.from_path(
            inputs=info.input_subscripts.split(","),
            output=info.output_subscript,
            size_dict=info.size_dict,
            path=info.path,
            **kwargs,
        )

    @classmethod
    def from_eq(cls, eq, size_dict, **kwargs):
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

    def get_eq(self):
        """Get the einsum equation corresponding to this tree. Note that this
        is the total (or original) equation, so includes indices which have
        been sliced.

        Returns
        -------
        eq : str
        """
        return inputs_output_to_eq(self.inputs, self.output)

    def get_shapes(self):
        """Get the shapes of the input tensors corresponding to this tree.

        Returns
        -------
        shapes : tuple[tuple[int]]
        """
        return tuple(tuple(self.size_dict[ix] for ix in term) for term in self.inputs)

    def get_inputs_sliced(self):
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

    def get_output_sliced(self):
        """Get the output indices corresponding to a single slice of this tree,
        i.e. with sliced indices removed.

        Returns
        -------
        output : tuple[str]
        """
        return tuple(ix for ix in self.output if ix not in self.sliced_inds)

    def get_eq_sliced(self):
        """Get the einsum equation corresponding to a single slice of this
        tree, i.e. with sliced indices removed.

        Returns
        -------
        eq : str
        """
        return inputs_output_to_eq(self.get_inputs_sliced(), self.get_output_sliced())

    def get_shapes_sliced(self):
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
        edge_path,
        inputs,
        output,
        size_dict,
        optimize="auto",
        autocomplete="auto",
        check=False,
        **kwargs,
    ):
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

    def _add_node(self, node, check=False, **kwargs):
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

    def _remove_node(self, node):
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

    def compute_leaf_legs(self, i):
        """Compute the effective 'outer' indices for the ith input tensor. This
        is not always simply the ith input indices, due to A) potential slicing
        and B) potential preprocessing.
        """
        # indices of input tensor (after slicing which is done immediately)
        if self.sliced_inds:
            term = tuple(ix for ix in self.inputs[i] if ix not in self.sliced_inds)
        else:
            term = self.inputs[i]

        legs = {}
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

    def has_preprocessing(self):
        # touch all inputs legs, since preprocessing is lazily computed
        for node in self.gen_leaves():
            self.get_legs(node)
        return bool(self.preprocessing)

    def has_hyper_indices(self):
        """Check if there are any 'hyper' indices in the contraction, i.e.
        indices that don't appear exactly twice, when considering the inputs
        and output.
        """
        return any(ix_count != 2 for ix_count in self.appearances.values())

    @cached_node_property("extent")
    def get_extent(self, node):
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
        return self.nodeops.node_size(node)

    @cached_node_property("subgraph")
    def get_subgraph(self, node) -> tuple[int, ...]:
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
    def get_legs(self, node):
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
    def get_involved(self, node):
        """Get all the indices involved in the formation of subgraph ``node``."""
        if self.is_leaf(node):
            return {}
        sub_legs = map(self.get_legs, self.children[node])
        return legs_union(sub_legs)

    @cached_node_property("size")
    def get_size(self, node):
        """Get the tensor size of ``node``."""
        return compute_size_by_dict(self.get_legs(node), self.size_dict)

    @cached_node_property("flops")
    def get_flops(self, node):
        """Get the FLOPs for the pairwise contraction that will create
        ``node``.
        """
        if self.is_leaf(node):
            return 0
        involved = self.get_involved(node)
        return compute_size_by_dict(involved, self.size_dict)

    @cached_node_property("can_dot")
    def get_can_dot(self, node):
        """Get whether this contraction can be performed as a dot product (i.e.
        with ``tensordot``), or else requires ``einsum``, as it has indices
        that don't appear exactly twice in either the inputs or the output.
        """
        left_child, r = self.children[node]
        sp, sl, sr = map(self.get_legs, (node, left_child, r))
        return set(sp) == set(sl).symmetric_difference(sr)

    @cached_node_property("inds")
    def get_inds(self, node):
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
    def get_tensordot_axes(self, node):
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
    def get_tensordot_perm(self, node):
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
    def get_einsum_eq(self, node):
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

    def is_leaf(self, node):
        """Check if ``node`` is a leaf node in this tree.

        Parameters
        ----------
        node : node_type
            The node to check.

        Returns
        -------
        is_leaf : bool
        """
        return self.nodeops.is_leaf(node)

    def is_root(self, node):
        """Check if ``node`` is the root node in this tree.

        Parameters
        ----------
        node : node_type
            The node to check.

        Returns
        -------
        is_root : bool
        """
        return self.nodeops.is_supremum(node, self.N)

    def is_descendant(self, node, ancestor):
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

    def get_peak_size(self, node):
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

    def reorder_for_peak_size(self):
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

    def get_centrality(self, node):
        try:
            return self.info[node]["centrality"]
        except KeyError:
            self.compute_centralities()
            return self.info[node]["centrality"]

    def total_flops(self, dtype=None, log=None):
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
            cost = self.multiplicity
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

    def total_write(self):
        """Sum the total amount of memory that will be created and operated on."""
        if not self._track_write:
            self._write = 0
            for node, _, _ in self.traverse():
                self._write += self.get_size(node)

            self._track_write = True

        return self.multiplicity * self._write

    def combo_cost(self, factor=DEFAULT_COMBO_FACTOR, combine=sum, log=None):
        t = 0
        for p in self.children:
            f = self.get_flops(p)
            w = self.get_size(p)
            t += combine((f, factor * w))

        t *= self.multiplicity

        if log is not None:
            t = math.log(t, log)

        return t

    total_cost = combo_cost

    def max_size(self, log=None):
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

    def max_contraction_size(self, log=None):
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
        peak = max(
            self.get_size(p) + self.get_size(left_child) + self.get_size(r)
            for p, (left_child, r) in self.children.items()
        )

        if log is not None:
            peak = math.log(peak, log)

        return peak

    def peak_size(self, order=None, log=None):
        """Get the peak concurrent size of tensors needed - this depends on the
        traversal order, i.e. the exact contraction path, not just the
        contraction tree.
        """
        tot_size = sum(self.get_size(node) for node in self.gen_leaves())
        peak = tot_size
        for p, left_child, r in self.traverse(order=order):
            tot_size += self.get_size(p)
            # measure peak assuming we need both inputs and output
            peak = max(peak, tot_size)
            tot_size -= self.get_size(left_child)
            tot_size -= self.get_size(r)

        if log is not None:
            peak = math.log(peak, log)

        return peak

    def contract_stats(self, force=False):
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

    def internal_nodes(self):
        """Return internal nodes with the root first and intermediates sorted."""
        return (self.root,) + tuple(
            sorted(node for node in self.children if node != self.root)
        )

    def contraction_cost_rows(self):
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

    def arithmetic_intensity(self):
        """The ratio of total flops to total write - the higher the better for
        extracting good computational performance.
        """
        return self.total_flops(dtype=None) / self.total_write()

    def contraction_scaling(self):
        """This is computed simply as the maximum number of indices involved
        in any single contraction, which will match the scaling assuming that
        all dimensions are equal.
        """
        return max(len(self.get_involved(node)) for node in self.info)

    def contraction_cost(self, log=None):
        """Get the total number of scalar operations ~ time complexity."""
        return self.total_flops(dtype=None, log=log)

    def naive_cost(self, log=None):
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

    def speedup(self, log=None):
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

    def contraction_width(self, log=2):
        """Get log2 of the size of the largest tensor."""
        return self.max_size(log=log)

    def _update_tracked(self, node):
        if self._track_flops:
            self._flops += self.get_flops(node)
        if self._track_write:
            self._write += self.get_size(node)
        if self._track_size:
            self._sizes.add(self.get_size(node))

    def contract_nodes_pair(
        self,
        x,
        y,
        legs=None,
        cost=None,
        size=None,
        parent=None,
        check=False,
    ):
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
        nodes,
        optimize="auto",
        grandparent=None,
        check=False,
        extra_opts=None,
    ):
        """Contract an arbitrary number of ``nodes`` in the tree to build up a
        subtree. The root of this subtree (a new intermediate) is returned.
        """
        # possibly convert from subgraph spec to node types
        nodes = tuple(self._add_node(node, check=check) for node in nodes)

        if len(nodes) == 1:
            return nodes[0]

        if len(nodes) == 2:
            return self.contract_nodes_pair(*nodes, parent=grandparent, check=check)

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

        path = find_path(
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

    def is_complete(self):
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

    def get_default_order(self):
        return "dfs"

    def _traverse_dfs(self):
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

    def _traverse_ordered(self, order):
        """Traverse the tree in the order that minimizes ``order(node)``, but
        still constrained to produce children before parents.
        """
        from bisect import bisect

        if order == "surface_order":
            order = self.surface_order

        seen = set()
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

    def traverse(self, order=None):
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

    def descend(self, mode="dfs"):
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

    def get_subtree(self, node, size, search="bfs", seed=None):
        """Get a subtree spanning down from ``node`` which will have ``size``
        leaves (themselves not necessarily leaves of the actual tree).

        Parameters
        ----------
        node : node_type
            The node of the tree to start with.
        size : int
            How many subtree leaves to aim for.
        search : {'bfs', 'dfs', 'random'}, optional
            How to build the tree:

            - 'bfs': breadth first expansion
            - 'dfs': depth first expansion (largest nodes first)
            - 'random': random expansion

        seed : None, int or random.Random, optional
            Random number generator seed, if ``search`` is 'random'.

        Returns
        -------
        sub_leaves : tuple[node_type]
            Nodes which are subtree leaves.
        branches : tuple[node_type]
            Nodes which are between the subtree leaves and root.
        """
        # nodes which are subtree leaves
        branches = []

        # actual tree leaves - can't expand
        real_leaves = []

        # nodes to expand
        queue = [node]

        if search == "random":
            rng = get_rng(seed)
        else:
            rng = None
            if search == "bfs":
                i = 0
            elif search == "dfs":
                i = -1

        while (len(queue) + len(real_leaves) < size) and queue:
            if rng is not None:
                i = rng.randint(0, len(queue) - 1)

            p = queue.pop(i)
            if self.is_leaf(p):
                real_leaves.append(p)
                continue

            # the left child is always >= in weight that right child
            #     if we append it last then ``.pop(-1)`` above perform the
            #     depth first search sorting by node subgraph size
            left_child, r = self.children[p]

            queue.append(r)
            queue.append(left_child)
            branches.append(p)

        # nodes at the bottom of the subtree
        sub_leaves = queue + real_leaves

        return tuple(sub_leaves), tuple(branches)

    def remove_ind(self, ind, project=None, inplace=False):
        """Remove (i.e. by default slice) index ``ind`` from this contraction
        tree, taking care to update all relevant information about each node.
        """
        tree = self if inplace else self.copy()

        if ind in tree.sliced_inds:
            raise ValueError(f"Index {ind} already sliced.")

        # make sure all flops and size information has been populated
        tree.contract_stats()

        d = tree.size_dict[ind]
        if project is None:
            # we are slicing the index
            si = SliceInfo(ind not in tree.output, ind, d, None)
            tree.multiplicity = tree.multiplicity * d
        else:
            si = SliceInfo(ind not in tree.output, ind, 1, project)

        # update the ordered slice information dictionary, but maintain the
        # order such that output sliced indices always appear first ->
        # enforced by the dataclass SliceInfo ordering
        tree.sliced_inds = {
            si.ind: si for si in sorted((*tree.sliced_inds.values(), si))
        }

        for node, node_info in tree.info.items():
            if self.is_leaf(node):
                # handle leaves separately
                i = self.nodeops.node_get_single_el(node)
                term = tree.inputs[i]
                if ind in term:
                    # n.b. leaves don't contribute to size, flops or write
                    # simply recalculate all information, incl. preprocessing
                    tree._remove_node(node)
                    tree.sliced_inputs = tree.sliced_inputs | frozenset([i])
            else:
                involved = tree.get_involved(node)
                if ind not in involved:
                    # if ind doesn't feature in this node (contraction)
                    # -> nothing to do
                    continue

                # else update all the relevant information about this node
                # -> flops changes for all involved indices
                node_info["involved"] = legs_without(involved, ind)
                old_flops = tree.get_flops(node)
                new_flops = old_flops // d
                node_info["flops"] = new_flops
                tree._flops += new_flops - old_flops

                # -> size and write only changes for node legs (output) indices
                legs = tree.get_legs(node)
                if ind in legs:
                    node_info["legs"] = legs_without(legs, ind)
                    old_size = tree.get_size(node)
                    tree._sizes.discard(old_size)
                    new_size = old_size // d
                    tree._sizes.add(new_size)
                    node_info["size"] = new_size
                    tree._write += new_size - old_size

                # delete info we can't change
                for k in (
                    "inds",
                    "einsum_eq",
                    "can_dot",
                    "tensordot_axes",
                    "tensordot_perm",
                ):
                    tree.info[node].pop(k, None)

        tree.already_optimized.clear()
        tree.contraction_cores.clear()

        return tree

    remove_ind_ = functools.partialmethod(remove_ind, inplace=True)

    def restore_ind(self, ind, inplace=False):
        """Restore (unslice or un-project) index ``ind`` to this contraction
        tree, taking care to update all relevant information about each node.

        Parameters
        ----------
        ind : str
            The index to restore.
        inplace : bool, optional
            Whether to perform the restoration inplace or not.

        Returns
        -------
        ContractionTree
        """
        tree = self if inplace else self.copy()

        # pop sliced index info
        si = tree.sliced_inds.pop(ind)

        # make sure all flops and size information has been populated
        tree.contract_stats()
        tree.multiplicity //= si.size

        # handle inputs
        for i, term in enumerate(tree.inputs):
            # this is the original term with all indices
            if ind in term:
                tree._remove_node(self.input_to_node(i))
                if all(ix not in tree.sliced_inds for ix in term):
                    # mark this input as not sliced
                    tree.sliced_inputs = tree.sliced_inputs - frozenset([i])

        # delete and re-add dependent intermediates
        for p, left_child, r in tree.traverse():
            if ind in tree.get_legs(left_child) or ind in tree.get_legs(r):
                tree._remove_node(p)
                tree.contract_nodes_pair(left_child, r, parent=p)

        # reset caches
        tree.already_optimized.clear()
        tree.contraction_cores.clear()

        return tree

    restore_ind_ = functools.partialmethod(restore_ind, inplace=True)

    def unslice_rand(self, seed=None, inplace=False):
        """Unslice (restore) a random index from this contraction tree.

        Parameters
        ----------
        seed : None, int or random.Random, optional
            Random number generator seed.
        inplace : bool, optional
            Whether to perform the unslicing inplace or not.

        Returns
        -------
        ContractionTree
        """
        rng = get_rng(seed)
        ix = rng.choice(tuple(self.sliced_inds))
        return self.restore_ind(ix, inplace=inplace)

    unslice_rand_ = functools.partialmethod(unslice_rand, inplace=True)

    def unslice_all(self, inplace=False):
        """Unslice (restore) all sliced indices from this contraction tree.

        Parameters
        ----------
        inplace : bool, optional
            Whether to perform the unslicing inplace or not.

        Returns
        -------
        ContractionTree
        """
        tree = self if inplace else self.copy()

        for ind in tuple(tree.sliced_inds):
            tree.restore_ind_(ind)

        return tree

    unslice_all_ = functools.partialmethod(unslice_all, inplace=True)

    def calc_subtree_candidates(self, pwr=2, what="flops"):
        # get all intermediate nodes
        candidates = list(self.children)

        if what == "size":
            weights = [self.get_size(x) for x in candidates]

        elif what == "flops":
            weights = [self.get_flops(x) for x in candidates]

        if pwr == "log":
            weights = [math.log2(max(2, w)) for w in weights]
        else:
            max_weight = max(weights)
            # can be bigger than numpy int/float allows
            weights = [float(w / max_weight) ** (1 / pwr) for w in weights]

        # sort by descending score
        candidates, weights = zip(
            *sorted(zip(candidates, weights, strict=False), key=lambda x: -x[1]),
            strict=False,
        )

        return list(candidates), list(weights)

    def _subtree_remove_and_optimize(
        self,
        sub_root,
        sub_leaves,
        sub_branches,
        already_optimized,
        node_cost,
        minimize,
        opt,
        pbar,
    ):
        current_cost = node_cost(self, sub_root)
        for node in sub_branches:
            # these are the intermediates *between* leaves and sub-root
            if minimize == "size":
                current_cost = max(current_cost, node_cost(self, node))
            else:
                current_cost += node_cost(self, node)
            self._remove_node(node)

        # make the optimizer more efficient by supplying accurate cap
        opt.cost_cap = max(2, current_cost)

        # and reoptimize the leaves
        self.contract_nodes(sub_leaves, optimize=opt, grandparent=sub_root)
        already_optimized.add(sub_leaves)

        if pbar is not None:
            pbar.update()
            pbar.set_description(self.describe(), refresh=False)

    def _subtree_reconfigure_descend(
        self,
        subtree_size,
        subtree_search,
        maxiter,
        seed,
        minimize,
        opt,
        already_optimized,
        node_cost,
        pbar,
    ):
        candidates = [self.root]
        any_modified = False

        def _possibly_add_children(sub_root, any_modified):
            if self.get_extent(sub_root) > subtree_size:
                # possibly extend with node children, if not close to bottom
                lnode, rnode = self.children[sub_root]
                if self.get_extent(lnode) >= 2:
                    candidates.append(lnode)
                if self.get_extent(rnode) >= 2:
                    candidates.append(rnode)

            if len(candidates) == 0 and any_modified:
                # exhausted queue but have made *any* changes -> go again
                candidates.append(self.root)
                any_modified = False

            return any_modified

        r = 0
        while candidates and r < maxiter:
            sub_root = candidates.pop(0)

            # get a subtree to possibly reconfigure
            sub_leaves, sub_branches = self.get_subtree(
                sub_root, size=subtree_size, search=subtree_search, seed=seed
            )

            # check if its already been optimized
            sub_leaves = frozenset(sub_leaves)
            if sub_leaves in already_optimized:
                any_modified = _possibly_add_children(sub_root, any_modified)
                continue

            # else remove the branches, keeping track of current cost
            self._subtree_remove_and_optimize(
                sub_root,
                sub_leaves,
                sub_branches,
                already_optimized,
                node_cost,
                minimize,
                opt,
                pbar,
            )
            any_modified = _possibly_add_children(sub_root, True)
            r += 1

    def _subtree_reconfigure_rand_select(
        self,
        subtree_size,
        subtree_search,
        weight_what,
        weight_pwr,
        select,
        maxiter,
        seed,
        minimize,
        opt,
        already_optimized,
        node_cost,
        pbar,
    ):
        if select == "random":
            rng = get_rng(seed)
        else:
            rng = None
            if select == "max":
                i = 0
            elif select == "min":
                i = -1

        candidates, weights = self.calc_subtree_candidates(
            pwr=weight_pwr, what=weight_what
        )

        r = 0
        while candidates and r < maxiter:
            if rng is not None:
                (i,) = rng.choices(range(len(candidates)), weights=weights)

            weights.pop(i)
            sub_root = candidates.pop(i)

            # get a subtree to possibly reconfigure
            sub_leaves, sub_branches = self.get_subtree(
                sub_root, size=subtree_size, search=subtree_search, seed=seed
            )

            # check if its already been optimized
            sub_leaves = frozenset(sub_leaves)
            if sub_leaves in already_optimized:
                continue

            # else remove the branches, keeping track of current cost
            self._subtree_remove_and_optimize(
                sub_root,
                sub_leaves,
                sub_branches,
                already_optimized,
                node_cost,
                minimize,
                opt,
                pbar,
            )

            # if we have reconfigured simply re-add all candidates
            candidates, weights = self.calc_subtree_candidates(
                pwr=weight_pwr, what=weight_what
            )

            r += 1

    def subtree_reconfigure(
        self,
        subtree_size=8,
        subtree_search="bfs",
        weight_what="flops",
        weight_pwr=2,
        select="max",
        maxiter="auto",
        maxiter_auto_cap=1024,
        seed=None,
        minimize=None,
        optimize=None,
        inplace=False,
        progbar=False,
    ):
        """Reconfigure subtrees of this tree with locally optimal paths.

        Parameters
        ----------
        subtree_size : int, optional
            The size of subtree to consider. Cost is exponential in this.
        subtree_search : {'bfs', 'dfs', 'random'}, optional
            How to build the subtrees:

            - 'bfs': breadth-first-search creating balanced subtrees
            - 'dfs': depth-first-search creating imbalanced subtrees
            - 'random': random subtree building

        weight_what : {'flops', 'size'}, optional
            When assessing nodes to build and optimize subtrees from whether to
            score them by the (local) contraction cost, or tensor size.
        weight_pwr : int, optional
            When assessing nodes to build and optimize subtrees from, how to
            scale their score into a probability: ``score**(1 / weight_pwr)``.
            The larger this is the more explorative the algorithm is when
            ``select='random'``.
        select : {'descend', 'max', 'min', 'random'}, optional
            What order to select node subtrees to optimize:

            - 'descend': start from the root and then descend into children. In
              this case the weights and weight_pwr are ignored since this is a
              deterministic order.
            - 'max': choose the highest score first
            - 'min': choose the lowest score first
            - 'random': choose randomly weighted on score - see ``weight_pwr``.

        maxiter : int, optional
            How many subtree optimizations to perform, the algorithm can
            terminate before this if all subtrees have been optimized.
            If 'auto', defaults to ``min(tree.N, maxiter_auto_cap)``
        maxiter_auto_cap : int, optional
            The maximum cap to apply to the default value of maxiter when
            ``maxiter='auto'``.
        seed : int, optional
            A random seed (seeds python system random module).
        minimize : {'flops', 'size'}, optional
            Whether to minimize with respect to contraction flops or size.
        inplace : bool, optional
            Whether to perform the reconfiguration inplace or not.
        progbar : bool, optional
            Whether to show live progress of the reconfiguration.

        Returns
        -------
        ContractionTree
        """
        if progbar:
            raise NotImplementedError(
                "Progress bars are not available in the native planning core."
            )

        tree = self if inplace else self.copy()
        tree.reset_contraction_indices()

        # ensure these have been computed and thus are being tracked
        tree.contract_stats()

        if tree.N <= 2:
            # nothing to reconfigure
            return tree

        if maxiter == "auto":
            maxiter = min(tree.N, maxiter_auto_cap)

        if minimize is None:
            minimize = self.get_default_objective()
        scorer = get_score_fn(minimize)
        node_cost = getattr(scorer, "cost_local_tree_node", lambda _: 2)

        if optimize is None:
            from .greedy import OptimalOptimizer

            minimize = scorer.get_dynamic_programming_minimize()
            opt = OptimalOptimizer(minimize=minimize)
        else:
            opt = optimize

        # different caches as we might want to reconfigure one before other
        tree.already_optimized.setdefault(minimize, set())
        already_optimized = tree.already_optimized[minimize]

        if progbar:
            import tqdm

            pbar = tqdm.tqdm()
            pbar.set_description(tree.describe(), refresh=False)
        else:
            pbar = None

        try:
            reconf_kwargs = {
                "subtree_size": subtree_size,
                "subtree_search": subtree_search,
                "maxiter": maxiter,
                "seed": seed,
                "minimize": minimize,
                "opt": opt,
                "already_optimized": already_optimized,
                "node_cost": node_cost,
                "pbar": pbar,
            }

            if select == "descend":
                tree._subtree_reconfigure_descend(**reconf_kwargs)
            else:
                reconf_kwargs["weight_what"] = weight_what
                reconf_kwargs["weight_pwr"] = weight_pwr
                reconf_kwargs["select"] = select
                tree._subtree_reconfigure_rand_select(**reconf_kwargs)

        finally:
            if progbar:
                pbar.close()

        return tree

    subtree_reconfigure_ = functools.partialmethod(subtree_reconfigure, inplace=True)

    def subtree_reconfigure_forest(self, *args, **kwargs):
        raise NotImplementedError(
            "Forested reconfiguration is not available in the native "
            "pure-Python planning core."
        )

    subtree_reconfigure_forest_ = functools.partialmethod(
        subtree_reconfigure_forest, inplace=True
    )

    def slice(
        self,
        target_size=None,
        target_overhead=None,
        target_slices=None,
        temperature=0.01,
        minimize=None,
        allow_outer=True,
        max_repeats=16,
        reslice=False,
        seed=None,
        inplace=False,
    ):
        """Slice this tree (turn some indices into indices which are explicitly
        summed over rather than being part of contractions). The indices are
        stored in ``tree.sliced_inds``, and the contraction width updated to
        take account of the slicing. Calling ``tree.contract(arrays)`` moreover
        which automatically perform the slicing and summation.

        Parameters
        ----------
        target_size : int, optional
            The target number of entries in the largest tensor of the sliced
            contraction. The search algorithm will terminate after this is
            reached.
        target_slices : int, optional
            The target or minimum number of 'slices' to consider - individual
            contractions after slicing indices. The search algorithm will
            terminate after this is breached. This is on top of the current
            number of slices.
        target_overhead : float, optional
            The target increase in total number of floating point operations.
            For example, a value of ``2.0`` will terminate the search just
            before the cost of computing all the slices individually breaches
            twice that of computing the original contraction all at once.
        temperature : float, optional
            How much to randomize the repeated search.
        minimize : {'flops', 'size', ..., Objective}, optional
            Which metric to score the overhead increase against.
        allow_outer : bool, optional
            Whether to allow slicing of outer indices.
        max_repeats : int, optional
            How many times to repeat the search with a slight randomization.
        reslice : bool, optional
            Whether to reslice the tree, i.e. first remove all currently
            sliced indices and start the search again. Generally any 'good'
            sliced indices will be easily found again.
        seed : None, int or random.Random, optional
            A random seed or generator to use for the search.
        inplace : bool, optional
            Whether the remove the indices from this tree inplace or not.

        Returns
        -------
        ContractionTree

        See Also
        --------
        SliceFinder, ContractionTree.slice_and_reconfigure
        """
        from .slicing import SliceFinder

        if minimize is None:
            minimize = self.get_default_objective()

        tree = self if inplace else self.copy()

        if reslice:
            if target_slices is not None:
                target_slices *= tree.nslices
            tree.unslice_all_()

        sf = SliceFinder(
            tree,
            target_size=target_size,
            target_overhead=target_overhead,
            target_slices=target_slices,
            temperature=temperature,
            minimize=minimize,
            allow_outer=allow_outer,
            seed=seed,
        )

        ix_sl, _ = sf.search(max_repeats)
        for ix in ix_sl:
            tree.remove_ind_(ix)

        return tree

    slice_ = functools.partialmethod(slice, inplace=True)

    def slice_and_reconfigure(
        self,
        target_size,
        step_size=2,
        temperature=0.01,
        minimize=None,
        allow_outer=True,
        max_repeats=16,
        reslice=False,
        reconf_opts=None,
        progbar=False,
        inplace=False,
    ):
        """Interleave slicing (removing indices into an exterior sum) with
        subtree reconfiguration to minimize the overhead induced by this
        slicing.

        Parameters
        ----------
        target_size : int
            Slice the tree until the maximum intermediate size is this or
            smaller.
        step_size : int, optional
            The minimum size reduction to try and achieve before switching to a
            round of subtree reconfiguration.
        temperature : float, optional
            The temperature to supply to ``SliceFinder`` for searching for
            indices.
        minimize : {'flops', 'size', ..., Objective}, optional
            The metric to minimize when slicing and reconfiguring subtrees.
        max_repeats : int, optional
            The number of slicing attempts to perform per search.
        progbar : bool, optional
            Whether to show live progress.
        inplace : bool, optional
            Whether to perform the slicing and reconfiguration inplace.
        reconf_opts : None or dict, optional
            Supplied to
            :meth:`ContractionTree.subtree_reconfigure` or
            :meth:`ContractionTree.subtree_reconfigure_forest`, depending on
            `'forested'` key value.
        """
        if progbar:
            raise NotImplementedError(
                "Progress bars are not available in the native planning core."
            )

        tree = self if inplace else self.copy()

        reconf_opts = {} if reconf_opts is None else dict(reconf_opts)
        if reconf_opts.get("forested", False):
            raise NotImplementedError(
                "Forested reconfiguration is not available in the native "
                "pure-Python planning core."
            )

        if minimize is None:
            minimize = self.get_default_objective()
        minimize = get_score_fn(minimize)

        reconf_opts.setdefault("minimize", minimize)
        forested_reconf = reconf_opts.pop("forested", False)

        if progbar:
            import tqdm

            pbar = tqdm.tqdm()
            pbar.set_description(tree.describe(), refresh=False)

        try:
            while tree.max_size() > target_size:
                tree.slice_(
                    temperature=temperature,
                    target_slices=step_size,
                    minimize=minimize,
                    allow_outer=allow_outer,
                    max_repeats=max_repeats,
                    reslice=reslice,
                )
                if forested_reconf:
                    tree.subtree_reconfigure_forest_(**reconf_opts)
                else:
                    tree.subtree_reconfigure_(**reconf_opts)

                if progbar:
                    pbar.update()
                    pbar.set_description(tree.describe(), refresh=False)
        finally:
            if progbar:
                pbar.close()

        return tree

    slice_and_reconfigure_ = functools.partialmethod(
        slice_and_reconfigure, inplace=True
    )

    def slice_and_reconfigure_forest(self, *args, **kwargs):
        raise NotImplementedError(
            "Forested reconfiguration is not available in the native "
            "pure-Python planning core."
        )

    slice_and_reconfigure_forest_ = functools.partialmethod(
        slice_and_reconfigure_forest, inplace=True
    )

    def flat_tree(self, order=None):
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
        tups = dict(zip(self.gen_leaves(), range(self.N), strict=False))

        for parent, left_child, r in self.traverse(order=order):
            tups[parent] = tups[left_child], tups[r]

        return tups[self.root]

    def get_leaves_ordered(self):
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

    def get_path(self, order=None):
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

    def get_numpy_path(self, order=None):
        """Generate a path compatible with the `optimize` kwarg of
        `numpy.einsum`.
        """
        return ["einsum_path", *self.get_path(order=order)]

    def get_ssa_path(self, order=None):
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

    def surface_order(self, node):
        return (self.get_extent(node), self.get_centrality(node))

    def set_surface_order_from_path(self, ssa_path):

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

    def get_path_surface(self):
        return self.get_path(order=self.surface_order)

    path_surface = deprecated(get_path_surface, "path_surface", "get_path_surface")

    def get_ssa_path_surface(self):
        return self.get_ssa_path(order=self.surface_order)

    ssa_path_surface = deprecated(
        get_ssa_path_surface, "ssa_path_surface", "get_ssa_path_surface"
    )

    def get_spans(self):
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

        def boundary_pairs(node):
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
        candidates = [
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

    def compute_centralities(self, combine="mean"):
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

    def get_hypergraph(self, accel=False):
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

        return HyperGraph(self.inputs, self.output, self.size_dict)

    def reset_contraction_indices(self):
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
        self,
        priority="flops",
        make_output_contig=True,
        make_contracted_contig=True,
        reset=True,
    ):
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

                def psort(ix, l_inds=l_inds, r_inds=r_inds):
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

                    def lsort(ix, p_inds=p_inds, r_inds=r_inds):
                        return (r_inds.find(ix), p_inds.find(ix))

                    l_inds = "".join(sorted(self.get_legs(left_child), key=lsort))
                    self.info[left_child]["inds"] = l_inds

                if not self.is_leaf(r):

                    def rsort(ix, l_inds=l_inds, p_inds=p_inds):
                        return (p_inds.find(ix), l_inds.find(ix))

                    r_inds = "".join(sorted(self.get_legs(r), key=rsort))
                    self.info[r]["inds"] = r_inds

        if not reset:
            # still need to invalidate any cached contraction expressions
            self.contraction_cores.clear()

    def print_contractions(self, sort=None, show_brackets=True):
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

    def describe(self, info="normal", join=" "):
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

    def __repr__(self):
        if self.is_complete():
            return f"<{self.__class__.__name__}(N={self.N})>"
        s = "<{}(N={}, branches={}, complete={})>"
        return s.format(
            self.__class__.__name__,
            self.N,
            len(self.children),
            self.is_complete(),
        )

    def __str__(self):
        if not self.is_complete():
            return self.__repr__()
        d = self.describe("concise", join=", ")
        return f"<{self.__class__.__name__}(N={self.N}, {d})>"
