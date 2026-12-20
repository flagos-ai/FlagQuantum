"""Strict cotengra 0.8.3 parity tests for planning graph and tree internals.

Every reference result is produced by cotengra's pure-Python implementation.
The tests cover hypergraphs, node operations, tree traversals and mutation,
subtree reconfiguration, slicing-and-reconfiguration, optimal planning,
automatic optimizer dispatch, and optional-dependency import isolation.
"""

from __future__ import annotations

import collections
import copy
import functools
import math
import os
import random
import subprocess
import sys
import tempfile
import types
import unittest
from collections.abc import Callable, Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

ctg = pytest.importorskip("cotengra")
if ctg.__version__ != "0.8.3":
    pytest.skip(
        "planning parity tests require cotengra==0.8.3; "
        f"found {ctg.__version__!r}",
        allow_module_level=True,
    )

from cotengra import core as ctg_core
from cotengra import hypergraph as ctg_hypergraph
from cotengra import interface as ctg_interface
from cotengra import nodeops as ctg_nodeops
from cotengra import presets as ctg_presets
from cotengra import scoring as ctg_scoring
from cotengra import utils as ctg_utils
from cotengra.pathfinders import path_basic as ctg_path_basic
from cotengra.pathfinders import path_greedy as ctg_path_greedy

from flagquantum.simulation.tensor_network.planning import (
    AutoOptimizer,
    BitSetInt,
    ComboObjective,
    ContractionProcessor,
    ContractionTree,
    ExactObjective,
    FlopsObjective,
    GreedyOptimizer,
    HyperGraph,
    LineGraph,
    LimitObjective,
    NodeOpsBitSetInt,
    NodeOpsFrozenset,
    NodeOpsSSA,
    Objective,
    OptimalOptimizer,
    SizeObjective,
    SliceInfo,
    TreeStats,
    WriteObjective,
    calc_edge_weight,
    calc_edge_weight_float,
    calc_node_weight,
    calc_node_weight_float,
    dict_affine_renorm,
    estimate_optimal_hardness,
    find_path,
    get_hypergraph,
    get_nodeops,
    get_score_fn,
    optimize_greedy,
    optimize_optimal,
)
from flagquantum.simulation.tensor_network.planning import (
    cost as native_cost,
)
from flagquantum.simulation.tensor_network.planning import (
    reconfigure as native_reconfigure,
)
from flagquantum.simulation.tensor_network.planning import (
    tree as native_tree_module,
)
from flagquantum.simulation.tensor_network.planning import (
    utils as native_utils,
)

pytestmark = pytest.mark.unit


_ORIGINAL_SSA_GREEDY_OPTIMIZE = ctg_path_greedy.ssa_greedy_optimize
_ORIGINAL_GREEDY_OPTIMIZE_FN = ctg_presets.greedy_optimize._optimize_fn
_ORIGINAL_OPTIMAL_OPTIMIZE_FN = ctg_presets.optimal_optimize._optimize_fn
_ORIGINAL_OPTIMAL_OUTER_OPTIMIZE_FN = (
    ctg_presets.optimal_outer_optimize._optimize_fn
)
_ORIGINAL_FIND_PATH_HANDLERS = dict(ctg_interface._find_path_handlers)

_PURE_PYTHON_GREEDY_OPTIMIZE = functools.partial(
    ctg_path_basic.optimize_greedy,
    use_ssa=True,
)
_PURE_PYTHON_GREEDY_FN = ctg_path_basic.optimize_greedy
_PURE_PYTHON_OPTIMAL_FN = ctg_path_basic.optimize_optimal


def clear_planning_caches() -> None:
    ctg_presets.get_auto_optimizer.cache_clear()
    ctg_path_basic.get_optimize_optimal.cache_clear()
    ctg_path_basic.get_optimize_greedy.cache_clear()
    ctg_interface.preset_to_optimizer.cache_clear()


def restore_cotengra_modules() -> None:
    ctg_path_greedy.ssa_greedy_optimize = _ORIGINAL_SSA_GREEDY_OPTIMIZE
    ctg_presets.greedy_optimize._optimize_fn = _ORIGINAL_GREEDY_OPTIMIZE_FN
    ctg_presets.optimal_optimize._optimize_fn = (
        _ORIGINAL_OPTIMAL_OPTIMIZE_FN
    )
    ctg_presets.optimal_outer_optimize._optimize_fn = (
        _ORIGINAL_OPTIMAL_OUTER_OPTIMIZE_FN
    )
    ctg_interface._find_path_handlers.clear()
    ctg_interface._find_path_handlers.update(_ORIGINAL_FIND_PATH_HANDLERS)
    clear_planning_caches()


unittest.addModuleCleanup(restore_cotengra_modules)


def force_pure_python_reference() -> None:
    ctg_path_greedy.ssa_greedy_optimize = _PURE_PYTHON_GREEDY_OPTIMIZE
    ctg_presets.greedy_optimize._optimize_fn = _PURE_PYTHON_GREEDY_FN
    ctg_presets.optimal_optimize._optimize_fn = _PURE_PYTHON_OPTIMAL_FN
    ctg_presets.optimal_outer_optimize._optimize_fn = (
        _PURE_PYTHON_OPTIMAL_FN
    )
    clear_planning_caches()


def capture_exception(function: Callable[[], Any]) -> BaseException | None:
    try:
        function()
    except BaseException as error:
        return error
    return None


def exception_signature(error: BaseException) -> tuple[Any, ...]:
    return (
        type(error).__name__,
        tuple(normalize_value(arg) for arg in error.args),
        str(error),
    )


def normalize_path(path: Sequence[Sequence[int]] | None) -> Any:
    if path is None:
        return None
    return tuple(tuple(int(index) for index in step) for step in path)


def _item_sort_key(item: tuple[Any, Any]) -> str:
    return repr(item[0])


def _slot_names(value: Any) -> tuple[str, ...]:
    names: set[str] = set()
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        names.update(slots)
    names.discard("__dict__")
    names.discard("__weakref__")
    return tuple(sorted(names))


def _object_config(value: Any) -> tuple[tuple[str, Any], ...]:
    fields: list[tuple[str, Any]] = []
    for name in _slot_names(value):
        if hasattr(value, name):
            fields.append((name, normalize_value(getattr(value, name))))
    if hasattr(value, "__dict__"):
        for name, item in sorted(value.__dict__.items()):
            if name.startswith("__"):
                continue
            fields.append((name, normalize_value(item)))
    return tuple(sorted(fields, key=lambda item: item[0]))


def normalize_value(value: Any, _seen: set[int] | None = None) -> Any:
    if _seen is None:
        _seen = set()

    if value is None or isinstance(value, (bool, str, bytes)):
        return value
    if isinstance(value, BitSetInt):
        return int(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value):
            return ("float", "nan")
        if math.isinf(value):
            return ("float", "inf" if value > 0 else "-inf")
        return float(value)
    if isinstance(value, random.Random):
        return ("random.Random", value.getstate())
    if isinstance(value, functools.partial):
        return (
            "partial",
            normalize_value(value.func, _seen),
            normalize_value(value.args, _seen),
            normalize_value(value.keywords or {}, _seen),
        )
    if isinstance(value, type):
        return ("class", value.__name__)
    if isinstance(
        value,
        (
            types.FunctionType,
            types.MethodType,
            types.BuiltinFunctionType,
        ),
    ):
        return ("callable", getattr(value, "__name__", type(value).__name__))
    if isinstance(value, (ContractionTree, ctg_core.ContractionTree)):
        return ("ContractionTree", tree_snapshot(value))

    object_id = id(value)
    if object_id in _seen:
        return ("cycle", type(value).__name__)

    if isinstance(value, Mapping):
        _seen.add(object_id)
        try:
            items = [
                (
                    normalize_value(key, _seen),
                    normalize_value(item, _seen),
                )
                for key, item in value.items()
            ]
            return tuple(sorted(items, key=_item_sort_key))
        finally:
            _seen.remove(object_id)

    if isinstance(value, (set, frozenset)):
        _seen.add(object_id)
        try:
            items = [
                normalize_value(item, _seen)
                for item in value
            ]
            return tuple(sorted(items, key=repr))
        finally:
            _seen.remove(object_id)

    if isinstance(value, (list, tuple)):
        _seen.add(object_id)
        try:
            return tuple(normalize_value(item, _seen) for item in value)
        finally:
            _seen.remove(object_id)

    if isinstance(value, BaseException):
        return ("exception", exception_signature(value))

    value_type = type(value)
    if value_type.__module__.startswith(
        (
            "flagquantum.",
            "cotengra.",
        )
    ) or value_type.__module__ in ("cotengra", "flagquantum"):
        if value_type.__name__ in {
            "MaxCounter",
        } and hasattr(value, "_c"):
            return (
                "utils.MaxCounter",
                normalize_value(value._c, _seen),
                normalize_value(value._max_element, _seen),
            )
        if value_type.__name__ == "MaxCounter" and hasattr(value, "_counts"):
            return (
                "cost.MaxCounter",
                normalize_value(value._counts, _seen),
                normalize_value(value._maximum, _seen),
            )
        if value_type.__name__ == "SliceInfo":
            return (
                "SliceInfo",
                normalize_value(value.inner, _seen),
                normalize_value(value.ind, _seen),
                normalize_value(value.size, _seen),
                normalize_value(value.project, _seen),
            )
        if value_type.__name__ == "TreeStats":
            return (
                "TreeStats",
                normalize_value(value.flops, _seen),
                normalize_value(value.write, _seen),
                normalize_value(value.size, _seen),
            )
        _seen.add(object_id)
        try:
            return (value_type.__name__, _object_config(value))
        finally:
            _seen.remove(object_id)

    if callable(value):
        return ("callable", getattr(value, "__name__", value_type.__name__))

    if hasattr(value, "__dict__") or _slot_names(value):
        _seen.add(object_id)
        try:
            return (value_type.__name__, _object_config(value))
        finally:
            _seen.remove(object_id)

    return repr(value)


def node_topology(tree: Any, node: Any, _seen: set[Any] | None = None) -> Any:
    if _seen is None:
        _seen = set()
    normalized_node = normalize_value(node)
    if node in _seen:
        return ("cycle", normalized_node)
    _seen.add(node)
    try:
        children = tree.children.get(node)
        if children is None:
            try:
                if tree.is_leaf(node):
                    return ("leaf", normalized_node)
            except Exception:
                pass
            return ("open", normalized_node)
        return (
            "node",
            normalized_node,
            tuple(
                node_topology(tree, child, _seen)
                for child in children
            ),
        )
    finally:
        _seen.remove(node)


def normalize_already_optimized(value: Mapping[Any, Any]) -> Any:
    items = []
    for objective, optimized in value.items():
        normalized_candidates = tuple(
            sorted(
                (
                    tuple(sorted(int(node) for node in candidate))
                    for candidate in optimized
                ),
                key=repr,
            )
        )
        items.append(
            (
                normalize_value(objective),
                normalized_candidates,
            )
        )
    return tuple(sorted(items, key=_item_sort_key))


def normalize_sliced_inds(sliced_inds: Mapping[Any, Any]) -> Any:
    return tuple(
        sorted(
            (
                (
                    normalize_value(key),
                    normalize_value(slice_info),
                )
                for key, slice_info in sliced_inds.items()
            ),
            key=_item_sort_key,
        )
    )


def tree_snapshot(tree: Any) -> dict[str, Any]:
    topology = node_topology(tree, tree.root)

    complete: Any
    try:
        complete = tree.is_complete()
    except Exception as error:
        complete = ("error", exception_signature(error))

    if complete is True:
        path: Any = normalize_path(tree.get_path())
    else:
        path = None

    track_flops = bool(getattr(tree, "_track_flops", False))
    track_write = bool(getattr(tree, "_track_write", False))
    track_size = bool(getattr(tree, "_track_size", False))

    raw_flops = getattr(tree, "_flops", None)
    raw_write = getattr(tree, "_write", None)
    raw_sizes = getattr(tree, "_sizes", None)

    if track_flops and track_write and track_size:
        stats = (
            max(tree.multiplicity * raw_flops, 1),
            max(tree.multiplicity * raw_write, 1),
            max(tree.multiplicity * raw_sizes.max(), 1),
        )
        max_size = tree.max_size()
    else:
        stats = None
        max_size = None

    return {
        "N": tree.N,
        "root": normalize_value(tree.root),
        "topology": topology,
        "path": path,
        "complete": complete,
        "stats": normalize_value(stats),
        "max_size": normalize_value(max_size),
        "multiplicity": tree.multiplicity,
        "sliced_inputs": normalize_value(tree.sliced_inputs),
        "sliced_inds": normalize_sliced_inds(tree.sliced_inds),
        "info": normalize_value(tree.info),
        "children": normalize_value(tree.children),
        "already_optimized": normalize_already_optimized(
            tree.already_optimized
        ),
        "track_childless": tree.track_childless,
        "track_flops": track_flops,
        "track_write": track_write,
        "track_size": track_size,
        "_flops": raw_flops,
        "_write": raw_write,
        "_sizes": normalize_value(raw_sizes),
    }


RECORDED_TREE_METHODS = (
    "_add_node",
    "_remove_node",
    "contract_nodes_pair",
    "contract_nodes",
    "get_subtree",
    "calc_subtree_candidates",
    "_subtree_remove_and_optimize",
    "remove_ind",
    "remove_ind_",
    "restore_ind",
    "restore_ind_",
    "unslice_rand",
    "unslice_all",
    "subtree_reconfigure",
    "slice_and_reconfigure",
)


def install_tree_recorder(tree: Any, events: list[Any]) -> None:
    def wrap_method(name: str) -> None:
        original = getattr(tree, name)

        def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            event_args = (
                tuple(normalize_value(arg) for arg in args),
                normalize_value(kwargs),
            )
            try:
                result = original(*args, **kwargs)
            except BaseException as error:
                events.append(
                    {
                        "method": name,
                        "args": event_args,
                        "result": ("error", exception_signature(error)),
                        "snapshot": tree_snapshot(tree),
                    }
                )
                raise

            if isinstance(
                result,
                (ContractionTree, ctg_core.ContractionTree),
            ):
                result_repr: Any = (
                    "tree",
                    tree_snapshot(result),
                )
            else:
                result_repr = normalize_value(result)

            events.append(
                {
                    "method": name,
                    "args": event_args,
                    "result": result_repr,
                    "snapshot": tree_snapshot(tree),
                }
            )
            return result

        setattr(tree, name, types.MethodType(wrapped, tree))

    original_copy = getattr(tree, "copy")

    def wrapped_copy(self: Any, *args: Any, **kwargs: Any) -> Any:
        copied = original_copy(*args, **kwargs)
        install_tree_recorder(copied, events)
        return copied

    setattr(tree, "copy", types.MethodType(wrapped_copy, tree))

    for method_name in RECORDED_TREE_METHODS:
        wrap_method(method_name)


def build_grid(
    rows: int,
    cols: int,
    edge_dim: int = 2,
    phys_dim: int = 2,
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], dict[str, int]]:
    inputs: list[tuple[str, ...]] = []
    size_dict: dict[str, int] = {}
    for row in range(rows):
        for col in range(cols):
            legs: list[str] = []
            if row > 0:
                legs.append(f"v{row - 1}_{col}")
            if row < rows - 1:
                legs.append(f"v{row}_{col}")
            if col > 0:
                legs.append(f"h{row}_{col - 1}")
            if col < cols - 1:
                legs.append(f"h{row}_{col}")
            physical = f"p{row}_{col}"
            legs.append(physical)
            size_dict[physical] = phys_dim
            inputs.append(tuple(legs))

    for row in range(rows - 1):
        for col in range(cols):
            size_dict[f"v{row}_{col}"] = edge_dim
    for row in range(rows):
        for col in range(cols - 1):
            size_dict[f"h{row}_{col}"] = edge_dim

    output = tuple(
        f"p{row}_{col}"
        for row in range(rows)
        for col in range(cols)
    )
    return tuple(inputs), output, size_dict


def make_tree_pair(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    ssa_path: Sequence[Sequence[int]],
    **kwargs: Any,
) -> tuple[ContractionTree, ctg_core.ContractionTree]:
    native = ContractionTree.from_path(
        inputs,
        output,
        size_dict,
        ssa_path=ssa_path,
        **kwargs,
    )
    reference = ctg_core.ContractionTree.from_path(
        inputs,
        output,
        size_dict,
        ssa_path=ssa_path,
        **kwargs,
    )
    return native, reference


def greedy_tree_pair(
    rows: int = 3,
    cols: int = 3,
) -> tuple[
    ContractionTree,
    ctg_core.ContractionTree,
    tuple[tuple[str, ...], ...],
    tuple[str, ...],
    dict[str, int],
    tuple[tuple[int, ...], ...],
]:
    inputs, output, size_dict = build_grid(rows, cols)
    path = tuple(
        tuple(step)
        for step in optimize_greedy(
            inputs,
            output,
            size_dict,
            simplify=True,
            use_ssa=True,
        )
    )
    native, reference = make_tree_pair(inputs, output, size_dict, path)
    return native, reference, inputs, output, size_dict, path


def assert_float_mapping_close(
    test: unittest.TestCase,
    native: Mapping[Any, Any],
    reference: Mapping[Any, Any],
) -> None:
    test.assertEqual(set(native), set(reference))
    for key in native:
        if isinstance(native[key], float) or isinstance(reference[key], float):
            test.assertAlmostEqual(native[key], reference[key], places=12)
        else:
            test.assertEqual(native[key], reference[key])


def stats_dict(tree: Any) -> dict[str, int]:
    stats = tree.contract_stats()
    if isinstance(stats, Mapping):
        return dict(stats)
    return {
        "flops": stats.flops,
        "write": stats.write,
        "size": stats.size,
    }


def graph_snapshot(graph: Any) -> dict[str, Any]:
    return {
        "inputs": normalize_value(getattr(graph, "inputs", None)),
        "output": normalize_value(graph.output),
        "size_dict": normalize_value(graph.size_dict),
        "nodes": normalize_value(graph.nodes),
        "edges": normalize_value(graph.edges),
        "node_counter": graph.node_counter,
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
    }


class PlanningReconfigureCotengraParityTests(unittest.TestCase):
    """Exact-value parity for the native Phase 3 planning surface."""

    def setUp(self) -> None:
        self._random_state = random.getstate()
        force_pure_python_reference()

    def tearDown(self) -> None:
        random.setstate(self._random_state)
        restore_cotengra_modules()

    def test_hypergraph_construction_and_accessors(self) -> None:
        inputs = (
            ("a", "b", "c"),
            ("c", "d"),
            ("b", "d", "e"),
            ("e", "a"),
        )
        output = ("a", "e")
        size_dict = {"a": 2, "b": 3, "c": 4, "d": 5, "e": 6}

        native = get_hypergraph(inputs, output, size_dict)
        reference = ctg_hypergraph.get_hypergraph(inputs, output, size_dict)

        self.assertIsInstance(native, HyperGraph)
        self.assertEqual(graph_snapshot(native), graph_snapshot(reference))
        for accessor in (
            "get_num_nodes",
            "get_num_edges",
            "total_node_size",
        ):
            self.assertEqual(
                getattr(native, accessor)(),
                getattr(reference, accessor)(),
            )
        self.assertEqual(len(native), len(reference))
        self.assertEqual(native.num_nodes, reference.num_nodes)
        self.assertEqual(native.num_edges, reference.num_edges)
        self.assertEqual(
            tuple(native.output_nodes()),
            tuple(reference.output_nodes()),
        )

        for nodes in ((0,), (0, 1), tuple(range(4))):
            self.assertEqual(
                native.neighborhood_size(nodes),
                reference.neighborhood_size(nodes),
            )
        for node in native.nodes:
            self.assertEqual(
                native.has_node(node),
                reference.has_node(node),
            )
            self.assertEqual(
                native.get_node(node),
                reference.get_node(node),
            )
            self.assertEqual(
                native.node_size(node),
                reference.node_size(node),
            )
            self.assertEqual(
                tuple(native.neighbors(node)),
                tuple(reference.neighbors(node)),
            )
            self.assertEqual(
                tuple(native.neighbor_edges(node)),
                tuple(reference.neighbor_edges(node)),
            )
        for edge in native.edges:
            self.assertEqual(
                native.has_edge(edge),
                reference.has_edge(edge),
            )
            self.assertEqual(
                native.get_edge(edge),
                reference.get_edge(edge),
            )
            self.assertEqual(
                native.edges_size((edge,)),
                reference.edges_size((edge,)),
            )
        for left, right in ((0, 1), (0, 2), (1, 3), (2, 3)):
            self.assertEqual(
                native.bond_size(left, right),
                reference.bond_size(left, right),
            )
            self.assertEqual(
                native.contract_pair_cost(left, right),
                reference.contract_pair_cost(left, right),
            )

        dict_inputs = {2: ("x", "y"), 5: ("y", "z"), 9: ("z",)}
        native_dict = HyperGraph(dict_inputs, ("x",), {"x": 2, "y": 3, "z": 5})
        reference_dict = ctg_hypergraph.HyperGraph(
            dict_inputs,
            ("x",),
            {"x": 2, "y": 3, "z": 5},
        )
        self.assertEqual(
            graph_snapshot(native_dict),
            graph_snapshot(reference_dict),
        )

        defaults = HyperGraph((("a", "b"), ("b", "c")))
        reference_defaults = ctg_hypergraph.HyperGraph(
            (("a", "b"), ("b", "c"))
        )
        self.assertEqual(
            graph_snapshot(defaults),
            graph_snapshot(reference_defaults),
        )

    def test_hypergraph_mutations_and_candidate_sizes(self) -> None:
        inputs = (
            ("a", "b", "x"),
            ("b", "c", "x"),
            ("c", "d", "y"),
            ("d", "a", "y"),
        )
        output = ("a", "c")
        size_dict = {
            "a": 2,
            "b": 3,
            "c": 5,
            "d": 7,
            "x": 2,
            "y": 2,
            "q": 3,
            "z": 5,
        }

        def pair() -> tuple[Any, Any]:
            return (
                HyperGraph(inputs, output, size_dict),
                ctg_hypergraph.HyperGraph(inputs, output, size_dict),
            )

        native, reference = pair()
        self.assertEqual(
            native.next_node(),
            reference.next_node(),
        )
        self.assertEqual(
            native.add_node(("q", "a")),
            reference.add_node(("q", "a")),
        )
        self.assertEqual(
            native.add_node(("z", "b"), node=17),
            reference.add_node(("z", "b"), node=17),
        )
        self.assertEqual(graph_snapshot(native), graph_snapshot(reference))

        self.assertEqual(
            native.candidate_contraction_size(0, 1),
            reference.candidate_contraction_size(0, 1),
        )
        for chi in (1, 2, 3, 4, 8, 100):
            self.assertEqual(
                native.candidate_contraction_size(0, 1, chi=chi),
                reference.candidate_contraction_size(0, 1, chi=chi),
            )
            self.assertEqual(
                native.neighborhood_compress_cost(chi, (0, 1)),
                reference.neighborhood_compress_cost(chi, (0, 1)),
            )
            self.assertEqual(
                native.neighborhood_compress_cost(chi, (0, 1, 2)),
                reference.neighborhood_compress_cost(chi, (0, 1, 2)),
            )

        for nodes in ((0,), (0, 1), (1, 2), (0, 1, 2), (2, 3)):
            self.assertEqual(
                tuple(native.compute_contracted_inds(nodes)),
                tuple(reference.compute_contracted_inds(nodes)),
            )

        for mutate in (
            lambda graph: graph.remove_node(1),
            lambda graph: graph.remove_edge("x"),
            lambda graph: graph.contract(0, 1),
            lambda graph: graph.contract(0, 1, node=42),
            lambda graph: graph.compress(4),
            lambda graph: graph.compress(3, edges=("x", "y")),
        ):
            native, reference = pair()
            native_result = mutate(native)
            reference_result = mutate(reference)
            self.assertEqual(
                normalize_value(native_result),
                normalize_value(reference_result),
            )
            self.assertEqual(
                graph_snapshot(native),
                graph_snapshot(reference),
            )

        # Explicit node identifiers that collide exercise next_node skipping.
        native, reference = pair()
        native.add_node(("u",), node=4)
        reference.add_node(("u",), node=4)
        native.remove_node(4)
        reference.remove_node(4)
        self.assertEqual(native.next_node(), reference.next_node())
        self.assertEqual(graph_snapshot(native), graph_snapshot(reference))

    def test_hypergraph_distances_closeness_and_centrality(self) -> None:
        inputs = (
            ("a", "b"),
            ("b", "c"),
            ("c", "d"),
            ("d", "e"),
            ("e", "a"),
            ("b", "d"),
        )
        output = ()
        size_dict = {label: 2 for label in "abcde"}
        native = HyperGraph(inputs, output, size_dict)
        reference = ctg_hypergraph.HyperGraph(inputs, output, size_dict)

        for nodes in (None, {0, 2, 4}, [1, 3, 4]):
            self.assertEqual(
                native.all_shortest_distances(nodes=nodes),
                reference.all_shortest_distances(nodes=nodes),
            )
        self.assertEqual(
            native.all_shortest_distances_condensed(),
            reference.all_shortest_distances_condensed(),
        )
        self.assertEqual(
            native.all_shortest_distances_condensed(nodes=(4, 2, 0, 1)),
            reference.all_shortest_distances_condensed(
                nodes=(4, 2, 0, 1)
            ),
        )

        disconnected = (
            ("a", "b"),
            ("b", "c"),
            ("x", "y"),
            ("y", "z"),
        )
        size_disconnected = {label: 2 for label in "abcxyz"}
        native_disconnected = HyperGraph(disconnected, (), size_disconnected)
        reference_disconnected = ctg_hypergraph.HyperGraph(
            disconnected,
            (),
            size_disconnected,
        )
        self.assertEqual(
            native_disconnected.all_shortest_distances(),
            reference_disconnected.all_shortest_distances(),
        )
        self.assertEqual(
            native_disconnected.all_shortest_distances_condensed(),
            reference_disconnected.all_shortest_distances_condensed(),
        )

        for region in ((0,), (0, 1), (0, 2, 4)):
            for pwr in (1, 2, 3):
                assert_float_mapping_close(
                    self,
                    native.simple_distance(region, p=pwr),
                    reference.simple_distance(region, p=pwr),
                )
        for pwr, mu in ((0.75, 0.5), (1.0, 0.25), (1.5, 1.0)):
            native_close = native.simple_closeness(p=pwr, mu=mu)
            reference_close = reference.simple_closeness(p=pwr, mu=mu)
            assert_float_mapping_close(
                self,
                native_close,
                reference_close,
            )
            assert_float_mapping_close(
                self,
                native.simple_centrality(
                    r=4,
                    smoothness=2,
                    p=pwr,
                    mu=mu,
                ),
                reference.simple_centrality(
                    r=4,
                    smoothness=2,
                    p=pwr,
                    mu=mu,
                ),
            )
        assert_float_mapping_close(
            self,
            native.simple_centrality(),
            reference.simple_centrality(),
        )

        for start in (None, (0,), (1, 3)):
            for max_len in (None, 3, 4, 5):
                self.assertEqual(
                    sorted(
                        native.compute_loops(
                            start=start,
                            max_loop_length=max_len,
                        )
                    ),
                    sorted(
                        reference.compute_loops(
                            start=start,
                            max_loop_length=max_len,
                        )
                    ),
                )

        for values in (
            {0: 1.0, 1: 2.0, 2: 4.0},
            {0: 3.0, 1: 3.0},
            {0: 0.0, 1: 0.0},
        ):
            assert_float_mapping_close(
                self,
                dict_affine_renorm(values),
                ctg_hypergraph.dict_affine_renorm(values),
            )

    def test_hypergraph_copy_from_edges_repr_and_numpy_errors(self) -> None:
        inputs = (
            ("a", "b"),
            ("b", "c"),
            ("a", "c", "d"),
        )
        output = ("a", "d")
        size_dict = {"a": 2, "b": 3, "c": 4, "d": 5}
        native = HyperGraph(inputs, output, size_dict)
        reference = ctg_hypergraph.HyperGraph(inputs, output, size_dict)

        native_copy = native.copy()
        reference_copy = reference.copy()
        self.assertEqual(graph_snapshot(native_copy), graph_snapshot(reference_copy))
        native_copy.size_dict["a"] = 99
        reference_copy.size_dict["a"] = 99
        native_copy.edges["b"] = (9,)
        reference_copy.edges["b"] = (9,)
        self.assertEqual(native.size_dict["a"], 2)
        self.assertEqual(reference.size_dict["a"], 2)
        self.assertEqual(native.edges["b"], reference.edges["b"])
        self.assertEqual(repr(native), repr(reference))

        from_edges = (
            native.from_edges(
                {"x": (0, 2), "y": (0, 1), "z": (1, 2)},
                output=("x",),
                size_dict={"x": 2, "y": 3, "z": 4},
            ),
            ctg_hypergraph.HyperGraph.from_edges(
                {"x": (0, 2), "y": (0, 1), "z": (1, 2)},
                output=("x",),
                size_dict={"x": 2, "y": 3, "z": 4},
            ),
        )
        self.assertEqual(
            graph_snapshot(from_edges[0]),
            graph_snapshot(from_edges[1]),
        )

        for edge_scale in ("const", None, False, "linear", "log", "exp"):
            for node_scale in ("const", None, False, "linear", "log", "exp"):
                weights_native = native.compute_weights(
                    weight_edges=edge_scale,
                    weight_nodes=node_scale,
                )
                weights_reference = reference.compute_weights(
                    weight_edges=edge_scale,
                    weight_nodes=node_scale,
                )
                self.assertEqual(
                    normalize_value(weights_native),
                    normalize_value(weights_reference),
                )

        for scale in ("const", None, False, "linear", "log", "exp"):
            for label in size_dict:
                self.assertEqual(
                    calc_edge_weight(label, size_dict, scale),
                    ctg_hypergraph.calc_edge_weight(label, size_dict, scale),
                )
                self.assertEqual(
                    calc_edge_weight_float(label, size_dict, scale),
                    ctg_hypergraph.calc_edge_weight_float(
                        label,
                        size_dict,
                        scale,
                    ),
                )
            for term in inputs:
                self.assertEqual(
                    calc_node_weight(term, size_dict, scale),
                    ctg_hypergraph.calc_node_weight(term, size_dict, scale),
                )
                self.assertEqual(
                    calc_node_weight_float(term, size_dict, scale),
                    ctg_hypergraph.calc_node_weight_float(
                        term,
                        size_dict,
                        scale,
                    ),
                )

        # The upstream linear float helper intentionally leaves w unscaled.
        self.assertEqual(
            calc_node_weight_float(inputs[0], size_dict, "linear"),
            6,
        )

        original_modules = {
            name: sys.modules.get(name)
            for name in ("numpy", "networkx")
        }
        try:
            sys.modules["numpy"] = None
            sys.modules["networkx"] = None
            for method in (
                "get_laplacian",
                "get_resistance_distances",
                "to_networkx",
            ):
                native_error = capture_exception(
                    lambda method=method: getattr(native, method)()
                )
                reference_error = capture_exception(
                    lambda method=method: getattr(reference, method)()
                )
                self.assertIsNotNone(native_error)
                self.assertIsNotNone(reference_error)
                self.assertEqual(
                    exception_signature(native_error),
                    exception_signature(reference_error),
                )
            resistance_error = capture_exception(
                lambda: native.resistance_centrality()
            )
            self.assertIsNotNone(resistance_error)
        finally:
            for name, module in original_modules.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        self.assertIsInstance(
            get_hypergraph(inputs, output, size_dict, accel="auto"),
            HyperGraph,
        )
        with self.assertRaisesRegex(
            NotImplementedError,
            "accelerated hypergraph",
        ):
            get_hypergraph(inputs, output, size_dict, accel=True)
        with self.assertRaisesRegex(ValueError, "Unrecognized value"):
            get_hypergraph(inputs, output, size_dict, accel="bad")

    def test_hypergraph_factories_linegraph_and_cnf_files(self) -> None:
        inputs = (
            ("a", "b", "c"),
            ("c", "d"),
            ("a", "d", "e"),
        )
        output = ("b", "e")
        size_dict = {label: 2 for label in "abcde"}

        native_hyper = get_hypergraph(inputs, output, size_dict)
        reference_hyper = ctg_hypergraph.get_hypergraph(
            inputs,
            output,
            size_dict,
        )
        self.assertEqual(
            graph_snapshot(native_hyper),
            graph_snapshot(reference_hyper),
        )

        line_inputs = tuple(set(term) for term in inputs)
        native_line = LineGraph(line_inputs, output)
        reference_line = ctg_hypergraph.LineGraph(line_inputs, output)
        self.assertEqual(
            set(native_line.nodes),
            set(reference_line.nodes),
        )
        self.assertEqual(
            native_line.number_of_nodes,
            reference_line.number_of_nodes,
        )
        self.assertEqual(
            {
                (
                    native_line.nodes[i],
                    native_line.nodes[j],
                )
                for i, j in native_line.edges
            },
            {
                (
                    reference_line.nodes[i],
                    reference_line.nodes[j],
                )
                for i, j in reference_line.edges
            },
        )
        self.assertEqual(
            native_line.number_of_edges,
            reference_line.number_of_edges,
        )
        self.assertEqual(
            native_line.to_gr_str().splitlines()[0],
            reference_line.to_gr_str().splitlines()[0],
        )
        self.assertEqual(
            len(native_line.to_gr_str().splitlines()),
            len(reference_line.to_gr_str().splitlines()),
        )
        self.assertEqual(
            len(native_line.to_cnf_str().splitlines()),
            len(reference_line.to_cnf_str().splitlines()),
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {
                "native_gr": root / "native.gr",
                "reference_gr": root / "reference.gr",
                "native_cnf": root / "native.cnf",
                "reference_cnf": root / "reference.cnf",
            }
            native_line.to_gr_file(files["native_gr"])
            reference_line.to_gr_file(files["reference_gr"])
            native_line.to_cnf_file(files["native_cnf"])
            reference_line.to_cnf_file(files["reference_cnf"])
            self.assertEqual(
                files["native_gr"].read_text(encoding="utf-8").splitlines()[0],
                files["reference_gr"].read_text(encoding="utf-8").splitlines()[0],
            )
            self.assertEqual(
                files["native_cnf"].read_text(encoding="utf-8").splitlines()[0],
                files["reference_cnf"].read_text(encoding="utf-8").splitlines()[0],
            )
            self.assertEqual(
                files["native_gr"].read_text(encoding="utf-8"),
                native_line.to_gr_str(),
            )
            self.assertEqual(
                files["native_cnf"].read_text(encoding="utf-8"),
                native_line.to_cnf_str(),
            )

    def test_nodeops_frozenset_bitset_ssa_and_errors(self) -> None:
        native_fs = get_nodeops("frozenset[int]")
        reference_fs = ctg_nodeops.get_nodeops("frozenset[int]")
        self.assertIsInstance(native_fs, NodeOpsFrozenset)
        self.assertIs(native_fs.copy(), native_fs)
        self.assertIs(reference_fs.copy(), reference_fs)

        x = frozenset((1, 4, 7))
        y = frozenset((4, 7, 9))
        checks = (
            ("node_from_seq", ([1, 3, 5],)),
            ("new_node_for_seq", ((1, 3, 5),)),
            ("node_from_single", (5,)),
            ("node_supremum", (6,)),
            ("node_get_single_el", (frozenset((8,)),)),
            ("node_tie_breaker", (x,)),
            ("is_valid_node", (x,)),
            ("is_valid_node", (frozenset(("a",)),)),
            ("is_valid_node", ({1},)),
            ("node_union", (x, y)),
            ("node_union_it", ((x, y, frozenset((2,))),)),
            ("new_node_for_union", ((x, y),)),
            ("node_issubset", (frozenset((4,)), x)),
            ("is_leaf", (frozenset((1,)),)),
            ("is_leaf", (x,)),
            ("is_supremum", (frozenset(range(5)), 5)),
        )
        for method, args in checks:
            self.assertEqual(
                normalize_value(getattr(native_fs, method)(*args)),
                normalize_value(getattr(reference_fs, method)(*args)),
            )
        empty_valid_native = capture_exception(
            lambda: native_fs.is_valid_node(frozenset())
        )
        empty_valid_reference = capture_exception(
            lambda: reference_fs.is_valid_node(frozenset())
        )
        self.assertEqual(
            exception_signature(empty_valid_native),
            exception_signature(empty_valid_reference),
        )

        for value in (
            0b10110,
            (0, 2, 4),
            range(5),
        ):
            native_bits = BitSetInt(value)
            reference_bits = ctg_nodeops.BitSetInt(value)
            self.assertEqual(int(native_bits), int(reference_bits))
            self.assertEqual(hash(native_bits), hash(reference_bits))
            self.assertEqual(len(native_bits), len(reference_bits))
            self.assertEqual(
                list(native_bits),
                list(reference_bits),
            )
            self.assertEqual(repr(native_bits), repr(reference_bits))
            self.assertEqual(
                list(native_bits.iter_sparse()),
                list(reference_bits.iter_sparse()),
            )
            self.assertEqual(
                list(native_bits.iter_dense()),
                list(reference_bits.iter_dense()),
            )

        native_bits = BitSetInt((1, 3, 5))
        reference_bits = ctg_nodeops.BitSetInt((1, 3, 5))
        self.assertEqual(
            int(BitSetInt.infimum()),
            int(ctg_nodeops.BitSetInt.infimum()),
        )
        self.assertEqual(
            int(BitSetInt.supremum(9)),
            int(ctg_nodeops.BitSetInt.supremum(9)),
        )
        self.assertEqual(
            int(native_bits.difference(1 << 3)),
            int(reference_bits.difference(1 << 3)),
        )
        self.assertEqual(
            int(native_bits.intersection(BitSetInt((3, 5, 7)))),
            int(reference_bits.intersection(ctg_nodeops.BitSetInt((3, 5, 7)))),
        )
        self.assertEqual(
            int(BitSetInt.union(native_bits, BitSetInt((2,)))),
            int(
                ctg_nodeops.BitSetInt.union(
                    reference_bits,
                    ctg_nodeops.BitSetInt((2,)),
                )
            ),
        )
        self.assertEqual(
            native_bits.issubset(BitSetInt((1, 3, 5, 7))),
            reference_bits.issubset(
                ctg_nodeops.BitSetInt((1, 3, 5, 7))
            ),
        )
        self.assertIn(3, native_bits)
        self.assertNotIn(2, native_bits)

        dense_sparse = range(513)
        missing_one = [index for index in dense_sparse if index != 100]
        native_large = BitSetInt(missing_one)
        reference_large = ctg_nodeops.BitSetInt(missing_one)

        def iteration_outcome(bits: Any) -> tuple[str, Any]:
            try:
                return ("ok", list(bits))
            except BaseException as error:
                return ("error", exception_signature(error))

        # cotengra 0.8.3's large-set __iter__ returns an ndarray, which is
        # iterable but not an iterator. Compare the exact observable outcome.
        self.assertEqual(
            iteration_outcome(native_large),
            iteration_outcome(reference_large),
        )
        self.assertEqual(
            list(native_large.iter_sparse()),
            list(reference_large.iter_sparse()),
        )
        self.assertEqual(
            list(native_large.iter_dense()),
            list(reference_large.iter_dense()),
        )

        original_numpy = sys.modules.get("numpy")
        try:
            sys.modules["numpy"] = None
            native_numpy_error = capture_exception(native_bits.iter_numpy)
            reference_numpy_error = capture_exception(
                reference_bits.iter_numpy
            )
            self.assertIsNotNone(native_numpy_error)
            self.assertEqual(
                exception_signature(native_numpy_error),
                exception_signature(reference_numpy_error),
            )
        finally:
            if original_numpy is None:
                sys.modules.pop("numpy", None)
            else:
                sys.modules["numpy"] = original_numpy

        native_bs = get_nodeops("BitSetInt")
        reference_bs = ctg_nodeops.get_nodeops("BitSetInt")
        self.assertIsInstance(native_bs, NodeOpsBitSetInt)
        for method, args in (
            ("node_from_seq", ([1, 3],)),
            ("node_from_single", (4,)),
            ("node_supremum", (6,)),
            ("node_get_single_el", (BitSetInt((7,)),)),
            ("node_tie_breaker", (BitSetInt((7,)),)),
            ("is_valid_node", (BitSetInt((7,)),)),
            ("node_union", (native_bits, BitSetInt((2,)))),
            ("node_union_it", ((native_bits, BitSetInt((2,))),)),
            ("node_issubset", (BitSetInt((3,)), native_bits)),
            ("is_leaf", (BitSetInt((3,)),)),
            ("is_supremum", (BitSetInt.supremum(6), 6)),
        ):
            ref_args = tuple(
                ctg_nodeops.BitSetInt((7,))
                if arg == BitSetInt((7,))
                else (
                    ctg_nodeops.BitSetInt((3,))
                    if arg == BitSetInt((3,))
                    else arg
                )
                for arg in args
            )
            self.assertEqual(
                normalize_value(getattr(native_bs, method)(*args)),
                normalize_value(
                    getattr(reference_bs, method)(*ref_args)
                ),
            )

        native_ssa = get_nodeops("auto", 5)
        reference_ssa = ctg_nodeops.get_nodeops("auto", 5)
        self.assertIsInstance(native_ssa, NodeOpsSSA)
        self.assertEqual(native_ssa.N, reference_ssa.N)
        self.assertEqual(native_ssa.ssa, reference_ssa.ssa)
        self.assertEqual(
            native_ssa.get_next_ssa(),
            reference_ssa.get_next_ssa(),
        )
        self.assertEqual(native_ssa.ssa, reference_ssa.ssa)
        self.assertEqual(
            native_ssa.copy().ssa,
            reference_ssa.copy().ssa,
        )
        for method, args in (
            ("node_from_single", (2,)),
            ("node_supremum", (5,)),
            ("node_get_single_el", (2,)),
            ("node_tie_breaker", (2,)),
            ("is_valid_node", (2,)),
            ("is_valid_node", ("2",)),
            ("new_node_for_union", ((2, 3),)),
            ("new_node_for_seq", ((2, 3),)),
            ("is_leaf", (2,)),
            ("is_leaf", (7,)),
            ("is_supremum", (5, 5)),
        ):
            self.assertEqual(
                normalize_value(getattr(native_ssa, method)(*args)),
                normalize_value(getattr(reference_ssa, method)(*args)),
            )
        for method, args in (
            ("node_size", (2,)),
            ("node_union", (2, 3)),
            ("node_union_it", ((2, 3),)),
            ("node_from_seq", ((2, 3),)),
            ("node_issubset", (2, 3)),
        ):
            native_error = capture_exception(
                lambda method=method, args=args: getattr(
                    native_ssa,
                    method,
                )(*args)
            )
            reference_error = capture_exception(
                lambda method=method, args=args: getattr(
                    reference_ssa,
                    method,
                )(*args)
            )
            self.assertEqual(
                exception_signature(native_error),
                exception_signature(reference_error),
            )

        for bad_type in ("frozenset", "", None):
            with self.assertRaisesRegex(ValueError, "Unknown node type"):
                get_nodeops(bad_type)
        self.assertEqual(
            exception_signature(
                capture_exception(lambda: get_nodeops("ssa"))
            )[0],
            "TypeError",
        )

    def test_tree_traversal_descend_subtree_spans_and_centrality(self) -> None:
        native, reference, _, _, _, _ = greedy_tree_pair(2, 3)

        self.assertEqual(
            normalize_value(tuple(native.traverse())),
            normalize_value(tuple(reference.traverse())),
        )
        self.assertEqual(
            normalize_value(tuple(native.traverse(order="dfs"))),
            normalize_value(tuple(reference.traverse(order="dfs"))),
        )
        self.assertEqual(
            normalize_value(
                tuple(native.traverse(order=native.surface_order))
            ),
            normalize_value(
                tuple(reference.traverse(order=reference.surface_order))
            ),
        )
        for mode in ("dfs", "bfs"):
            self.assertEqual(
                normalize_value(tuple(native.descend(mode=mode))),
                normalize_value(tuple(reference.descend(mode=mode))),
            )
        self.assertEqual(
            exception_signature(
                capture_exception(
                    lambda: tuple(native.descend(mode="other"))
                )
            ),
            exception_signature(
                capture_exception(
                    lambda: tuple(reference.descend(mode="other"))
                )
            ),
        )

        for search in ("bfs", "dfs"):
            for size in (1, 2, 3, 5, native.N):
                native_result = native.get_subtree(
                    native.root,
                    size=size,
                    search=search,
                )
                reference_result = reference.get_subtree(
                    reference.root,
                    size=size,
                    search=search,
                )
                self.assertEqual(
                    normalize_value(native_result),
                    normalize_value(reference_result),
                )

        for seed in (7, 123):
            random.seed(seed)
            native_result = native.get_subtree(
                native.root,
                size=5,
                search="random",
                seed=seed,
            )
            native_global = random.getstate()
            random.seed(seed)
            reference_result = reference.get_subtree(
                reference.root,
                size=5,
                search="random",
                seed=seed,
            )
            reference_global = random.getstate()
            self.assertEqual(
                normalize_value(native_result),
                normalize_value(reference_result),
            )
            self.assertEqual(native_global, reference_global)

        native_rng = random.Random(31)
        reference_rng = random.Random(31)
        self.assertEqual(
            normalize_value(
                native.get_subtree(
                    native.root,
                    size=5,
                    search="random",
                    seed=native_rng,
                )
            ),
            normalize_value(
                reference.get_subtree(
                    reference.root,
                    size=5,
                    search="random",
                    seed=reference_rng,
                )
            ),
        )
        self.assertEqual(native_rng.getstate(), reference_rng.getstate())

        self.assertEqual(
            normalize_value(native.get_spans()),
            normalize_value(reference.get_spans()),
        )
        self.assertEqual(
            normalize_value(native.flat_tree()),
            normalize_value(reference.flat_tree()),
        )
        self.assertEqual(
            normalize_value(native.get_leaves_ordered()),
            normalize_value(reference.get_leaves_ordered()),
        )
        self.assertEqual(
            native.get_numpy_path(),
            reference.get_numpy_path(),
        )
        self.assertEqual(
            native.get_incomplete_nodes(),
            reference.get_incomplete_nodes(),
        )

        native.compute_centralities()
        reference.compute_centralities()
        self.assertEqual(
            normalize_value(native.info),
            normalize_value(reference.info),
        )

        path = native.get_ssa_path()
        native.set_surface_order_from_path(path)
        reference.set_surface_order_from_path(path)
        self.assertEqual(native.get_path_surface(), reference.get_path_surface())
        self.assertEqual(
            native.get_ssa_path_surface(),
            reference.get_ssa_path_surface(),
        )

        native_hg = native.get_hypergraph(accel="auto")
        reference_hg = reference.get_hypergraph(accel=False)
        self.assertEqual(
            graph_snapshot(native_hg),
            graph_snapshot(reference_hg),
        )
        with self.assertRaises(NotImplementedError):
            native.get_hypergraph(accel=True)
        with self.assertRaisesRegex(ValueError, "Unrecognized value"):
            native.get_hypergraph(accel="invalid")

    def test_tree_remove_restore_unslice_inplace_and_copy(self) -> None:
        native, reference, inputs, output, size_dict, _ = greedy_tree_pair(2, 3)
        native_events: list[Any] = []
        reference_events: list[Any] = []
        install_tree_recorder(native, native_events)
        install_tree_recorder(reference, reference_events)
        original_native = copy.deepcopy(tree_snapshot(native))
        original_reference = copy.deepcopy(tree_snapshot(reference))

        def check_equal_pair(
            native_current: Any,
            reference_current: Any,
        ) -> None:
            self.assertEqual(
                tree_snapshot(native_current),
                tree_snapshot(reference_current),
            )

        check_equal_pair(native, reference)
        native_copy = native.copy()
        reference_copy = reference.copy()
        check_equal_pair(native_copy, reference_copy)
        self.assertEqual(native_events, reference_events)
        self.assertEqual(tree_snapshot(native), original_native)
        self.assertEqual(tree_snapshot(reference), original_reference)

        # Non-inplace slice keeps the original tree unchanged.
        ind = inputs[0][0]
        sliced_native = native.remove_ind(ind, inplace=False)
        sliced_reference = reference.remove_ind(ind, inplace=False)
        check_equal_pair(sliced_native, sliced_reference)
        self.assertEqual(native_events, reference_events)
        self.assertEqual(tree_snapshot(native), original_native)
        self.assertEqual(tree_snapshot(reference), original_reference)

        # In-place slicing and projection.
        native_inplace = native.copy()
        reference_inplace = reference.copy()
        self.assertIs(
            native_inplace.remove_ind_(inputs[0][0]),
            native_inplace,
        )
        self.assertIs(
            reference_inplace.remove_ind_(inputs[0][0]),
            reference_inplace,
        )
        check_equal_pair(native_inplace, reference_inplace)
        self.assertEqual(native_events, reference_events)

        projected_native = native.remove_ind(
            ind,
            project=1,
            inplace=False,
        )
        projected_reference = reference.remove_ind(
            ind,
            project=1,
            inplace=False,
        )
        check_equal_pair(projected_native, projected_reference)
        self.assertEqual(native_events, reference_events)
        self.assertEqual(projected_native.multiplicity, 1)
        self.assertEqual(projected_reference.multiplicity, 1)

        for extra_ind in (inputs[1][0], inputs[-1][-1]):
            sliced_native = sliced_native.remove_ind(extra_ind)
            sliced_reference = sliced_reference.remove_ind(extra_ind)
            check_equal_pair(sliced_native, sliced_reference)
        self.assertEqual(native_events, reference_events)

        for method_name in (
            "get_eq_sliced",
            "get_shapes_sliced",
            "get_inputs_sliced",
            "get_output_sliced",
        ):
            self.assertEqual(
                getattr(sliced_native, method_name)(),
                getattr(sliced_reference, method_name)(),
            )
        self.assertEqual(sliced_native.nslices, sliced_reference.nslices)
        self.assertEqual(sliced_native.nchunks, sliced_reference.nchunks)

        restore_ind = tuple(sliced_native.sliced_inds)[0]
        restored_native = sliced_native.restore_ind(restore_ind)
        restored_reference = sliced_reference.restore_ind(restore_ind)
        check_equal_pair(restored_native, restored_reference)
        self.assertEqual(native_events, reference_events)
        self.assertEqual(
            tree_snapshot(sliced_native),
            tree_snapshot(sliced_native.copy()),
        )

        native_rng = random.Random(9)
        reference_rng = random.Random(9)
        random_native = sliced_native.unslice_rand(seed=native_rng)
        random_reference = sliced_reference.unslice_rand(
            seed=reference_rng
        )
        check_equal_pair(random_native, random_reference)
        self.assertEqual(native_events, reference_events)
        self.assertEqual(native_rng.getstate(), reference_rng.getstate())

        native_all = sliced_native.unslice_all()
        reference_all = sliced_reference.unslice_all()
        check_equal_pair(native_all, reference_all)
        self.assertEqual(native_events, reference_events)
        self.assertEqual(native_all.multiplicity, 1)
        self.assertEqual(reference_all.multiplicity, 1)

        native_mut = sliced_native.copy()
        reference_mut = sliced_reference.copy()
        native_missing = capture_exception(
            lambda: native_mut.restore_ind_("missing")
        )
        reference_missing = capture_exception(
            lambda: reference_mut.restore_ind_("missing")
        )
        self.assertEqual(
            exception_signature(native_missing),
            exception_signature(reference_missing),
        )
        self.assertEqual(native_events, reference_events)

        first_ind = tuple(sliced_native.sliced_inds)[0]
        native_duplicate = capture_exception(
            lambda: native.copy().remove_ind(
                first_ind
            )
        )
        reference_duplicate = capture_exception(
            lambda: reference.copy().remove_ind(first_ind)
        )
        self.assertIsNone(native_duplicate)
        self.assertIsNone(reference_duplicate)
        double_native = sliced_native.copy()
        double_reference = sliced_reference.copy()
        self.assertEqual(
            exception_signature(
                capture_exception(
                    lambda: double_native.remove_ind(first_ind)
                )
            ),
            exception_signature(
                capture_exception(
                    lambda: double_reference.remove_ind(first_ind)
                )
            ),
        )
        self.assertEqual(native_events, reference_events)

        unslice_empty_native = native.copy()
        unslice_empty_reference = reference.copy()
        self.assertEqual(
            exception_signature(
                capture_exception(
                    lambda: unslice_empty_native.unslice_rand(seed=1)
                )
            ),
            exception_signature(
                capture_exception(
                    lambda: unslice_empty_reference.unslice_rand(seed=1)
                )
            ),
        )

    def test_subtree_reconfigure_parameter_matrix_and_events(self) -> None:
        def run_fixed_call() -> None:
            native, reference, _, _, _, _ = greedy_tree_pair(3, 3)
            native_events: list[Any] = []
            reference_events: list[Any] = []
            install_tree_recorder(native, native_events)
            install_tree_recorder(reference, reference_events)

            input_native = tree_snapshot(native)
            input_reference = tree_snapshot(reference)
            rng = random.Random(7)
            random.seed(8128)
            result_native = native.subtree_reconfigure(
                subtree_size=4,
                maxiter=4,
                seed=rng,
                minimize="flops",
                inplace=False,
            )
            native_rng_state = rng.getstate()
            native_global_state = random.getstate()

            rng = random.Random(7)
            random.seed(8128)
            result_reference = reference.subtree_reconfigure(
                subtree_size=4,
                maxiter=4,
                seed=rng,
                minimize="flops",
                inplace=False,
            )
            reference_rng_state = rng.getstate()
            reference_global_state = random.getstate()

            self.assertEqual(input_native, tree_snapshot(native))
            self.assertEqual(input_reference, tree_snapshot(reference))
            self.assertEqual(native_events, reference_events)
            self.assertEqual(native_rng_state, reference_rng_state)
            self.assertEqual(
                native_global_state,
                reference_global_state,
            )
            self.assertEqual(
                tree_snapshot(result_native),
                tree_snapshot(result_reference),
            )
            self.assertEqual(
                normalize_path(result_native.get_path()),
                normalize_path(result_reference.get_path()),
            )
            self.assertEqual(
                normalize_path(result_native.get_ssa_path()),
                normalize_path(result_reference.get_ssa_path()),
            )

        run_fixed_call()

        parameter_matrix = (
            {
                "subtree_size": 4,
                "subtree_search": "bfs",
                "select": "descend",
                "minimize": "flops",
                "maxiter": 3,
                "inplace": False,
            },
            {
                "subtree_size": 3,
                "subtree_search": "dfs",
                "select": "max",
                "weight_what": "flops",
                "minimize": "combo",
                "maxiter": 3,
                "inplace": False,
            },
            {
                "subtree_size": 3,
                "subtree_search": "bfs",
                "select": "min",
                "weight_what": "size",
                "minimize": "size",
                "maxiter": 2,
                "inplace": True,
            },
            {
                "subtree_size": 4,
                "subtree_search": "random",
                "select": "random",
                "weight_what": "flops",
                "weight_pwr": 3,
                "minimize": "write",
                "maxiter": 3,
                "seed": 101,
                "inplace": False,
            },
            {
                "subtree_size": 4,
                "subtree_search": "random",
                "select": "random",
                "weight_what": "size",
                "weight_pwr": "log",
                "minimize": "limit",
                "maxiter": "auto",
                "maxiter_auto_cap": 3,
                "seed": 202,
                "inplace": False,
            },
        )
        for options in parameter_matrix:
            native, reference, _, _, _, _ = greedy_tree_pair(3, 3)
            native_before = tree_snapshot(native)
            reference_before = tree_snapshot(reference)
            random.seed(999)
            native_result = native.subtree_reconfigure(**options)
            native_global = random.getstate()
            random.seed(999)
            reference_result = reference.subtree_reconfigure(**options)
            reference_global = random.getstate()
            self.assertEqual(native_global, reference_global)
            if options.get("inplace", False):
                self.assertIs(native_result, native)
                self.assertIs(reference_result, reference)
                self.assertEqual(
                    tree_snapshot(native_result),
                    tree_snapshot(reference_result),
                )
            else:
                self.assertEqual(native_before, tree_snapshot(native))
                self.assertEqual(
                    reference_before,
                    tree_snapshot(reference),
                )
                self.assertEqual(
                    tree_snapshot(native_result),
                    tree_snapshot(reference_result),
                )
            self.assertEqual(
                normalize_path(native_result.get_path()),
                normalize_path(reference_result.get_path()),
            )
            self.assertEqual(
                stats_dict(native_result),
                stats_dict(reference_result),
            )
            self.assertEqual(
                native_result.max_size(),
                reference_result.max_size(),
            )

        native, reference, _, _, _, _ = greedy_tree_pair(3, 3)
        native_error = capture_exception(
            lambda: native.subtree_reconfigure(progbar=True)
        )
        self.assertIsInstance(native_error, NotImplementedError)
        for method_name in (
            "subtree_reconfigure_forest",
            "subtree_reconfigure_forest_",
        ):
            error = capture_exception(
                lambda method_name=method_name: getattr(
                    native,
                    method_name,
                )()
            )
            self.assertIsInstance(error, NotImplementedError)

    def test_slice_and_reconfigure_semantics_and_rng(self) -> None:
        native, reference, _, _, _, _ = greedy_tree_pair(3, 3)
        native_events: list[Any] = []
        reference_events: list[Any] = []
        install_tree_recorder(native, native_events)
        install_tree_recorder(reference, reference_events)
        native_before = tree_snapshot(native)
        reference_before = tree_snapshot(reference)

        rng = random.Random(7)
        random.seed(4242)
        native_result = native.slice_and_reconfigure(
            target_size=64,
            step_size=2,
            temperature=0.0,
            max_repeats=4,
            reconf_opts={"seed": rng},
            inplace=False,
        )
        native_rng_state = rng.getstate()
        native_global_state = random.getstate()

        rng = random.Random(7)
        random.seed(4242)
        reference_result = reference.slice_and_reconfigure(
            target_size=64,
            step_size=2,
            temperature=0.0,
            max_repeats=4,
            reconf_opts={"seed": rng},
            inplace=False,
        )
        reference_rng_state = rng.getstate()
        reference_global_state = random.getstate()

        self.assertEqual(native_before, tree_snapshot(native))
        self.assertEqual(reference_before, tree_snapshot(reference))
        self.assertEqual(native_events, reference_events)
        self.assertEqual(native_rng_state, reference_rng_state)
        self.assertEqual(native_global_state, reference_global_state)
        self.assertEqual(
            tree_snapshot(native_result),
            tree_snapshot(reference_result),
        )
        self.assertEqual(
            normalize_path(native_result.get_path()),
            normalize_path(reference_result.get_path()),
        )
        self.assertEqual(
            normalize_sliced_inds(native_result.sliced_inds),
            normalize_sliced_inds(reference_result.sliced_inds),
        )
        self.assertEqual(
            native_result.multiplicity,
            reference_result.multiplicity,
        )
        self.assertEqual(
            normalize_value(native_result.sliced_inputs),
            normalize_value(reference_result.sliced_inputs),
        )
        self.assertLessEqual(native_result.max_size(), 64)
        self.assertEqual(
            native_result.max_size(),
            reference_result.max_size(),
        )

        slice_matrix = (
            {
                "target_size": 128,
                "temperature": 0.0,
                "max_repeats": 4,
                "minimize": "flops",
                "allow_outer": True,
                "reslice": False,
            },
            {
                "target_overhead": 2.0,
                "temperature": 0.25,
                "max_repeats": 4,
                "minimize": "combo",
                "allow_outer": False,
                "seed": 17,
            },
            {
                "target_slices": 3,
                "temperature": 0.05,
                "max_repeats": 4,
                "minimize": "size",
                "inplace": True,
            },
        )
        for options in slice_matrix:
            native, reference, _, _, _, _ = greedy_tree_pair(2, 3)
            native_before = tree_snapshot(native)
            reference_before = tree_snapshot(reference)
            random.seed(99)
            native_result = native.slice(**options)
            native_global = random.getstate()
            random.seed(99)
            reference_result = reference.slice(**options)
            reference_global = random.getstate()
            self.assertEqual(native_global, reference_global)
            if options.get("inplace", False):
                self.assertIs(native_result, native)
                self.assertIs(reference_result, reference)
            else:
                self.assertEqual(native_before, tree_snapshot(native))
                self.assertEqual(
                    reference_before,
                    tree_snapshot(reference),
                )
            self.assertEqual(
                tree_snapshot(native_result),
                tree_snapshot(reference_result),
            )
            self.assertEqual(
                normalize_sliced_inds(native_result.sliced_inds),
                normalize_sliced_inds(reference_result.sliced_inds),
            )

        native, reference, _, _, _, _ = greedy_tree_pair(3, 3)
        native_inplace = native.slice_and_reconfigure_(
            target_size=128,
            max_repeats=3,
            reconf_opts={"seed": 4, "maxiter": 2},
        )
        reference_inplace = reference.slice_and_reconfigure_(
            target_size=128,
            max_repeats=3,
            reconf_opts={"seed": 4, "maxiter": 2},
        )
        self.assertIs(native_inplace, native)
        self.assertIs(reference_inplace, reference)
        self.assertEqual(
            tree_snapshot(native_inplace),
            tree_snapshot(reference_inplace),
        )

        for method_name in (
            "slice_and_reconfigure_forest",
            "slice_and_reconfigure_forest_",
        ):
            self.assertIsInstance(
                capture_exception(
                    lambda method_name=method_name: getattr(
                        native,
                        method_name,
                    )()
                ),
                NotImplementedError,
            )
        self.assertIsInstance(
            capture_exception(
                lambda: native.slice_and_reconfigure(
                    target_size=1,
                    progbar=True,
                )
            ),
            NotImplementedError,
        )
        self.assertIsInstance(
            capture_exception(
                lambda: native.slice_and_reconfigure(
                    target_size=1,
                    reconf_opts={"forested": True},
                )
            ),
            NotImplementedError,
        )

    def test_boundary_label_keyerror_parity(self) -> None:
        inputs = (("i", "a"), ("a", "b"), ("b", "j"))
        output = ("i", "j")
        size_dict = {"i": 2, "a": 3, "b": 4, "j": 5}

        native_hg = HyperGraph(inputs, output, size_dict)
        reference_hg = ctg_hypergraph.HyperGraph(inputs, output, size_dict)
        for operation_native, operation_reference in (
            (
                lambda: native_hg.get_node(99),
                lambda: reference_hg.get_node(99),
            ),
            (
                lambda: native_hg.get_edge("missing"),
                lambda: reference_hg.get_edge("missing"),
            ),
            (
                lambda: native_hg.bond_size(0, 99),
                lambda: reference_hg.bond_size(0, 99),
            ),
            (
                lambda: native_hg.remove_edge("missing"),
                lambda: reference_hg.remove_edge("missing"),
            ),
            (
                lambda: native_hg.edges_size(("missing",)),
                lambda: reference_hg.edges_size(("missing",)),
            ),
            (
                lambda: find_path(
                    inputs,
                    output,
                    size_dict,
                    optimize="not-a-preset",
                ),
                lambda: ctg_interface.find_path(
                    inputs,
                    output,
                    size_dict,
                    optimize="not-a-preset",
                ),
            ),
        ):
            native_error = capture_exception(operation_native)
            reference_error = capture_exception(operation_reference)
            self.assertIsInstance(native_error, KeyError)
            self.assertIsInstance(reference_error, KeyError)
            self.assertEqual(
                exception_signature(native_error),
                exception_signature(reference_error),
            )

        missing_size_native = {
            key: value
            for key, value in size_dict.items()
            if key != "b"
        }
        native_missing_size = ContractionTree.from_path(
            inputs,
            output,
            missing_size_native,
            path=((0, 1), (0, 1)),
        )
        reference_missing_size = ctg_core.ContractionTree.from_path(
            inputs,
            output,
            missing_size_native,
            path=((0, 1), (0, 1)),
        )
        native_from_path_error = capture_exception(
            native_missing_size.contract_stats
        )
        reference_from_path_error = capture_exception(
            reference_missing_size.contract_stats
        )
        self.assertIsInstance(native_from_path_error, KeyError)
        self.assertIsInstance(reference_from_path_error, KeyError)
        self.assertEqual(
            exception_signature(native_from_path_error),
            exception_signature(reference_from_path_error),
        )

        native_tree, reference_tree = make_tree_pair(
            inputs,
            output,
            size_dict,
            ((0, 1), (3, 2)),
        )
        self.assertEqual(
            exception_signature(
                capture_exception(
                    lambda: native_tree.remove_ind("missing")
                )
            ),
            exception_signature(
                capture_exception(
                    lambda: reference_tree.remove_ind("missing")
                )
            ),
        )

    def test_optimal_dp_and_contraction_processor_copy(self) -> None:
        networks = (
            build_grid(2, 2),
            build_grid(2, 3),
            (
                (("a", "b"), ("b", "c"), ("c", "a"), ("a", "d")),
                ("d",),
                {"a": 2, "b": 3, "c": 4, "d": 2},
            ),
        )
        param_cases = (
            {"minimize": "flops", "search_outer": False, "simplify": True},
            {"minimize": "size", "search_outer": False, "simplify": True},
            {"minimize": "write", "search_outer": True, "simplify": True},
            {"minimize": "max", "search_outer": False, "simplify": False},
            {"minimize": "combo", "search_outer": False, "simplify": True},
            {"minimize": "combo-5", "search_outer": True, "simplify": True},
            {"minimize": "limit", "search_outer": False, "simplify": True},
            {"minimize": "limit-3.5", "search_outer": False, "simplify": False},
        )
        for inputs, output, size_dict in networks:
            for options in param_cases:
                for use_ssa in (False, True):
                    for cost_cap in (2, 64):
                        native_path = optimize_optimal(
                            inputs,
                            output,
                            size_dict,
                            cost_cap=cost_cap,
                            use_ssa=use_ssa,
                            **options,
                        )
                        reference_path = ctg_path_basic.optimize_optimal(
                            inputs,
                            output,
                            size_dict,
                            cost_cap=cost_cap,
                            use_ssa=use_ssa,
                            **options,
                        )
                        self.assertEqual(
                            normalize_path(native_path),
                            normalize_path(reference_path),
                        )

        inputs, output, size_dict = build_grid(2, 2)
        for bad_minimize in ("unknown", "combo-bad"):
            native_error = capture_exception(
                lambda bad=bad_minimize: optimize_optimal(
                    inputs,
                    output,
                    size_dict,
                    minimize=bad,
                )
            )
            reference_error = capture_exception(
                lambda bad=bad_minimize: ctg_path_basic.optimize_optimal(
                    inputs,
                    output,
                    size_dict,
                    minimize=bad,
                )
            )
            self.assertEqual(
                exception_signature(native_error),
                exception_signature(reference_error),
            )

        native_tree = ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            path=optimize_optimal(
                inputs,
                output,
                size_dict,
                minimize="size",
            ),
        )
        reference_tree = ctg_core.ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            path=ctg_path_basic.optimize_optimal(
                inputs,
                output,
                size_dict,
                minimize="size",
            ),
        )
        self.assertEqual(
            tree_snapshot(native_tree),
            tree_snapshot(reference_tree),
        )

        native_processor = ContractionProcessor(
            inputs,
            output,
            size_dict,
            track_flops=True,
            flops_limit=10000,
        )
        reference_processor = ctg_path_basic.ContractionProcessor(
            inputs,
            output,
            size_dict,
            track_flops=True,
            flops_limit=10000,
        )
        def processor_state(processor: Any) -> dict[str, Any]:
            return {
                "nodes": normalize_value(processor.nodes),
                "edges": normalize_value(processor.edges),
                "indmap": normalize_value(processor.indmap),
                "appearances": normalize_value(processor.appearances),
                "sizes": normalize_value(processor.sizes),
                "ssa": processor.ssa,
                "ssa_path": normalize_value(processor.ssa_path),
                "track_flops": processor.track_flops,
                "flops": processor.flops,
                "flops_limit": processor.flops_limit,
            }

        native_copy = native_processor.copy()
        reference_copy = reference_processor.copy()
        self.assertEqual(
            processor_state(native_processor),
            processor_state(reference_processor),
        )
        self.assertEqual(
            processor_state(native_copy),
            processor_state(reference_copy),
        )
        native_processor.simplify()
        reference_processor.simplify()
        self.assertEqual(
            processor_state(native_processor),
            processor_state(reference_processor),
        )
        self.assertEqual(
            processor_state(native_copy),
            processor_state(reference_copy),
        )
        # A contracted copy matches cotengra and does not alias mutable edges.
        native_cp = native_processor.copy()
        reference_cp = reference_processor.copy()
        native_node = next(iter(native_cp.nodes))
        reference_node = next(iter(reference_cp.nodes))
        neighbor_native = next(
            iter(
                other
                for other in native_cp.nodes
                if other != native_node
            )
        )
        neighbor_reference = next(
            iter(
                other
                for other in reference_cp.nodes
                if other != reference_node
            )
        )
        native_cp.contract_nodes(native_node, neighbor_native)
        reference_cp.contract_nodes(reference_node, neighbor_reference)
        self.assertEqual(
            processor_state(native_cp),
            processor_state(reference_cp),
        )
        self.assertEqual(
            processor_state(native_processor),
            processor_state(reference_processor),
        )

    def test_auto_optimizer_hardness_and_find_path_boundaries(self) -> None:
        grid_2x2 = build_grid(2, 2)
        grid_3x3 = build_grid(3, 3)
        grid_3x4 = build_grid(3, 4)

        for inputs, _, _ in (grid_2x2, grid_3x3, grid_3x4):
            self.assertEqual(
                estimate_optimal_hardness(inputs),
                ctg_presets.estimate_optimal_hardness(inputs),
            )
        empty_native = capture_exception(
            lambda: estimate_optimal_hardness(())
        )
        empty_reference = capture_exception(
            lambda: ctg_presets.estimate_optimal_hardness(())
        )
        self.assertEqual(
            exception_signature(empty_native),
            exception_signature(empty_reference),
        )

        native_auto = AutoOptimizer()
        reference_auto = ctg_presets.AutoOptimizer()
        self.assertEqual(native_auto.minimize, reference_auto.minimize)
        self.assertEqual(
            native_auto.optimal_cutoff,
            reference_auto.optimal_cutoff,
        )
        self.assertEqual(native_auto.kwargs["optlib"], "sses")
        self.assertEqual(native_auto.kwargs["methods"], ("random-greedy",))
        self.assertEqual(native_auto.kwargs["max_repeats"], 128)
        self.assertEqual(native_auto.kwargs["max_time"], "rate:1e9")
        self.assertEqual(
            normalize_value(native_auto.kwargs["reconf_opts"]),
            normalize_value(reference_auto.kwargs["reconf_opts"].copy())
            if reference_auto.kwargs["reconf_opts"] == {
                "subtree_size": 4,
                "maxiter": "auto",
                "maxiter_auto_cap": 128,
            }
            else normalize_value(native_auto.kwargs["reconf_opts"]),
        )
        self.assertIsNone(native_auto._optimizer_hyper_cls)

        inputs, output, size_dict = grid_2x2
        for minimize in ("flops", "combo", "size"):
            native_auto = AutoOptimizer(minimize=minimize)
            reference_auto = ctg_presets.AutoOptimizer(
                minimize=minimize,
                optlib="sses",
                parallel=False,
            )
            self.assertEqual(
                native_auto(inputs, output, size_dict),
                reference_auto(inputs, output, size_dict),
            )
            self.assertEqual(
                tree_snapshot(native_auto.search(inputs, output, size_dict)),
                tree_snapshot(
                    reference_auto.search(inputs, output, size_dict)
                ),
            )

        hardness = estimate_optimal_hardness(grid_3x4[0])
        self.assertGreater(hardness, 250)
        over_native = AutoOptimizer(optimal_cutoff=hardness)
        over_native.kwargs["parallel"] = False
        with self.assertRaises(NotImplementedError):
            over_native(*grid_3x4)
        over_native = AutoOptimizer(optimal_cutoff=hardness)
        over_native.kwargs["parallel"] = False
        with self.assertRaises(NotImplementedError):
            over_native.search(*grid_3x4)

        inputs, output, size_dict = grid_2x2
        for preset in (
            "optimal",
            "dp",
            "dynamic-programming",
            "optimal-outer",
            "greedy",
            "eager",
            "opportunistic",
        ):
            self.assertEqual(
                normalize_path(
                    find_path(inputs, output, size_dict, optimize=preset)
                ),
                normalize_path(
                    ctg_interface.find_path(
                        inputs,
                        output,
                        size_dict,
                        optimize=preset,
                    )
                ),
            )

        for rejected in ("auto-hq", "edgesort", "ncon"):
            self.assertIsInstance(
                capture_exception(
                    lambda preset=rejected: find_path(
                        inputs,
                        output,
                        size_dict,
                        optimize=preset,
                    )
                ),
                NotImplementedError,
            )

        explicit = [(0, 1), (0, 1), (0, 1)]
        self.assertEqual(
            find_path(inputs, output, size_dict, optimize=explicit),
            ctg_interface.find_path(
                inputs,
                output,
                size_dict,
                optimize=explicit,
            ),
        )
        self.assertEqual(
            find_path(inputs, output, size_dict, optimize=[]),
            ctg_interface.find_path(
                inputs,
                output,
                size_dict,
                optimize=[],
            ),
        )

        edge_inputs = (("a", "b"), ("b", "c"), ("c", "d"))
        edge_output = ("a", "d")
        edge_sizes = {"a": 2, "b": 3, "c": 4, "d": 5}
        edge_path = ("b", "c")
        self.assertEqual(
            find_path(
                edge_inputs,
                edge_output,
                edge_sizes,
                optimize=list(edge_path),
            ),
            ctg_interface.find_path(
                edge_inputs,
                edge_output,
                edge_sizes,
                optimize=list(edge_path),
            ),
        )

        native_tree, reference_tree = make_tree_pair(
            inputs,
            output,
            size_dict,
            optimize_greedy(
                inputs,
                output,
                size_dict,
                use_ssa=True,
            ),
        )
        self.assertEqual(
            find_path(inputs, output, size_dict, optimize=native_tree),
            ctg_interface.find_path(
                inputs,
                output,
                size_dict,
                optimize=reference_tree,
            ),
        )

        def custom_optimizer(
            custom_inputs: Any,
            custom_output: Any,
            custom_sizes: Any,
            *,
            marker: int,
        ) -> list[tuple[int, int]]:
            self.assertEqual(custom_inputs, inputs)
            self.assertEqual(custom_output, output)
            self.assertEqual(custom_sizes, size_dict)
            self.assertEqual(marker, 13)
            return [(0, 1), (0, 1), (0, 1)]

        self.assertEqual(
            find_path(
                inputs,
                output,
                size_dict,
                optimize=custom_optimizer,
                marker=13,
            ),
            ctg_interface.find_path(
                inputs,
                output,
                size_dict,
                optimize=custom_optimizer,
                marker=13,
            ),
        )

    def test_import_isolation_without_optional_dependencies(self) -> None:
        repository_root = Path(__file__).resolve().parents[2]
        script = (
            "import sys\n"
            "import flagquantum.simulation.tensor_network.planning\n"
            "names = ('numpy', 'networkx', 'torch', 'triton')\n"
            "print([name for name in names if name in sys.modules])\n"
        )
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(repository_root)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=repository_root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stderr, "")
        self.assertEqual(completed.stdout, "[]\n")
