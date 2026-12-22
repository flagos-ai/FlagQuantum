"""Strict differential tests against cotengra 0.8.3.

Every reference result in this module is produced by cotengra itself. The
reference greedy optimizer always uses ``accel=False`` so the comparison is
against cotengra's pure-Python implementation rather than an optional
``cotengrust`` backend.
"""

from __future__ import annotations

import random
import unittest
from collections.abc import Callable, Hashable, Mapping, Sequence
from importlib import import_module
from typing import Any

import pytest

from flagquantum.simulation.tensor_network.planning import (
    ContractionCosts,
    ContractionPlan,
    ContractionProblem,
    ContractionTree,
    SliceFinder,
    SlicingConfig,
    TreeStats,
    optimize_greedy,
    plan_greedy,
)
from flagquantum.simulation.tensor_network.planning.cost import (
    get_slice_objective,
)
from flagquantum.simulation.tensor_network.planning.greedy import (
    linear_to_ssa,
    ssa_to_linear,
)

ctg = pytest.importorskip("cotengra")
if ctg.__version__ != "0.8.3":
    pytest.skip(
        "planning parity tests require cotengra==0.8.3; " f"found {ctg.__version__!r}",
        allow_module_level=True,
    )

ctg_scoring = import_module("cotengra.scoring")
ctg_path_basic = import_module("cotengra.pathfinders.path_basic")

pytestmark = pytest.mark.unit

Path = tuple[tuple[int, ...], ...]
TreePair = tuple[ContractionTree, ctg.ContractionTree]


def normalize_path(path: Sequence[Sequence[int]]) -> Path:
    return tuple(tuple(int(index) for index in step) for step in path)


def reference_greedy_path(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    *,
    costmod: float = 1.0,
    temperature: float = 0.0,
    max_neighbors: int = 16,
    simplify: bool = True,
    use_ssa: bool = True,
    seed: int = 0,
) -> Path:
    optimizer = ctg.GreedyOptimizer(
        costmod=costmod,
        temperature=temperature,
        max_neighbors=max_neighbors,
        simplify=simplify,
        accel=False,
    )
    random.seed(seed)
    if use_ssa:
        result = optimizer.ssa_path(inputs, output, size_dict)
    else:
        result = optimizer(inputs, output, size_dict)
    return normalize_path(result)


def native_greedy_path(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    *,
    costmod: float = 1.0,
    temperature: float = 0.0,
    max_neighbors: int = 16,
    simplify: bool = True,
    use_ssa: bool = True,
    seed: int = 0,
) -> Path:
    return normalize_path(
        optimize_greedy(
            inputs,
            output,
            size_dict,
            costmod=costmod,
            temperature=temperature,
            max_neighbors=max_neighbors,
            simplify=simplify,
            use_ssa=use_ssa,
            seed=seed,
        )
    )


def make_tree_pair(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    ssa_path: Path,
) -> TreePair:
    native = ContractionTree.from_ssa_path(
        inputs,
        output,
        size_dict,
        ssa_path,
    )
    reference = ctg.ContractionTree.from_path(
        inputs,
        output,
        size_dict,
        ssa_path=ssa_path,
        autocomplete=False,
    )
    return native, reference


def random_network(
    seed: int,
) -> tuple[tuple[tuple[Hashable, ...], ...], tuple[Hashable, ...], dict[Hashable, int]]:
    """Build a deterministic network with repeats, hyperedges and size-one legs."""

    rng = random.Random(0xC07E6A + seed)
    n_nodes = rng.randint(2, 6)
    n_labels = rng.randint(max(2, n_nodes - 1), n_nodes + 3)
    terms: list[list[Hashable]] = [[] for _ in range(n_nodes)]
    size_dict: dict[Hashable, int] = {}
    output: list[Hashable] = []

    for label_index in range(n_labels):
        label = f"s{seed}l{label_index}"
        size_dict[label] = rng.choice((1, 2, 2, 3, 4))
        occurrence_count = rng.randint(1, 3)
        for _ in range(occurrence_count):
            terms[rng.randrange(n_nodes)].append(label)
        if occurrence_count == 1 or rng.random() < 0.45:
            output.append(label)

    for term in terms:
        rng.shuffle(term)
    rng.shuffle(output)
    return tuple(tuple(term) for term in terms), tuple(output), size_dict


def capture_exception(function: Callable[[], Any]) -> BaseException | None:
    try:
        function()
    except BaseException as error:
        return error
    return None


EDGE_CASES = (
    (((),), (), {}),
    (((), ()), (), {}),
    ((("a", "a"),), (), {"a": 3}),
    ((("a", "a"),), ("a",), {"a": 3}),
    ((("a", "b"), ("a", "b")), ("a", "b"), {"a": 2, "b": 3}),
    ((("a", "a", "a"), ("a",)), ("a",), {"a": 2}),
    ((("a", "b"), ("b", "c"), ("c", "a")), (), {"a": 2, "b": 3, "c": 4}),
    ((("x",), ("x",), ("x",)), ("x",), {"x": 3}),
    (
        (("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")),
        ("a", "b", "c", "d"),
        {"a": 2, "b": 2, "c": 2, "d": 2, "x": 3, "y": 3},
    ),
    (
        (("a", "one"), ("b", "one")),
        ("a", "b", "one"),
        {"a": 2, "b": 3, "one": 1},
    ),
)


class PlanningCotengraParityTests(unittest.TestCase):
    """Exact-value parity checks for the native cotengra planning surface."""

    def assert_path_parity(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
        *,
        costmod: float = 1.0,
        temperature: float = 0.0,
        max_neighbors: int = 16,
        simplify: bool = True,
        seed: int = 0,
    ) -> None:
        for use_ssa in (False, True):
            native = native_greedy_path(
                inputs,
                output,
                size_dict,
                costmod=costmod,
                temperature=temperature,
                max_neighbors=max_neighbors,
                simplify=simplify,
                use_ssa=use_ssa,
                seed=seed,
            )
            reference = reference_greedy_path(
                inputs,
                output,
                size_dict,
                costmod=costmod,
                temperature=temperature,
                max_neighbors=max_neighbors,
                simplify=simplify,
                use_ssa=use_ssa,
                seed=seed,
            )
            self.assertEqual(native, reference)

    def assert_tree_parity(
        self,
        native: ContractionTree,
        reference: ctg.ContractionTree,
    ) -> None:
        self.assertEqual(native.N, reference.N)
        self.assertEqual(
            normalize_path(native.get_path()),
            normalize_path(reference.get_path()),
        )
        self.assertEqual(
            normalize_path(native.get_ssa_path()),
            normalize_path(reference.get_ssa_path()),
        )
        self.assertEqual(
            {
                "flops": native.contract_stats().flops,
                "write": native.contract_stats().write,
                "size": native.contract_stats().size,
            },
            reference.contract_stats(),
        )
        self.assertEqual(native.total_flops(), reference.total_flops())
        self.assertEqual(native.max_size(), reference.max_size())

        native_nodes: dict[tuple[Any, ...], int] = {}
        reference_nodes: dict[tuple[Any, ...], int] = {}

        def node_signature(tree: Any, node: int) -> tuple[Any, ...]:
            if tree.is_leaf(node):
                return ("leaf", node)
            return (
                "node",
                tuple(node_signature(tree, child) for child in tree.children[node]),
            )

        def collect(tree: Any, nodes: dict[tuple[Any, ...], int], node: int) -> None:
            signature = node_signature(tree, node)
            self.assertNotIn(signature, nodes)
            nodes[signature] = node
            if not tree.is_leaf(node):
                for child in tree.children[node]:
                    collect(tree, nodes, child)

        collect(native, native_nodes, native.root)
        collect(reference, reference_nodes, reference.root)
        self.assertEqual(
            sorted(native_nodes, key=repr),
            sorted(reference_nodes, key=repr),
        )

        native_traverse = tuple(
            tuple(node_signature(native, node) for node in step)
            for step in native.traverse()
        )
        reference_traverse = tuple(
            tuple(node_signature(reference, node) for node in step)
            for step in reference.traverse()
        )
        self.assertEqual(native_traverse, reference_traverse)

        for signature in native_nodes:
            native_node = native_nodes[signature]
            reference_node = reference_nodes[signature]
            for method in (
                "get_extent",
                "get_legs",
                "get_involved",
                "get_size",
                "get_flops",
            ):
                with self.subTest(signature=signature, method=method):
                    self.assertEqual(
                        getattr(native, method)(native_node),
                        getattr(reference, method)(reference_node),
                    )

    def assert_costs_parity(
        self,
        native: ContractionCosts,
        reference: Any,
    ) -> None:
        self.assertEqual(native.size_dict, reference.size_dict)
        self.assertEqual(native.contractions, reference.contractions)
        self.assertEqual(native.nslices, reference.nslices)
        self.assertEqual(native.original_flops, reference.original_flops)
        self.assertEqual(native._flops, reference._flops)
        self.assertEqual(native._sizes._counts, reference._sizes._c)
        self.assertEqual(native._sizes._maximum, reference._sizes._max_element)
        self.assertEqual(
            dict(native._flop_reductions),
            dict(reference._flop_reductions),
        )
        self.assertEqual(
            dict(native._write_reductions),
            dict(reference._write_reductions),
        )
        self.assertEqual(dict(native._where), dict(reference._where))
        self.assertEqual(native.flops, reference.flops)
        self.assertEqual(native.size, reference.size)
        self.assertEqual(native.total_flops, reference.total_flops)
        self.assertEqual(native.overhead, reference.overhead)

    def assert_finder_parity(
        self,
        native: SliceFinder,
        reference: Any,
        *,
        max_repeats: int,
    ) -> tuple[frozenset[Hashable], ContractionCosts, Any]:
        native_selected, native_costs = native.search(max_repeats=max_repeats)
        reference_selected, reference_costs = reference.search(max_repeats=max_repeats)
        self.assertEqual(native_selected, reference_selected)
        self.assert_costs_parity(native_costs, reference_costs)

        native_keys = sorted(native.costs, key=lambda key: tuple(sorted(key, key=repr)))
        reference_keys = sorted(
            reference.costs,
            key=lambda key: tuple(sorted(key, key=repr)),
        )
        self.assertEqual(native_keys, reference_keys)
        for key in native_keys:
            with self.subTest(cache_key=key):
                self.assert_costs_parity(native.costs[key], reference.costs[key])

        native_best_selected, native_best_costs = native.best()
        reference_best_selected, reference_best_costs = reference.best()
        self.assertEqual(native_best_selected, reference_best_selected)
        self.assert_costs_parity(native_best_costs, reference_best_costs)
        return native_selected, native_costs, reference_costs

    def assert_plan_parity(
        self,
        problem: ContractionProblem,
        *,
        costmod: float = 1.0,
        temperature: float = 0.0,
        greedy_seed: int = 0,
        max_neighbors: int = 16,
        simplify: bool = True,
        slicing: SlicingConfig | None,
    ) -> None:
        native_plan = None
        native_plan_error = None
        try:
            native_plan = plan_greedy(
                problem,
                costmod=costmod,
                temperature=temperature,
                seed=greedy_seed,
                max_neighbors=max_neighbors,
                simplify=simplify,
                slicing=slicing,
            )
        except BaseException as error:
            native_plan_error = error
        reference_ssa = None
        reference_path = None
        reference_tree = None
        reference_finder = None
        reference_selected = None
        reference_costs = None
        reference_error = None
        try:
            reference_ssa = reference_greedy_path(
                problem.inputs,
                problem.output,
                problem.size_dict,
                costmod=costmod,
                temperature=temperature,
                max_neighbors=max_neighbors,
                simplify=simplify,
                use_ssa=True,
                seed=greedy_seed,
            )
            reference_path = reference_greedy_path(
                problem.inputs,
                problem.output,
                problem.size_dict,
                costmod=costmod,
                temperature=temperature,
                max_neighbors=max_neighbors,
                simplify=simplify,
                use_ssa=False,
                seed=greedy_seed,
            )
            reference_tree = ctg.ContractionTree.from_path(
                problem.inputs,
                problem.output,
                problem.size_dict,
                ssa_path=reference_ssa,
                autocomplete=False,
            )
            if slicing is not None:
                reference_finder = ctg.SliceFinder(
                    reference_tree,
                    target_size=slicing.target_size,
                    target_overhead=slicing.target_overhead,
                    target_slices=slicing.target_slices,
                    temperature=slicing.temperature,
                    minimize=slicing.minimize,
                    allow_outer=slicing.allow_outer,
                    seed=slicing.seed,
                )
                reference_selected, reference_costs = reference_finder.search(
                    max_repeats=slicing.max_repeats
                )
        except BaseException as error:
            reference_error = error

        if native_plan_error is not None or reference_error is not None:
            self.assertIs(
                type(native_plan_error),
                type(reference_error),
            )
            self.assertEqual(native_plan_error.args, reference_error.args)
            self.assertEqual(str(native_plan_error), str(reference_error))
            return

        self.assertIsNotNone(native_plan)
        self.assertIsNotNone(reference_ssa)
        self.assertIsNotNone(reference_path)
        self.assertIsNotNone(reference_tree)
        self.assertEqual(native_plan.ssa_path, reference_ssa)
        self.assertEqual(native_plan.path, reference_path)

        native_tree, reference_tree = make_tree_pair(
            problem.inputs,
            problem.output,
            problem.size_dict,
            reference_ssa,
        )
        self.assert_tree_parity(native_tree, reference_tree)
        self.assertEqual(
            native_plan.stats,
            TreeStats(
                flops=reference_tree.contract_stats()["flops"],
                write=reference_tree.contract_stats()["write"],
                size=reference_tree.contract_stats()["size"],
            ),
        )

        if slicing is None:
            self.assertEqual(native_plan.sliced_indices, ())
            self.assertEqual(native_plan.sliced_shape, ())
            self.assertEqual(native_plan.nslices, 1)
            self.assertIsNone(native_plan.sliced_costs)
            self.assertEqual(native_plan.total_flops, native_tree.total_flops())
            self.assertEqual(native_plan.peak_size, native_tree.max_size())
            self.assertEqual(native_plan.overhead, 1.0)
            return

        native_finder = SliceFinder(
            native_tree,
            target_size=slicing.target_size,
            target_overhead=slicing.target_overhead,
            target_slices=slicing.target_slices,
            temperature=slicing.temperature,
            minimize=slicing.minimize,
            allow_outer=slicing.allow_outer,
            seed=slicing.seed,
        )
        fresh_reference_finder = ctg.SliceFinder(
            reference_tree,
            target_size=slicing.target_size,
            target_overhead=slicing.target_overhead,
            target_slices=slicing.target_slices,
            temperature=slicing.temperature,
            minimize=slicing.minimize,
            allow_outer=slicing.allow_outer,
            seed=slicing.seed,
        )
        selected, _native_costs, finder_reference_costs = self.assert_finder_parity(
            native_finder,
            fresh_reference_finder,
            max_repeats=slicing.max_repeats,
        )
        self.assertIsNotNone(native_plan.sliced_costs)
        self.assertIsNotNone(reference_costs)
        self.assert_costs_parity(
            native_plan.sliced_costs,
            reference_costs,
        )
        self.assert_costs_parity(
            native_plan.sliced_costs,
            finder_reference_costs,
        )
        self.assertEqual(
            native_plan.sliced_costs.contractions,
            reference_costs.contractions,
        )

        reference_sliced_tree = reference_tree.slice(
            target_size=slicing.target_size,
            target_overhead=slicing.target_overhead,
            target_slices=slicing.target_slices,
            temperature=slicing.temperature,
            minimize=slicing.minimize,
            allow_outer=slicing.allow_outer,
            max_repeats=slicing.max_repeats,
            reslice=False,
            seed=slicing.seed,
            inplace=False,
        )
        self.assertEqual(
            native_plan.sliced_indices,
            tuple(reference_sliced_tree.sliced_inds),
        )
        self.assertEqual(
            frozenset(native_plan.sliced_indices),
            frozenset(selected),
        )
        self.assertEqual(
            frozenset(native_plan.sliced_indices),
            reference_selected,
        )
        self.assertEqual(
            native_plan.sliced_shape,
            tuple(
                problem.size_dict[index] for index in reference_sliced_tree.sliced_inds
            ),
        )
        self.assertEqual(native_plan.nslices, reference_sliced_tree.nslices)
        self.assertEqual(
            native_plan.total_flops,
            reference_sliced_tree.total_flops(),
        )
        self.assertEqual(
            native_plan.peak_size,
            reference_sliced_tree.max_size(),
        )
        self.assertEqual(
            native_plan.overhead,
            reference_sliced_tree.total_flops() / reference_tree.total_flops(),
        )

    def test_cotengra_version_and_reference_backend(self) -> None:
        self.assertEqual(ctg.__version__, "0.8.3")
        self.assertIs(
            ctg.GreedyOptimizer(accel=False)._optimize_fn,
            ctg_path_basic.optimize_greedy,
        )

    def test_greedy_edge_cases(self) -> None:
        for case_index, (inputs, output, size_dict) in enumerate(EDGE_CASES):
            with self.subTest(case=case_index):
                self.assert_path_parity(
                    inputs,
                    output,
                    size_dict,
                    seed=case_index,
                )

    def test_greedy_parameter_matrix(self) -> None:
        inputs, output, size_dict = EDGE_CASES[-2]
        config_index = 0
        for costmod in (1.0, 0.3, 2.0):
            for temperature in (0.0, 0.2):
                for max_neighbors in (16, 2, 0):
                    for simplify in (True, False):
                        config_index += 1
                        with self.subTest(
                            costmod=costmod,
                            temperature=temperature,
                            max_neighbors=max_neighbors,
                            simplify=simplify,
                        ):
                            self.assert_path_parity(
                                inputs,
                                output,
                                size_dict,
                                costmod=costmod,
                                temperature=temperature,
                                max_neighbors=max_neighbors,
                                simplify=simplify,
                                seed=1000 + config_index,
                            )

    def test_greedy_random_networks(self) -> None:
        configs = (
            (1.0, 0.0, 16, True),
            (0.3, 0.2, 16, True),
            (2.0, 0.0, 2, False),
            (1.0, 0.2, 0, False),
        )
        for network_seed in range(24):
            inputs, output, size_dict = random_network(network_seed)
            for config_index, (
                costmod,
                temperature,
                max_neighbors,
                simplify,
            ) in enumerate(configs):
                with self.subTest(
                    network=network_seed,
                    config=config_index,
                ):
                    self.assert_path_parity(
                        inputs,
                        output,
                        size_dict,
                        costmod=costmod,
                        temperature=temperature,
                        max_neighbors=max_neighbors,
                        simplify=simplify,
                        seed=2000 + 10 * network_seed + config_index,
                    )

    def test_path_converters_match_cotengra(self) -> None:
        paths: list[list[tuple[int, ...]]] = [
            [],
            [(0, 1)],
            [(0, 2), (0, 1)],
            [(0,)],
        ]
        for network_seed in range(8):
            inputs, output, size_dict = random_network(network_seed)
            linear = reference_greedy_path(
                inputs,
                output,
                size_dict,
                use_ssa=False,
                seed=network_seed,
            )
            paths.append(list(linear))

        for path in paths:
            with self.subTest(path=path):
                native_ssa = linear_to_ssa(path)
                reference_ssa = ctg.linear_to_ssa(path)
                self.assertEqual(
                    normalize_path(native_ssa),
                    normalize_path(reference_ssa),
                )
                native_linear = ssa_to_linear(reference_ssa)
                reference_linear = ctg.ssa_to_linear(reference_ssa)
                self.assertEqual(
                    normalize_path(native_linear),
                    normalize_path(reference_linear),
                )

    def test_tree_topology_and_accounting(self) -> None:
        provenances = list(EDGE_CASES) + [random_network(seed) for seed in range(24)]
        for case_index, (inputs, output, size_dict) in enumerate(provenances):
            with self.subTest(case=case_index):
                ssa_path = reference_greedy_path(
                    inputs,
                    output,
                    size_dict,
                    use_ssa=True,
                    seed=3000 + case_index,
                )
                native, reference = make_tree_pair(
                    inputs,
                    output,
                    size_dict,
                    ssa_path,
                )
                self.assert_tree_parity(native, reference)

    def test_contraction_tree_from_manual_paths(self) -> None:
        inputs = (
            ("a", "x"),
            ("b", "x", "y"),
            ("c", "y"),
            ("d", "z"),
            ("e", "z"),
        )
        output = ("a", "b", "c", "d", "e")
        size_dict = {"a": 2, "b": 3, "c": 5, "d": 7, "e": 11, "x": 13, "y": 17, "z": 19}
        paths = (
            ((0, 1), (2, 3), (0, 2), (0, 1)),
            ((3, 4), (0, 2), (0, 1), (0, 1)),
            reference_greedy_path(
                inputs,
                output,
                size_dict,
                use_ssa=False,
                seed=11,
            ),
        )
        for path in paths:
            with self.subTest(path=path):
                native = ContractionTree.from_path(
                    inputs,
                    output,
                    size_dict,
                    path=path,
                )
                reference = ctg.ContractionTree.from_path(
                    inputs,
                    output,
                    size_dict,
                    path=path,
                    autocomplete=False,
                )
                self.assert_tree_parity(native, reference)

    def test_contraction_costs_all_fields_and_removals(self) -> None:
        inputs, output, size_dict = EDGE_CASES[-2]
        ssa_path = reference_greedy_path(
            inputs,
            output,
            size_dict,
            use_ssa=True,
            seed=42,
        )
        native_tree, reference_tree = make_tree_pair(
            inputs,
            output,
            size_dict,
            ssa_path,
        )
        native = ContractionCosts(
            native_tree.contraction_cost_rows(),
            native_tree.size_dict,
        )
        reference = ctg.slicer.ContractionCosts.from_contraction_tree(reference_tree)
        self.assert_costs_parity(native, reference)

        for index in ("x", "y", "a"):
            with self.subTest(removed=index):
                native_error = capture_exception(
                    lambda index=index, native=native: native.remove(index)
                )
                reference_error = capture_exception(
                    lambda index=index, reference=reference: reference.remove(index)
                )
                self.assertIs(
                    type(native_error),
                    type(reference_error),
                )
                if native_error is not None:
                    self.assertEqual(
                        native_error.args,
                        reference_error.args,
                    )
                    self.assertEqual(
                        str(native_error),
                        str(reference_error),
                    )
                else:
                    native = native.remove(index)
                    reference = reference.remove(index)
                    self.assert_costs_parity(native, reference)

        native_inplace = native.copy()
        reference_inplace = reference.copy()
        self.assertIs(native_inplace.remove("b", inplace=True), native_inplace)
        self.assertIs(
            reference_inplace.remove("b", inplace=True),
            reference_inplace,
        )
        self.assert_costs_parity(native_inplace, reference_inplace)

    def test_slice_objective_parsing_and_scoring(self) -> None:
        inputs, output, size_dict = EDGE_CASES[-2]
        ssa_path = reference_greedy_path(
            inputs,
            output,
            size_dict,
            use_ssa=True,
            seed=7,
        )
        native_tree, reference_tree = make_tree_pair(
            inputs,
            output,
            size_dict,
            ssa_path,
        )
        native_costs = ContractionCosts(
            native_tree.contraction_cost_rows(),
            native_tree.size_dict,
        )
        reference_costs = ctg.slicer.ContractionCosts.from_contraction_tree(
            reference_tree
        )
        objectives = (
            "flops",
            "write",
            "size",
            "combo",
            "combo-64",
            "combo:64",
            "combo-0.5",
            "combo:7.5",
            "limit",
            "limit-64",
            "limit:2.25",
        )
        for expression in objectives:
            with self.subTest(objective=expression):
                native_objective = get_slice_objective(expression)
                reference_objective = ctg_scoring.get_score_fn(expression)
                for index in size_dict:
                    self.assertEqual(
                        native_objective.score_slice_index(
                            native_costs,
                            index,
                        ),
                        reference_objective.score_slice_index(
                            reference_costs,
                            index,
                        ),
                    )
                if hasattr(reference_objective, "factor"):
                    self.assertEqual(
                        native_objective.factor,
                        reference_objective.factor,
                    )

        def custom_objective(costs: Any, index: Hashable) -> float:
            return float(len(str(index)))

        self.assertIs(
            get_slice_objective(custom_objective),
            custom_objective,
        )
        self.assertIs(
            ctg_scoring.get_score_fn(custom_objective),
            custom_objective,
        )

    def test_slice_objective_errors_match(self) -> None:
        for invalid in ("bogus", "size-x", "combo-1.2.3", ""):
            with self.subTest(invalid=invalid):
                native_error = capture_exception(
                    lambda invalid=invalid: get_slice_objective(invalid)
                )
                reference_error = capture_exception(
                    lambda invalid=invalid: ctg_scoring.get_score_fn(invalid)
                )
                self.assertIs(type(native_error), type(reference_error))
                self.assertEqual(native_error.args, reference_error.args)
                self.assertEqual(str(native_error), str(reference_error))

        native_error = capture_exception(lambda: get_slice_objective(123))
        reference_error = capture_exception(lambda: ctg_scoring.get_score_fn(123))
        self.assertIs(type(native_error), type(reference_error))
        self.assertEqual(native_error.args, reference_error.args)
        self.assertEqual(str(native_error), str(reference_error))

    def test_slice_finder_random_differential(self) -> None:
        targets = (
            {"target_size": 8},
            {"target_slices": 4},
            {"target_overhead": 2.0},
        )
        objectives = (
            "flops",
            "write",
            "size",
            "combo",
            "combo-8",
            "combo:0.5",
            "limit",
            "limit-64",
            "limit:7.5",
        )
        for network_seed in range(24):
            inputs, output, size_dict = random_network(network_seed)
            ssa_path = reference_greedy_path(
                inputs,
                output,
                size_dict,
                use_ssa=True,
                seed=4000 + network_seed,
            )
            native_tree, reference_tree = make_tree_pair(
                inputs,
                output,
                size_dict,
                ssa_path,
            )
            for target in targets:
                for objective in objectives:
                    for allow_outer in (True, False, "only"):
                        with self.subTest(
                            network=network_seed,
                            target=target,
                            objective=objective,
                            allow_outer=allow_outer,
                        ):
                            native_error = None
                            reference_error = None
                            native_finder = None
                            reference_finder = None
                            try:
                                native_finder = SliceFinder(
                                    native_tree,
                                    temperature=0.0,
                                    minimize=objective,
                                    allow_outer=allow_outer,
                                    seed=0,
                                    **target,
                                )
                            except Exception as error:
                                native_error = error
                            try:
                                reference_finder = ctg.SliceFinder(
                                    reference_tree,
                                    temperature=0.0,
                                    minimize=objective,
                                    allow_outer=allow_outer,
                                    seed=0,
                                    **target,
                                )
                            except Exception as error:
                                reference_error = error

                            if native_error is not None or reference_error is not None:
                                self.assertIs(
                                    type(native_error),
                                    type(reference_error),
                                )
                                self.assertEqual(
                                    native_error.args,
                                    reference_error.args,
                                )
                                continue

                            native_selected_error = capture_exception(
                                lambda native_finder=native_finder: native_finder.search(
                                    max_repeats=2
                                )
                            )
                            reference_selected_error = capture_exception(
                                lambda reference_finder=reference_finder: reference_finder.search(
                                    max_repeats=2
                                )
                            )
                            if (
                                native_selected_error is not None
                                or reference_selected_error is not None
                            ):
                                self.assertIs(
                                    type(native_selected_error),
                                    type(reference_selected_error),
                                )
                                self.assertEqual(
                                    native_selected_error.args,
                                    reference_selected_error.args,
                                )
                                continue

                            self.assert_finder_parity(
                                native_finder,
                                reference_finder,
                                max_repeats=0,
                            )

    def test_slice_finder_temperature_and_seed(self) -> None:
        for network_seed in range(12):
            inputs, output, size_dict = random_network(network_seed)
            ssa_path = reference_greedy_path(
                inputs,
                output,
                size_dict,
                use_ssa=True,
                seed=5000 + network_seed,
            )
            native_tree, reference_tree = make_tree_pair(
                inputs,
                output,
                size_dict,
                ssa_path,
            )
            for seed in (0, 17):
                with self.subTest(network=network_seed, seed=seed):
                    native_finder = SliceFinder(
                        native_tree,
                        target_size=4,
                        temperature=0.2,
                        minimize="combo-8",
                        allow_outer=True,
                        seed=seed,
                    )
                    reference_finder = ctg.SliceFinder(
                        reference_tree,
                        target_size=4,
                        temperature=0.2,
                        minimize="combo-8",
                        allow_outer=True,
                        seed=seed,
                    )
                    self.assert_finder_parity(
                        native_finder,
                        reference_finder,
                        max_repeats=4,
                    )

    def test_slice_exceptions_match(self) -> None:
        inputs, output, size_dict = EDGE_CASES[-2]
        ssa_path = reference_greedy_path(
            inputs,
            output,
            size_dict,
            use_ssa=True,
            seed=3,
        )
        native_tree, reference_tree = make_tree_pair(
            inputs,
            output,
            size_dict,
            ssa_path,
        )

        cases = (
            (
                "missing-target",
                lambda: SliceFinder(native_tree),
                lambda: ctg.SliceFinder(reference_tree),
            ),
            (
                "all-forbidden",
                lambda: SliceFinder(
                    native_tree,
                    target_size=1,
                    allow_outer=False,
                    temperature=0.0,
                ).search(max_repeats=1),
                lambda: ctg.SliceFinder(
                    reference_tree,
                    target_size=1,
                    allow_outer=False,
                    temperature=0.0,
                ).search(max_repeats=1),
            ),
        )
        for label, native_call, reference_call in cases:
            with self.subTest(case=label):
                native_error = capture_exception(native_call)
                reference_error = capture_exception(reference_call)
                self.assertIsNotNone(native_error)
                self.assertIs(type(native_error), type(reference_error))
                self.assertEqual(native_error.args, reference_error.args)
                self.assertEqual(str(native_error), str(reference_error))

        scalar_inputs = ((),)
        scalar_output = ()
        scalar_sizes: dict[Hashable, int] = {}
        scalar_native, scalar_reference = make_tree_pair(
            scalar_inputs,
            scalar_output,
            scalar_sizes,
            (),
        )
        native_error = capture_exception(
            lambda: SliceFinder(
                scalar_native,
                target_overhead=2.0,
                temperature=0.0,
            ).search(max_repeats=1)
        )
        reference_error = capture_exception(
            lambda: ctg.SliceFinder(
                scalar_reference,
                target_overhead=2.0,
                temperature=0.0,
            ).search(max_repeats=1)
        )
        self.assertIs(type(native_error), type(reference_error))
        self.assertEqual(native_error.args, reference_error.args)
        self.assertEqual(str(native_error), str(reference_error))

        phantom_inputs = (("a", "x"), ("b", "x"))
        phantom_output = ("a", "b", "e")
        phantom_sizes = {"a": 2, "b": 3, "x": 4, "e": 5}
        phantom_native, phantom_reference = make_tree_pair(
            phantom_inputs,
            phantom_output,
            phantom_sizes,
            reference_greedy_path(
                phantom_inputs,
                phantom_output,
                phantom_sizes,
                use_ssa=True,
                seed=0,
            ),
        )
        native_error = capture_exception(
            lambda: SliceFinder(
                phantom_native,
                target_size=1,
                temperature=0.0,
            ).search(max_repeats=1)
        )
        reference_error = capture_exception(
            lambda: ctg.SliceFinder(
                phantom_reference,
                target_size=1,
                temperature=0.0,
            ).search(max_repeats=1)
        )
        self.assertIs(type(native_error), type(reference_error))
        self.assertEqual(native_error.args, reference_error.args)
        self.assertEqual(str(native_error), str(reference_error))

    def test_high_level_plan_matches_cotengra(self) -> None:
        slicing_configs = (
            None,
            SlicingConfig(
                target_size=12,
                temperature=0.0,
                minimize="flops",
                allow_outer=True,
                max_repeats=4,
                seed=0,
            ),
            SlicingConfig(
                target_size=4,
                temperature=0.2,
                minimize="combo-8",
                allow_outer=False,
                max_repeats=3,
                seed=17,
            ),
            SlicingConfig(
                target_slices=8,
                temperature=0.0,
                minimize="write",
                allow_outer=True,
                max_repeats=2,
                seed=5,
            ),
            SlicingConfig(
                target_overhead=1.5,
                temperature=0.1,
                minimize="limit-64",
                allow_outer=True,
                max_repeats=2,
                seed=9,
            ),
        )
        for network_seed in range(24):
            inputs, output, size_dict = random_network(network_seed)
            problem = ContractionProblem(inputs, output, size_dict)
            for config_index, slicing_config in enumerate(slicing_configs):
                with self.subTest(
                    network=network_seed,
                    config=config_index,
                ):
                    native_error = None
                    try:
                        self.assert_plan_parity(
                            problem,
                            costmod=(1.0, 0.3, 2.0)[config_index % 3],
                            temperature=(0.0, 0.2)[network_seed % 2],
                            greedy_seed=6000 + network_seed,
                            max_neighbors=(16, 2)[network_seed % 2],
                            simplify=not bool(network_seed % 3 == 0),
                            slicing=slicing_config,
                        )
                    except AssertionError as error:
                        native_error = error
                    if native_error is not None:
                        raise native_error

    def test_ordered_sliced_indices_match_cotengra(self) -> None:
        inputs = (
            ("a", "x"),
            ("b", "x"),
            ("c", "y"),
            ("d", "y"),
        )
        output = ("a", "b", "c", "d")
        size_dict = {
            "a": 2,
            "b": 2,
            "c": 2,
            "d": 2,
            "x": 5,
            "y": 5,
        }
        problem = ContractionProblem(inputs, output, size_dict)
        slicing = SlicingConfig(
            target_slices=3,
            temperature=0.0,
            minimize="flops",
            allow_outer=True,
            max_repeats=2,
            seed=0,
        )
        plan = plan_greedy(problem, slicing=slicing)
        self.assertIsInstance(plan, ContractionPlan)
        self.assertEqual(plan.sliced_indices, ("a", "y"))

        reference_tree = ctg.ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=plan.ssa_path,
            autocomplete=False,
        )
        reference = reference_tree.slice(
            target_slices=3,
            temperature=0.0,
            minimize="flops",
            allow_outer=True,
            max_repeats=2,
            seed=0,
        )
        self.assertEqual(plan.sliced_indices, tuple(reference.sliced_inds))
        self.assertEqual(plan.nslices, reference.nslices)
        self.assertEqual(plan.sliced_shape, (2, 5))

    def test_plan_greedy_default_contract_metadata(self) -> None:
        inputs, output, size_dict = EDGE_CASES[-2]
        problem = ContractionProblem(inputs, output, size_dict)
        plan = plan_greedy(problem)
        reference_ssa = reference_greedy_path(
            inputs,
            output,
            size_dict,
            use_ssa=True,
            seed=0,
        )
        reference_path = reference_greedy_path(
            inputs,
            output,
            size_dict,
            use_ssa=False,
            seed=0,
        )
        reference_tree = ctg.ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=reference_ssa,
            autocomplete=False,
        )
        self.assertEqual(plan.ssa_path, reference_ssa)
        self.assertEqual(plan.path, reference_path)
        self.assertEqual(plan.sliced_indices, ())
        self.assertEqual(plan.sliced_shape, ())
        self.assertEqual(plan.nslices, 1)
        self.assertIsNone(plan.sliced_costs)
        self.assertEqual(plan.total_flops, reference_tree.total_flops())
        self.assertEqual(plan.peak_size, reference_tree.max_size())
        self.assertEqual(plan.overhead, 1.0)

    def test_single_leaf_tree_slice_upstream_defect_not_replicated(self) -> None:
        inputs = (("a",),)
        output = ("a",)
        size_dict = {"a": 2}
        native_tree, reference_tree = make_tree_pair(
            inputs,
            output,
            size_dict,
            (),
        )
        self.assert_tree_parity(native_tree, reference_tree)

        native_finder = SliceFinder(
            native_tree,
            target_size=1,
            temperature=0.0,
        )
        reference_finder = ctg.SliceFinder(
            reference_tree,
            target_size=1,
            temperature=0.0,
        )
        selected, costs, _reference_costs = self.assert_finder_parity(
            native_finder,
            reference_finder,
            max_repeats=1,
        )
        self.assertEqual(selected, frozenset({"a"}))
        self.assertEqual(
            costs.to_dict(),
            {
                "flops": 1,
                "size": 1,
                "nslices": 2,
                "total_flops": 2,
                "overhead": 1.0,
            },
        )

        # cotengra 0.8.3 has an upstream single-leaf remove_ind bookkeeping
        # defect. Keep it documented, but do not copy it into native plans.
        defective_reference_tree = reference_tree.slice(
            target_size=1,
            temperature=0.0,
            max_repeats=1,
            seed=0,
        )
        self.assertEqual(tuple(defective_reference_tree.sliced_inds), ("a",))
        self.assertEqual(defective_reference_tree.nslices, 2)
        self.assertEqual(defective_reference_tree.max_size(), 1)
        self.assertEqual(defective_reference_tree._flops, -1)
        self.assertEqual(defective_reference_tree.total_flops(), -2)

        plan = plan_greedy(
            ContractionProblem(inputs, output, size_dict),
            slicing=SlicingConfig(
                target_size=1,
                temperature=0.0,
                max_repeats=1,
                seed=0,
            ),
        )
        self.assertEqual(plan.sliced_indices, ("a",))
        self.assertEqual(plan.nslices, 2)
        self.assertEqual(plan.total_flops, 2)
        self.assertEqual(plan.peak_size, 1)
        self.assertEqual(plan.overhead, 1.0)


if __name__ == "__main__":
    unittest.main()
