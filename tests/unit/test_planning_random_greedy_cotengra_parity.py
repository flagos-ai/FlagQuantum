"""Strict random-greedy differential tests against cotengra 0.8.3.

Every expected path, score, optimizer state, RNG state, and exception in this
module is produced by cotengra's pure-Python serial implementation.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Hashable, Sequence
from importlib import import_module
from typing import Any

import pytest

from flagquantum.simulation.tensor_network.planning import (
    ContractionProcessor,
    ContractionTree,
    RandomGreedyOptimizer,
    optimize_random_greedy_track_flops,
)

ctg = pytest.importorskip("cotengra")
if ctg.__version__ != "0.8.3":
    pytest.skip(
        "planning parity tests require cotengra==0.8.3; " f"found {ctg.__version__!r}",
        allow_module_level=True,
    )

ctg_path_basic = import_module("cotengra.pathfinders.path_basic")

pytestmark = pytest.mark.unit


def normalize_path(
    path: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...] | None:
    if path is None:
        return None
    return tuple(tuple(int(index) for index in step) for step in path)


def random_network(
    seed: int,
) -> tuple[tuple[tuple[Hashable, ...], ...], tuple[Hashable, ...], dict[Hashable, int]]:
    rng = random.Random(0x2A6EED + seed)
    n_nodes = rng.randint(2, 6)
    n_labels = rng.randint(max(2, n_nodes - 1), n_nodes + 3)
    terms: list[list[Hashable]] = [[] for _ in range(n_nodes)]
    size_dict: dict[Hashable, int] = {}
    output: list[Hashable] = []

    for label_index in range(n_labels):
        label = f"r{seed}l{label_index}"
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


def make_reference_optimizer(**kwargs: Any) -> ctg.RandomGreedyOptimizer:
    optimizer = ctg.RandomGreedyOptimizer(
        accel=False,
        parallel=False,
        **kwargs,
    )
    if optimizer._optimize_fn is not ctg_path_basic.optimize_random_greedy_track_flops:
        raise AssertionError("reference optimizer did not select the pure-Python path")
    return optimizer


class RandomGreedyCotengraParityTests(unittest.TestCase):
    """Exact-value parity checks for cotengra's random-greedy optimizer."""

    def assert_result_parity(self, native: Any, reference: Any) -> None:
        self.assertIs(type(native), type(reference))
        self.assertEqual(native, reference)

        if isinstance(native, tuple) and native and native[0] is not None:
            self.assertIsInstance(native[0], (list, tuple))
            self.assertIs(type(native[0]), type(reference[0]))
            for native_step, reference_step in zip(
                native[0], reference[0], strict=False
            ):
                self.assertIs(type(native_step), type(reference_step))

    def assert_optimizer_state_parity(
        self,
        native: RandomGreedyOptimizer,
        reference: ctg.RandomGreedyOptimizer,
    ) -> None:
        self.assertEqual(native.max_repeats, reference.max_repeats)
        self.assertEqual(native.costmod, reference.costmod)
        self.assertEqual(native.temperature, reference.temperature)
        self.assertEqual(native.max_neighbors, reference.max_neighbors)
        self.assertEqual(native.simplify, reference.simplify)
        self.assertEqual(native.minimize, reference.minimize)
        self.assertEqual(native.best_ssa_path, reference.best_ssa_path)
        self.assertEqual(native.best_flops, reference.best_flops)
        self.assertEqual(native.rng.getstate(), reference.rng.getstate())
        self.assertEqual(native._pool, reference._pool)
        self.assertEqual(native._nworkers, reference._nworkers)

        if reference.tree is None:
            self.assertIsNone(native.tree)
        else:
            self.assertIsNotNone(native.tree)
            self.assertEqual(
                normalize_path(native.tree.get_ssa_path()),
                normalize_path(reference.tree.get_ssa_path()),
            )

    def assert_tree_parity(
        self,
        native: ContractionTree,
        reference: ctg.ContractionTree,
    ) -> None:
        self.assertEqual(
            normalize_path(native.get_ssa_path()),
            normalize_path(reference.get_ssa_path()),
        )
        self.assertEqual(
            normalize_path(native.get_path()),
            normalize_path(reference.get_path()),
        )
        native_stats = native.contract_stats()
        self.assertEqual(
            {
                "flops": native_stats.flops,
                "write": native_stats.write,
                "size": native_stats.size,
            },
            reference.contract_stats(),
        )
        self.assertEqual(native.total_flops(), reference.total_flops())
        self.assertEqual(native.max_size(), reference.max_size())

    def test_reference_backend_and_native_boundaries(self) -> None:
        self.assertEqual(ctg.__version__, "0.8.3")
        reference = make_reference_optimizer()
        native = RandomGreedyOptimizer()

        self.assertIs(
            reference._optimize_fn,
            ctg_path_basic.optimize_random_greedy_track_flops,
        )
        self.assertIs(native._optimize_fn, optimize_random_greedy_track_flops)
        self.assertIsNone(reference._pool)
        self.assertIsNone(native._pool)
        self.assertEqual(native._nworkers, reference._nworkers)

        self.assertIsNotNone(RandomGreedyOptimizer(accel="auto", parallel="auto"))
        accel_error = capture_exception(lambda: RandomGreedyOptimizer(accel=True))
        self.assertIsInstance(accel_error, ValueError)
        parallel_error = capture_exception(lambda: RandomGreedyOptimizer(parallel=True))
        self.assertIsInstance(parallel_error, ValueError)

        inputs = (("a", "x"), ("b", "x"))
        output = ("a", "b")
        size_dict = {"a": 2, "b": 2, "x": 4}
        self.assertEqual(
            RandomGreedyOptimizer(seed=0, parallel="auto").ssa_path(
                inputs,
                output,
                size_dict,
            ),
            make_reference_optimizer(seed=0).ssa_path(
                inputs,
                output,
                size_dict,
            ),
        )

    def test_contraction_processor_copy_matches_reference(self) -> None:
        cases = [
            ((("a", "x"), ("b", "x")), ("a", "b"), {"a": 2, "b": 3, "x": 4}),
            ((("a", "a"), ("a", "b")), ("a", "b"), {"a": 2, "b": 5}),
            random_network(3),
        ]
        for case_index, (inputs, output, size_dict) in enumerate(cases):
            with self.subTest(case=case_index):
                native = ContractionProcessor(
                    inputs,
                    output,
                    size_dict,
                    track_flops=True,
                    flops_limit=100,
                )
                reference = ctg_path_basic.ContractionProcessor(
                    inputs,
                    output,
                    size_dict,
                    track_flops=True,
                    flops_limit=100,
                )

                native.simplify()
                reference.simplify()
                self.assertEqual(native.nodes, reference.nodes)
                self.assertEqual(native.edges, reference.edges)
                self.assertEqual(native.ssa_path, reference.ssa_path)
                self.assertEqual(native.flops, reference.flops)

                native_copy = native.copy()
                reference_copy = reference.copy()
                for attribute in (
                    "nodes",
                    "edges",
                    "indmap",
                    "appearances",
                    "sizes",
                    "ssa",
                    "ssa_path",
                    "track_flops",
                    "flops",
                    "flops_limit",
                ):
                    with self.subTest(case=case_index, attribute=attribute):
                        self.assertEqual(
                            getattr(native_copy, attribute),
                            getattr(reference_copy, attribute),
                        )

                self.assertIsNot(native_copy.nodes, native.nodes)
                self.assertIsNot(native_copy.edges, native.edges)
                self.assertIs(native_copy.indmap, native.indmap)
                self.assertIs(native_copy.appearances, native.appearances)
                self.assertIs(native_copy.sizes, native.sizes)
                self.assertIsNot(native_copy.ssa_path, native.ssa_path)

                native_success = native_copy.optimize_greedy(seed=0)
                reference_success = reference_copy.optimize_greedy(seed=0)
                self.assertEqual(native_success, reference_success)
                self.assertEqual(native_copy.ssa_path, reference_copy.ssa_path)
                self.assertEqual(native_copy.flops, reference_copy.flops)
                self.assertEqual(native_copy.nodes, reference_copy.nodes)
                self.assertEqual(native_copy.edges, reference_copy.edges)

    def test_direct_random_greedy_parameter_matrix(self) -> None:
        networks = [
            ((("a", "x"), ("b", "x")), ("a", "b"), {"a": 2, "b": 3, "x": 4}),
            (
                (("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")),
                ("a", "b", "c", "d"),
                {"a": 2, "b": 2, "c": 2, "d": 2, "x": 3, "y": 4},
            ),
            ((("a", "a"), ("a", "b")), ("a", "b"), {"a": 2, "b": 5}),
        ]
        networks.extend(random_network(seed) for seed in range(16))
        configs = (
            {
                "ntrials": 1,
                "costmod": (0.1, 4.0),
                "temperature": (0.001, 1.0),
                "max_neighbors": 16,
                "simplify": True,
            },
            {
                "ntrials": 4,
                "costmod": 0.5,
                "temperature": 0.0,
                "max_neighbors": 16,
                "simplify": True,
            },
            {
                "ntrials": 3,
                "costmod": (0.25, 2.0),
                "temperature": 0.2,
                "max_neighbors": 16,
                "simplify": True,
            },
            {
                "ntrials": 3,
                "costmod": [0.3, 1.7],
                "temperature": (0.01, 0.5),
                "max_neighbors": 2,
                "simplify": False,
            },
            {
                "ntrials": 5,
                "costmod": 2.0,
                "temperature": (0.05, 0.05),
                "max_neighbors": 0,
                "simplify": False,
            },
        )

        for network_index, (inputs, output, size_dict) in enumerate(networks):
            for config_index, config in enumerate(configs):
                for use_ssa in (False, True):
                    with self.subTest(
                        network=network_index,
                        config=config_index,
                        use_ssa=use_ssa,
                    ):
                        seed = 10000 + 100 * network_index + 10 * config_index + use_ssa
                        native_rng = random.Random(seed)
                        reference_rng = random.Random(seed)
                        native = optimize_random_greedy_track_flops(
                            inputs,
                            output,
                            size_dict,
                            seed=native_rng,
                            use_ssa=use_ssa,
                            **config,
                        )
                        reference = ctg_path_basic.optimize_random_greedy_track_flops(
                            inputs,
                            output,
                            size_dict,
                            seed=reference_rng,
                            use_ssa=use_ssa,
                            **config,
                        )
                        self.assert_result_parity(native, reference)
                        self.assertEqual(
                            native_rng.getstate(),
                            reference_rng.getstate(),
                        )

    def test_direct_random_greedy_integer_and_global_seed(self) -> None:
        inputs, output, size_dict = random_network(23)
        kwargs = dict(
            ntrials=4,
            costmod=(0.2, 1.5),
            temperature=(0.01, 0.4),
            max_neighbors=2,
            simplify=False,
        )
        native_integer = optimize_random_greedy_track_flops(
            inputs,
            output,
            size_dict,
            seed=817,
            **kwargs,
        )
        reference_integer = ctg_path_basic.optimize_random_greedy_track_flops(
            inputs,
            output,
            size_dict,
            seed=817,
            **kwargs,
        )
        self.assert_result_parity(native_integer, reference_integer)

        previous_global_state = random.getstate()
        try:
            random.seed(991)
            native_global = optimize_random_greedy_track_flops(
                inputs,
                output,
                size_dict,
                seed=None,
                **kwargs,
            )
            native_global_state = random.getstate()

            random.seed(991)
            reference_global = ctg_path_basic.optimize_random_greedy_track_flops(
                inputs,
                output,
                size_dict,
                seed=None,
                **kwargs,
            )
            reference_global_state = random.getstate()
        finally:
            random.setstate(previous_global_state)

        self.assert_result_parity(native_global, reference_global)
        self.assertEqual(native_global_state, reference_global_state)

    def test_direct_random_greedy_boundaries_and_errors(self) -> None:
        inputs = (("a", "x"), ("b", "x"))
        output = ("a", "b")
        size_dict = {"a": 2, "b": 2, "x": 4}
        scalar_inputs = ((),)
        scalar_output: tuple[Hashable, ...] = ()
        scalar_sizes: dict[Hashable, int] = {}

        normal_cases = (
            ("zero-ssa", inputs, output, size_dict, {"ntrials": 0}),
            ("negative-ssa", inputs, output, size_dict, {"ntrials": -1}),
            (
                "zero-no-costmod-sampling",
                inputs,
                output,
                size_dict,
                {"ntrials": 0, "costmod": 1},
            ),
        )
        for label, case_inputs, case_output, sizes, kwargs in normal_cases:
            with self.subTest(case=label):
                native = optimize_random_greedy_track_flops(
                    case_inputs,
                    case_output,
                    sizes,
                    use_ssa=True,
                    seed=0,
                    **kwargs,
                )
                reference = ctg_path_basic.optimize_random_greedy_track_flops(
                    case_inputs,
                    case_output,
                    sizes,
                    use_ssa=True,
                    seed=0,
                    **kwargs,
                )
                self.assert_result_parity(native, reference)
                self.assertEqual(native, (None, math.inf))

        error_cases = (
            (
                "zero-trials-linear",
                inputs,
                output,
                size_dict,
                {"ntrials": 0, "use_ssa": False},
            ),
            (
                "no-contraction",
                scalar_inputs,
                scalar_output,
                scalar_sizes,
                {"ntrials": 1, "use_ssa": True},
            ),
            (
                "costmod-integer",
                inputs,
                output,
                size_dict,
                {"ntrials": 1, "costmod": 1},
            ),
            (
                "temperature-zero-range",
                inputs,
                output,
                size_dict,
                {"ntrials": 1, "temperature": (0.0, 1.0)},
            ),
            (
                "temperature-too-short",
                inputs,
                output,
                size_dict,
                {"ntrials": 0, "temperature": (0.1,)},
            ),
            (
                "temperature-too-long",
                inputs,
                output,
                size_dict,
                {"ntrials": 0, "temperature": (0.1, 0.2, 0.3)},
            ),
            (
                "trials-float",
                inputs,
                output,
                size_dict,
                {"ntrials": 1.5},
            ),
            (
                "trials-string",
                inputs,
                output,
                size_dict,
                {"ntrials": "1"},
            ),
        )
        for label, case_inputs, case_output, sizes, kwargs in error_cases:
            with self.subTest(case=label):
                kwargs = {
                    "costmod": 1.0,
                    "temperature": 0.0,
                    **kwargs,
                }
                native_error = capture_exception(
                    lambda case_inputs=case_inputs, case_output=case_output, kwargs=kwargs, sizes=sizes: optimize_random_greedy_track_flops(
                        case_inputs,
                        case_output,
                        sizes,
                        seed=0,
                        **kwargs,
                    )
                )
                reference_error = capture_exception(
                    lambda case_inputs=case_inputs, case_output=case_output, kwargs=kwargs, sizes=sizes: ctg_path_basic.optimize_random_greedy_track_flops(
                        case_inputs,
                        case_output,
                        sizes,
                        seed=0,
                        **kwargs,
                    )
                )
                self.assertIsNotNone(native_error)
                self.assertIs(type(native_error), type(reference_error))
                self.assertEqual(native_error.args, reference_error.args)
                self.assertEqual(str(native_error), str(reference_error))

    def test_stateful_optimizer_sequence_and_rng_stream(self) -> None:
        networks = [
            (
                (("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")),
                ("a", "b", "c", "d"),
                {"a": 2, "b": 2, "c": 2, "d": 2, "x": 3, "y": 4},
            ),
            (
                (("a", "a"), ("a", "b"), ("b", "c")),
                ("a", "c"),
                {"a": 2, "b": 3, "c": 5},
            ),
        ]
        networks.extend(random_network(seed) for seed in range(10))
        optimizer_configs = (
            {
                "max_repeats": 3,
                "costmod": (0.1, 4.0),
                "temperature": (0.01, 0.5),
                "max_neighbors": 16,
                "simplify": True,
            },
            {
                "max_repeats": 2,
                "costmod": 1.0,
                "temperature": 0.2,
                "max_neighbors": 2,
                "simplify": False,
            },
        )

        for network_index, (inputs, output, size_dict) in enumerate(networks):
            for config_index, config in enumerate(optimizer_configs):
                with self.subTest(
                    network=network_index,
                    config=config_index,
                ):
                    seed = 20000 + 10 * network_index + config_index
                    native = RandomGreedyOptimizer(
                        seed=seed,
                        accel=False,
                        parallel=False,
                        **config,
                    )
                    reference = make_reference_optimizer(
                        seed=seed,
                        **config,
                    )
                    self.assert_optimizer_state_parity(native, reference)

                    native_path = native.ssa_path(inputs, output, size_dict)
                    reference_path = reference.ssa_path(
                        inputs,
                        output,
                        size_dict,
                    )
                    self.assertEqual(native_path, reference_path)
                    self.assertIs(type(native_path), type(reference_path))
                    self.assert_optimizer_state_parity(native, reference)

                    native_path = native.ssa_path(
                        inputs,
                        output,
                        size_dict,
                        max_neighbors=2,
                        simplify=False,
                    )
                    reference_path = reference.ssa_path(
                        inputs,
                        output,
                        size_dict,
                        max_neighbors=2,
                        simplify=False,
                    )
                    self.assertEqual(native_path, reference_path)
                    self.assert_optimizer_state_parity(native, reference)

                    native_linear = native(
                        inputs,
                        output,
                        size_dict,
                        costmod=0.75,
                        temperature=0.0,
                    )
                    reference_linear = reference(
                        inputs,
                        output,
                        size_dict,
                        costmod=0.75,
                        temperature=0.0,
                    )
                    self.assert_result_parity(native_linear, reference_linear)
                    self.assert_optimizer_state_parity(native, reference)

                    native_tree = native.search(
                        inputs,
                        output,
                        size_dict,
                        costmod=(0.2, 1.5),
                        temperature=(0.05, 0.2),
                        max_neighbors=0,
                        simplify=False,
                    )
                    reference_tree = reference.search(
                        inputs,
                        output,
                        size_dict,
                        costmod=(0.2, 1.5),
                        temperature=(0.05, 0.2),
                        max_neighbors=0,
                        simplify=False,
                    )
                    self.assertIs(native.tree, native_tree)
                    self.assertIs(reference.tree, reference_tree)
                    self.assert_tree_parity(native_tree, reference_tree)
                    self.assert_optimizer_state_parity(native, reference)

    def test_optimizer_normalization_and_error_parity(self) -> None:
        inputs = (("a", "x"), ("b", "x"))
        output = ("a", "b")
        size_dict = {"a": 2, "b": 2, "x": 4}

        native = RandomGreedyOptimizer(
            max_repeats=3,
            costmod=1.0,
            temperature=0.2,
            seed=31,
            accel=False,
            parallel=False,
        )
        reference = make_reference_optimizer(
            max_repeats=3,
            costmod=1.0,
            temperature=0.2,
            seed=31,
        )
        self.assertEqual(native.costmod, (1.0, 1.0))
        self.assertEqual(native.temperature, (0.2, 0.2))
        self.assert_optimizer_state_parity(native, reference)

        native_path = native.ssa_path(inputs, output, size_dict)
        reference_path = reference.ssa_path(inputs, output, size_dict)
        self.assertEqual(native_path, reference_path)
        self.assert_optimizer_state_parity(native, reference)

        construction_errors = (
            (
                "costmod-int",
                lambda: RandomGreedyOptimizer(costmod=1),
                lambda: make_reference_optimizer(costmod=1),
            ),
            (
                "temperature-int",
                lambda: RandomGreedyOptimizer(temperature=1),
                lambda: make_reference_optimizer(temperature=1),
            ),
            (
                "accel-bogus",
                lambda: RandomGreedyOptimizer(
                    accel="bogus",
                    parallel=False,
                ),
                lambda: ctg.RandomGreedyOptimizer(
                    accel="bogus",
                    parallel=False,
                ),
            ),
        )
        for label, native_call, reference_call in construction_errors:
            with self.subTest(case=label):
                native_error = capture_exception(native_call)
                reference_error = capture_exception(reference_call)
                self.assertIsNotNone(native_error)
                self.assertIs(type(native_error), type(reference_error))
                self.assertEqual(native_error.args, reference_error.args)
                self.assertEqual(str(native_error), str(reference_error))

        native_zero = RandomGreedyOptimizer(
            max_repeats=2,
            temperature=0.0,
            seed=41,
            accel=False,
            parallel=False,
        )
        reference_zero = make_reference_optimizer(
            max_repeats=2,
            temperature=0.0,
            seed=41,
        )
        self.assertEqual(native_zero.temperature, (0.0, 0.0))
        self.assert_optimizer_state_parity(native_zero, reference_zero)

        native_error = capture_exception(
            lambda: native_zero.ssa_path(inputs, output, size_dict)
        )
        reference_error = capture_exception(
            lambda: reference_zero.ssa_path(inputs, output, size_dict)
        )
        self.assertIs(type(native_error), type(reference_error))
        self.assertEqual(native_error.args, reference_error.args)
        self.assertEqual(str(native_error), str(reference_error))
        self.assert_optimizer_state_parity(native_zero, reference_zero)


if __name__ == "__main__":
    unittest.main()
