"""Strict HyperOptimizer differential tests against cotengra 0.8.3.

Every expected path, trial, score, RNG state, warning, and exception in this
module is produced by cotengra's pure-Python serial implementation.
"""

from __future__ import annotations

import copy
import functools
import math
import random
import unittest
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import pytest

ctg = pytest.importorskip("cotengra")
if ctg.__version__ != "0.8.3":
    pytest.skip(
        "planning parity tests require cotengra==0.8.3; "
        f"found {ctg.__version__!r}",
        allow_module_level=True,
    )

from cotengra import scoring as ctg_scoring
from cotengra.hyperoptimizers import hyper as ctg_hyper
from cotengra.hyperoptimizers import hyper_random as ctg_hyper_random
from cotengra.pathfinders import path_basic as ctg_path_basic
from cotengra.pathfinders import path_greedy as ctg_path_greedy
from cotengra.utils import BadTrial as CotengraBadTrial

from flagquantum.simulation.tensor_network.planning import (
    BadTrial,
    ComboObjective,
    ComputeScore,
    ContractionTree,
    ExactObjective,
    FlopsObjective,
    HyperOptimizer,
    LHSRandomSpace,
    LimitObjective,
    Objective,
    RandomOptLib,
    RandomSampler,
    RandomSpace,
    SizeObjective,
    WriteObjective,
    get_hyper_constants,
    get_hyper_space,
    get_score_fn,
    trial_greedy,
)

pytestmark = pytest.mark.unit


# cotengra's reference driver should use the pure-Python greedy function even
# if an optional cotengrust package happens to be installed. Apply the patch
# only for the lifetime of each test so discovery cannot contaminate later
# modules.
_ORIGINAL_SSA_GREEDY_OPTIMIZE = ctg_path_greedy.ssa_greedy_optimize
_PURE_PYTHON_SSA_GREEDY_OPTIMIZE = functools.partial(
    ctg_path_basic.optimize_greedy,
    use_ssa=True,
)


def restore_cotengra_reference_backend() -> None:
    ctg_path_greedy.ssa_greedy_optimize = _ORIGINAL_SSA_GREEDY_OPTIMIZE


unittest.addModuleCleanup(restore_cotengra_reference_backend)


def normalize_path(
    path: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...] | None:
    if path is None:
        return None
    return tuple(tuple(int(index) for index in step) for step in path)


def random_network(
    seed: int,
) -> tuple[
    tuple[tuple[Hashable, ...], ...],
    tuple[Hashable, ...],
    dict[Hashable, int],
]:
    rng = random.Random(0x2B00C7E + seed)
    n_nodes = rng.randint(3, 7)
    n_labels = rng.randint(max(2, n_nodes - 1), n_nodes + 4)
    terms: list[list[Hashable]] = [[] for _ in range(n_nodes)]
    size_dict: dict[Hashable, int] = {}
    output: list[Hashable] = []

    for label_index in range(n_labels):
        label = f"h{seed}l{label_index}"
        size_dict[label] = rng.choice((1, 2, 2, 3, 4))
        occurrence_count = rng.randint(1, 3)
        for _ in range(occurrence_count):
            terms[rng.randrange(n_nodes)].append(label)
        if occurrence_count == 1 or rng.random() < 0.45:
            output.append(label)

    for term in terms:
        rng.shuffle(term)
    rng.shuffle(output)
    return (
        tuple(tuple(term) for term in terms),
        tuple(output),
        size_dict,
    )


def capture_exception(function: Callable[[], Any]) -> BaseException | None:
    try:
        function()
    except BaseException as error:
        return error
    return None


def canonical_node_signature(tree: Any, node: int) -> tuple[Any, ...]:
    if tree.is_leaf(node):
        return ("leaf", node)
    return (
        "node",
        tuple(
            canonical_node_signature(tree, child)
            for child in tree.children[node]
        ),
    )


def canonical_traversal(tree: Any) -> tuple[tuple[tuple[Any, ...], ...], ...]:
    return tuple(
        tuple(canonical_node_signature(tree, node) for node in step)
        for step in tree.traverse()
    )


def make_reference_optimizer(**kwargs: Any) -> ctg.HyperOptimizer:
    options = {
        "parallel": False,
        "progbar": False,
        "simulated_annealing_opts": None,
        "slicing_opts": None,
        "slicing_reconf_opts": None,
        "reconf_opts": None,
    }
    options.update(kwargs)
    optimizer = ctg.HyperOptimizer(**options)
    if optimizer._pool is not None:
        raise AssertionError("reference optimizer unexpectedly created a pool")
    return optimizer


def deterministic_best(optimizer: Any) -> dict[str, Any]:
    return {
        key: copy.deepcopy(value)
        for key, value in optimizer.best.items()
        if key not in ("tree", "time")
    }


def stats_dict(tree: Any) -> dict[str, int]:
    stats = tree.contract_stats()
    if isinstance(stats, Mapping):
        return dict(stats)
    return {
        "flops": stats.flops,
        "write": stats.write,
        "size": stats.size,
    }


class HyperCotengraParityTests(unittest.TestCase):
    """Exact-value parity checks for greedy HyperOptimizer and its drivers."""

    def setUp(self) -> None:
        ctg_path_greedy.ssa_greedy_optimize = (
            _PURE_PYTHON_SSA_GREEDY_OPTIMIZE
        )

    def tearDown(self) -> None:
        restore_cotengra_reference_backend()

    def assertTreeParity(
        self,
        native: ContractionTree,
        reference: ctg.ContractionTree,
    ) -> None:
        self.assertEqual(native.N, reference.N)
        self.assertEqual(native.root, reference.root)
        self.assertEqual(
            canonical_node_signature(native, native.root),
            canonical_node_signature(reference, reference.root),
        )
        self.assertEqual(
            normalize_path(native.get_path()),
            normalize_path(reference.get_path()),
        )
        self.assertEqual(
            normalize_path(native.get_ssa_path()),
            normalize_path(reference.get_ssa_path()),
        )
        self.assertEqual(
            canonical_traversal(native),
            canonical_traversal(reference),
        )
        self.assertEqual(stats_dict(native), reference.contract_stats())
        self.assertEqual(native.total_flops(), reference.total_flops())
        self.assertEqual(native.max_size(), reference.max_size())
        self.assertEqual(native.multiplicity, reference.multiplicity)
        self.assertEqual(
            type(native.get_default_objective()).__name__,
            type(reference.get_default_objective()).__name__,
        )
        if isinstance(native.get_default_objective(), Objective):
            self.assertEqual(
                repr(native.get_default_objective()),
                repr(reference.get_default_objective()),
            )
        self.assertEqual(native.get_score(), reference.get_score())

    def assertOptimizerParity(
        self,
        native: HyperOptimizer,
        reference: ctg.HyperOptimizer,
    ) -> None:
        self.assertEqual(native.max_repeats, reference.max_repeats)
        self.assertEqual(native._methods, reference._methods)
        self.assertEqual(native._constants, reference._constants)
        self.assertEqual(native.max_time, reference.max_time)
        self.assertEqual(native.progbar, reference.progbar)
        self.assertIsNone(native._pool)
        self.assertEqual(native._pool, reference._pool)
        self.assertEqual(native._nworkers, 1)
        self.assertEqual(native.best_score, reference.best_score)
        self.assertEqual(
            native.trials_since_best,
            reference.trials_since_best,
        )
        self.assertEqual(native.method_choices, reference.method_choices)
        self.assertEqual(native.param_choices, reference.param_choices)
        self.assertEqual(native.scores, reference.scores)
        self.assertEqual(native.costs_flops, reference.costs_flops)
        self.assertEqual(native.costs_write, reference.costs_write)
        self.assertEqual(native.costs_size, reference.costs_size)
        self.assertEqual(
            deterministic_best(native),
            deterministic_best(reference),
        )
        self.assertEqual(len(native.times), len(reference.times))
        for native_time, reference_time in zip(native.times, reference.times):
            self.assertGreaterEqual(native_time, 0.0)
            self.assertGreaterEqual(reference_time, 0.0)

        native_rng = native._optimizer.sampler.rng
        reference_rng = reference._optimizer.sampler.rng
        self.assertEqual(
            native_rng.getstate(),
            reference_rng.getstate(),
        )

        for sort in (None, "method", "combo", "size", "flops", "write", "other"):
            with self.subTest(sort=sort):
                self.assertEqual(
                    native.get_trials(sort=sort),
                    reference.get_trials(sort=sort),
                )

        if "tree" in native.best:
            self.assertIn("tree", reference.best)
            self.assertIs(native.tree, native.get_tree())
            self.assertTreeParity(native.tree, reference.tree)
            self.assertEqual(
                normalize_path(native.path),
                normalize_path(reference.path),
            )
        else:
            self.assertNotIn("tree", reference.best)

    def run_optimizer_pair(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
        *,
        global_seed: int,
        native_kwargs: Mapping[str, Any],
        reference_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[HyperOptimizer, ctg.HyperOptimizer, Any, Any]:
        if reference_kwargs is None:
            reference_kwargs = native_kwargs

        random.seed(global_seed)
        native = HyperOptimizer(**copy.deepcopy(dict(native_kwargs)))
        native.search(inputs, output, size_dict)
        native_global_state = random.getstate()

        random.seed(global_seed)
        reference = make_reference_optimizer(
            **copy.deepcopy(dict(reference_kwargs))
        )
        reference.search(inputs, output, size_dict)
        reference_global_state = random.getstate()

        return (
            native,
            reference,
            native_global_state,
            reference_global_state,
        )

    def test_random_space_all_types_and_rng_state(self) -> None:
        space = {
            "b": {"type": "BOOL"},
            "i": {"type": "INT", "min": -2, "max": 4},
            "s": {"type": "STRING", "options": ("red", "green", "blue")},
            "f": {"type": "FLOAT", "min": -1.5, "max": 3.5},
            "e": {"type": "FLOAT_EXP", "min": 0.001, "max": 2.0},
        }
        native = RandomSpace(space, seed=9182)
        reference = ctg_hyper_random.RandomSpace(space, seed=9182)
        for _ in range(32):
            self.assertEqual(native.sample(), reference.sample())
            self.assertEqual(native.rng.getstate(), reference.rng.getstate())

        native_rng = random.Random(77)
        reference_rng = random.Random(77)
        native_shared = RandomSpace(space, seed=native_rng)
        reference_shared = ctg_hyper_random.RandomSpace(
            space,
            seed=reference_rng,
        )
        for _ in range(8):
            self.assertEqual(
                native_shared.sample(),
                reference_shared.sample(),
            )
            self.assertEqual(
                native_rng.getstate(),
                reference_rng.getstate(),
            )

        native_error = capture_exception(
            lambda: RandomSpace({"x": {"type": "UNKNOWN"}}, seed=0)
        )
        reference_error = capture_exception(
            lambda: ctg_hyper_random.RandomSpace(
                {"x": {"type": "UNKNOWN"}},
                seed=0,
            )
        )
        self.assertIs(type(native_error), type(reference_error))
        self.assertEqual(native_error.args, reference_error.args)
        self.assertEqual(str(native_error), str(reference_error))

    def test_lhs_random_space_sequence_fallback_and_rng(self) -> None:
        space = {
            "b": {"type": "BOOL"},
            "i": {"type": "INT", "min": 0, "max": 5},
            "s": {"type": "STRING", "options": ["a", "b", "c"]},
            "f": {"type": "FLOAT", "min": -2.0, "max": 3.0},
            "e": {"type": "FLOAT_EXP", "min": 0.001, "max": 1.0},
        }
        for n in (0, 1, 2, 5, 9):
            with self.subTest(n=n):
                native = LHSRandomSpace(space, n=n, seed=401 + n)
                reference = ctg_hyper_random.LHSRandomSpace(
                    space,
                    n=n,
                    seed=401 + n,
                )
                self.assertEqual(native._samples, reference._samples)
                for draw_index in range(max(n + 5, 8)):
                    with self.subTest(n=n, draw=draw_index):
                        self.assertEqual(
                            native.sample(),
                            reference.sample(),
                        )
                        self.assertEqual(
                            native.rng.getstate(),
                            reference.rng.getstate(),
                        )

        native_rng = random.Random(1234)
        reference_rng = random.Random(1234)
        native = LHSRandomSpace(space, n=4, seed=native_rng)
        reference = ctg_hyper_random.LHSRandomSpace(
            space,
            n=4,
            seed=reference_rng,
        )
        for _ in range(10):
            self.assertEqual(native.sample(), reference.sample())
            self.assertEqual(native_rng.getstate(), reference_rng.getstate())

        native_error = capture_exception(
            lambda: LHSRandomSpace(
                {"x": {"type": "UNKNOWN"}},
                n=2,
                seed=0,
            )
        )
        reference_error = capture_exception(
            lambda: ctg_hyper_random.LHSRandomSpace(
                {"x": {"type": "UNKNOWN"}},
                n=2,
                seed=0,
            )
        )
        self.assertIs(type(native_error), type(reference_error))
        self.assertEqual(native_error.args, reference_error.args)
        self.assertEqual(str(native_error), str(reference_error))

    def test_random_sampler_and_optlib_selection(self) -> None:
        space = get_hyper_space()
        reference_space = ctg_hyper.get_hyper_space()
        reference_constants = ctg_hyper.get_hyper_constants()
        native_constants = get_hyper_constants()
        for method in space:
            with self.subTest(method=method):
                self.assertEqual(space[method], reference_space[method])
                self.assertEqual(
                    native_constants[method],
                    reference_constants[method],
                )

        methods = ["greedy", "random-greedy"]
        for n_samples in (None, -1, 0, 1, 4, 7, 11):
            with self.subTest(n_samples=n_samples):
                native = RandomSampler(
                    methods,
                    space,
                    n_samples=n_samples,
                    seed=345,
                )
                reference = ctg_hyper_random.RandomSampler(
                    methods,
                    space,
                    n_samples=n_samples,
                    seed=345,
                )
                for _ in range(16):
                    self.assertEqual(native.ask(), reference.ask())
                    self.assertEqual(
                        native.rng.getstate(),
                        reference.rng.getstate(),
                    )

        class FakeOptimizer:
            max_repeats = 7

        for lhs in (False, True):
            with self.subTest(lhs=lhs):
                native = RandomOptLib()
                reference = ctg_hyper_random.RandomOptLib()
                native.setup(
                    methods,
                    space,
                    optimizer=FakeOptimizer(),
                    lhs=lhs,
                    seed=909,
                )
                reference.setup(
                    methods,
                    space,
                    optimizer=FakeOptimizer(),
                    lhs=lhs,
                    seed=909,
                )
                for _ in range(12):
                    self.assertEqual(
                        native.get_setting(),
                        reference.get_setting(),
                    )
                    self.assertEqual(
                        native.sampler.rng.getstate(),
                        reference.sampler.rng.getstate(),
                    )

    def test_trial_greedy_jitter_and_gumbel_rng(self) -> None:
        networks = [
            (
                (("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")),
                ("a", "b", "c", "d"),
                {"a": 2, "b": 2, "c": 2, "d": 2, "x": 3, "y": 4},
            ),
            (
                (("a", "a"), ("a", "b"), ("b", "c"), ("c", "a")),
                ("c",),
                {"a": 2, "b": 3, "c": 5},
            ),
            (
                (("a", "x"), ("b", "x"), ("x", "y"), ("c", "y")),
                ("a", "b", "c"),
                {"a": 2, "b": 3, "c": 4, "x": 2, "y": 2},
            ),
        ]
        networks.extend(random_network(seed) for seed in range(8))

        parameter_rows = [
            (0.0, 0.0, 1.0),
            (0.25, 0.0, 0.7),
            (0.0, 0.4, 1.7),
            (0.15, 0.2, 2.3),
        ]
        for network_index, (inputs, output, size_dict) in enumerate(networks):
            for parameter_index, (
                random_strength,
                temperature,
                costmod,
            ) in enumerate(parameter_rows):
                seed = (
                    50000
                    + 100 * network_index
                    + 10 * parameter_index
                )
                kwargs = {
                    "random_strength": random_strength,
                    "temperature": temperature,
                    "costmod": costmod,
                }
                with self.subTest(
                    network=network_index,
                    parameters=parameter_index,
                ):
                    random.seed(seed)
                    native = trial_greedy(
                        inputs,
                        output,
                        size_dict,
                        **kwargs,
                    )
                    native_state = random.getstate()

                    random.seed(seed)
                    reference = ctg_path_greedy.trial_greedy(
                        inputs,
                        output,
                        size_dict,
                        **kwargs,
                    )
                    reference_state = random.getstate()

                    self.assertTreeParity(native, reference)
                    self.assertEqual(native_state, reference_state)
                    self.assertEqual(native.size_dict, dict(size_dict))
                    self.assertEqual(reference.size_dict, dict(size_dict))

    def test_hyper_optimizer_parameter_matrix(self) -> None:
        networks = [
            (
                (("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")),
                ("a", "b", "c", "d"),
                {"a": 2, "b": 2, "c": 2, "d": 2, "x": 3, "y": 4},
            ),
            (
                (("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")),
                ("a", "c"),
                {"a": 2, "b": 3, "c": 4, "d": 2},
            ),
            (
                (("a", "x"), ("x", "y"), ("b", "y"), ("c", "z"), ("z", "x")),
                ("a", "b", "c"),
                {"a": 2, "b": 2, "c": 3, "x": 2, "y": 2, "z": 2},
            ),
        ]
        networks.extend(random_network(seed) for seed in range(10))

        configs = [
            {
                "methods": "greedy",
                "minimize": "flops",
                "max_repeats": 4,
                "optlib": "random",
                "optlib_opts": {"seed": 11},
                "score_compression": 0.75,
            },
            {
                "methods": ("random-greedy",),
                "minimize": "write",
                "max_repeats": 5,
                "optlib": "random-uniform",
                "optlib_opts": {"seed": 22},
                "score_compression": 0.5,
            },
            {
                "methods": ("greedy", "random-greedy"),
                "minimize": "size",
                "max_repeats": 6,
                "optlib": "random",
                "optlib_opts": {"seed": 33},
                "score_compression": 1.0,
            },
            {
                "methods": ("greedy", "random-greedy"),
                "minimize": "combo-128",
                "max_repeats": 5,
                "optlib": "random-uniform",
                "optlib_opts": {"seed": 44},
                "score_compression": 1.5,
            },
            {
                "methods": ("greedy", "random-greedy"),
                "minimize": "combo",
                "max_repeats": 7,
                "optlib": "random",
                "optlib_opts": {"seed": 55},
                "score_compression": 0.8,
            },
        ]

        for network_index, (inputs, output, size_dict) in enumerate(networks):
            for config_index, config in enumerate(configs):
                with self.subTest(
                    network=network_index,
                    config=config_index,
                ):
                    options = {
                        "parallel": False,
                        "progbar": False,
                        "simulated_annealing_opts": None,
                        "slicing_opts": None,
                        "slicing_reconf_opts": None,
                        "reconf_opts": None,
                        **config,
                    }
                    seed = (
                        60000
                        + 100 * network_index
                        + 7 * config_index
                    )
                    (
                        native,
                        reference,
                        native_global,
                        reference_global,
                    ) = self.run_optimizer_pair(
                        inputs,
                        output,
                        size_dict,
                        global_seed=seed,
                        native_kwargs=options,
                    )
                    self.assertOptimizerParity(native, reference)
                    self.assertEqual(native_global, reference_global)

    def test_hyper_optimizer_custom_configuration(self) -> None:
        inputs, output, size_dict = random_network(31)

        def objective(trial: Mapping[str, Any]) -> float:
            stats = stats_dict(trial["tree"])
            trial.setdefault("flops", stats["flops"])
            trial.setdefault("write", stats["write"])
            trial.setdefault("size", stats["size"])
            return (
                math.log2(stats["flops"] + 12 * stats["write"])
                + 0.001 * stats["size"]
            )

        space = {
            "greedy": {
                "costmod": {"type": "FLOAT", "min": 0.2, "max": 2.0},
                "temperature": {
                    "type": "FLOAT_EXP",
                    "min": 0.005,
                    "max": 0.5,
                },
            },
            "random-greedy": {
                "costmod": {"type": "FLOAT", "min": 0.5, "max": 1.5},
            },
        }
        constants = {
            "greedy": {"costmod": 1.25},
            "random-greedy": {"temperature": 0.0},
        }
        options = {
            "methods": ("greedy", "random-greedy"),
            "minimize": objective,
            "max_repeats": 8,
            "parallel": False,
            "progbar": False,
            "simulated_annealing_opts": None,
            "slicing_opts": None,
            "slicing_reconf_opts": None,
            "reconf_opts": None,
            "optlib": "random",
            "optlib_opts": {"seed": 73, "lhs": True},
            "space": space,
            "constants": constants,
            "score_compression": 0.6,
            "max_training_steps": 2,
        }
        (
            native,
            reference,
            native_global,
            reference_global,
        ) = self.run_optimizer_pair(
            inputs,
            output,
            size_dict,
            global_seed=818,
            native_kwargs=options,
        )
        self.assertOptimizerParity(native, reference)
        self.assertEqual(native_global, reference_global)
        expected_constants = {
            "greedy": {"costmod": 1.25},
            "random-greedy": {
                "temperature": 0.0,
                "random_strength": 0.0,
            },
        }
        self.assertEqual(native._constants, expected_constants)
        self.assertEqual(reference._constants, expected_constants)

        # optlib_opts takes precedence over keyword options.
        random.seed(8)
        native_precedence = HyperOptimizer(
            methods="greedy",
            minimize="flops",
            max_repeats=3,
            parallel=False,
            progbar=False,
            simulated_annealing_opts=None,
            slicing_opts=None,
            slicing_reconf_opts=None,
            reconf_opts=None,
            optlib="random",
            seed=99,
            optlib_opts={"seed": 12},
        )
        native_precedence.search(inputs, output, size_dict)
        random.seed(8)
        reference_precedence = make_reference_optimizer(
            methods="greedy",
            minimize="flops",
            max_repeats=3,
            optlib="random",
            seed=99,
            optlib_opts={"seed": 12},
        )
        reference_precedence.search(inputs, output, size_dict)
        self.assertOptimizerParity(
            native_precedence,
            reference_precedence,
        )

    def test_max_training_steps_report_filter(self) -> None:
        inputs, output, size_dict = random_network(47)

        for max_training_steps in (0, 1, 2, 4, None):
            with self.subTest(max_training_steps=max_training_steps):
                kwargs = {
                    "methods": ("greedy", "random-greedy"),
                    "minimize": "flops",
                    "max_repeats": 7,
                    "parallel": False,
                    "progbar": False,
                    "simulated_annealing_opts": None,
                    "slicing_opts": None,
                    "slicing_reconf_opts": None,
                    "reconf_opts": None,
                    "optlib": "random",
                    "optlib_opts": {"seed": 88},
                    "max_training_steps": max_training_steps,
                }
                random.seed(901)
                native = HyperOptimizer(**copy.deepcopy(kwargs))
                native_reports: list[tuple[dict[str, Any], float]] = []

                def native_report(
                    setting: dict[str, Any],
                    trial: dict[str, Any],
                    score: float,
                    reports: list[tuple[dict[str, Any], float]] = native_reports,
                ) -> None:
                    reports.append((copy.deepcopy(setting), score))

                native._optimizer.report_result = native_report
                native.search(inputs, output, size_dict)

                random.seed(901)
                reference = make_reference_optimizer(
                    **copy.deepcopy(kwargs)
                )
                reference_reports: list[
                    tuple[dict[str, Any], float]
                ] = []

                def reference_report(
                    setting: dict[str, Any],
                    trial: dict[str, Any],
                    score: float,
                    reports: list[
                        tuple[dict[str, Any], float]
                    ] = reference_reports,
                ) -> None:
                    reports.append((copy.deepcopy(setting), score))

                reference._optimizer.report_result = reference_report
                reference.search(inputs, output, size_dict)

                self.assertEqual(native_reports, reference_reports)
                self.assertOptimizerParity(native, reference)
                if max_training_steps == 0:
                    self.assertGreaterEqual(len(native_reports), 1)

    def test_repeated_search_state_and_call_interfaces(self) -> None:
        networks = [
            random_network(11),
            (
                (("a", "x"), ("b", "x"), ("b", "y"), ("c", "y")),
                ("a", "c"),
                {"a": 2, "b": 3, "c": 4, "x": 2, "y": 2},
            ),
            random_network(12),
        ]
        kwargs = {
            "methods": ("greedy", "random-greedy"),
            "minimize": "combo-64",
            "max_repeats": 4,
            "parallel": False,
            "progbar": False,
            "simulated_annealing_opts": None,
            "slicing_opts": None,
            "slicing_reconf_opts": None,
            "reconf_opts": None,
            "optlib": "random",
            "optlib_opts": {"seed": 193},
        }

        def snapshot(optimizer: Any, global_state: Any) -> dict[str, Any]:
            data = {
                "method_choices": list(optimizer.method_choices),
                "param_choices": copy.deepcopy(optimizer.param_choices),
                "scores": list(optimizer.scores),
                "flops": list(optimizer.costs_flops),
                "write": list(optimizer.costs_write),
                "size": list(optimizer.costs_size),
                "best_score": optimizer.best_score,
                "trials_since_best": optimizer.trials_since_best,
                "best": deterministic_best(optimizer),
                "sampler_rng": (
                    optimizer._optimizer.sampler.rng.getstate()
                ),
                "global_rng": global_state,
            }
            if "tree" in optimizer.best:
                data["tree"] = (
                    normalize_path(optimizer.tree.get_path()),
                    normalize_path(optimizer.tree.get_ssa_path()),
                    stats_dict(optimizer.tree),
                )
            return data

        random.seed(604)
        native = HyperOptimizer(**copy.deepcopy(kwargs))
        native_snapshots = []
        native._search(*networks[0])
        native_snapshots.append(snapshot(native, random.getstate()))
        native_tree_2 = native.search(*networks[1])
        native_snapshots.append(snapshot(native, random.getstate()))
        native_path_3 = native(*networks[2], memory_limit=None)
        native_snapshots.append(snapshot(native, random.getstate()))

        random.seed(604)
        reference = make_reference_optimizer(**copy.deepcopy(kwargs))
        reference_snapshots = []
        reference._search(*networks[0])
        reference_snapshots.append(snapshot(reference, random.getstate()))
        reference_tree_2 = reference.search(*networks[1])
        reference_snapshots.append(snapshot(reference, random.getstate()))
        reference_path_3 = reference(
            *networks[2],
            memory_limit=None,
        )
        reference_snapshots.append(
            snapshot(reference, random.getstate())
        )

        self.assertEqual(native_snapshots, reference_snapshots)
        self.assertOptimizerParity(native, reference)
        self.assertTreeParity(native_tree_2, reference_tree_2)
        self.assertIsInstance(native_path_3, tuple)
        self.assertEqual(
            normalize_path(native_path_3),
            normalize_path(reference_path_3),
        )
        self.assertEqual(native_path_3, reference_path_3)
        self.assertIs(native.tree, native.get_tree())

    def test_small_networks_and_limit_objective_defect(self) -> None:
        small_networks = [
            (((),), (), {}),
            ((("a",),), ("a",), {"a": 4}),
            ((("a", "x"), ("b", "x")), ("a", "b"), {"a": 2, "b": 3, "x": 4}),
            (
                (("a", "a"), ("a", "b")),
                ("a", "b"),
                {"a": 2, "b": 5},
            ),
        ]
        for network_index, (inputs, output, size_dict) in enumerate(
            small_networks
        ):
            for methods in ("greedy", ("random-greedy",)):
                for minimize in ("flops", "combo-32"):
                    with self.subTest(
                        network=network_index,
                        methods=methods,
                        minimize=minimize,
                    ):
                        options = {
                            "methods": methods,
                            "minimize": minimize,
                            "max_repeats": 3,
                            "parallel": False,
                            "progbar": False,
                            "simulated_annealing_opts": None,
                            "slicing_opts": None,
                            "slicing_reconf_opts": None,
                            "reconf_opts": None,
                            "optlib": "random",
                            "optlib_opts": {"seed": 91},
                        }
                        (
                            native,
                            reference,
                            native_global,
                            reference_global,
                        ) = self.run_optimizer_pair(
                            inputs,
                            output,
                            size_dict,
                            global_seed=222,
                            native_kwargs=options,
                        )
                        self.assertOptimizerParity(native, reference)
                        self.assertEqual(native_global, reference_global)

        limit_networks = [
            (((),), (), {}),
            ((("a", "x"), ("b", "x")), ("a", "b"), {"a": 2, "b": 3, "x": 4}),
            (
                (("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")),
                ("a", "b", "c", "d"),
                {"a": 2, "b": 2, "c": 2, "d": 2, "x": 3, "y": 4},
            ),
        ]
        for network_index, (inputs, output, size_dict) in enumerate(
            limit_networks
        ):
            with self.subTest(limit_network=network_index):
                options = {
                    "methods": ("greedy", "random-greedy"),
                    "minimize": "limit-64",
                    "max_repeats": 2,
                    "parallel": False,
                    "progbar": False,
                    "simulated_annealing_opts": None,
                    "slicing_opts": None,
                    "slicing_reconf_opts": None,
                    "reconf_opts": None,
                    "optlib": "random",
                    "optlib_opts": {"seed": 52},
                }
                random.seed(333)
                native = HyperOptimizer(**copy.deepcopy(options))
                native_error = capture_exception(
                    lambda: native.search(inputs, output, size_dict)
                )
                native_global = random.getstate()

                random.seed(333)
                reference = make_reference_optimizer(
                    **copy.deepcopy(options)
                )
                reference_error = capture_exception(
                    lambda: reference.search(inputs, output, size_dict)
                )
                reference_global = random.getstate()

                self.assertIsInstance(native_error, KeyError)
                self.assertIs(type(native_error), type(reference_error))
                self.assertEqual(native_error.args, reference_error.args)
                self.assertEqual(str(native_error), str(reference_error))
                self.assertEqual(native_global, reference_global)
                self.assertEqual(native.method_choices, reference.method_choices)
                self.assertEqual(native.param_choices, reference.param_choices)
                self.assertEqual(native.costs_flops, reference.costs_flops)
                self.assertEqual(native.best_score, reference.best_score)
                self.assertEqual(
                    native._optimizer.sampler.rng.getstate(),
                    reference._optimizer.sampler.rng.getstate(),
                )

    def test_max_time_stop_modes(self) -> None:
        inputs, output, size_dict = random_network(71)
        base = {
            "methods": ("greedy", "random-greedy"),
            "minimize": "flops",
            "max_repeats": 8,
            "parallel": False,
            "progbar": False,
            "simulated_annealing_opts": None,
            "slicing_opts": None,
            "slicing_reconf_opts": None,
            "reconf_opts": None,
            "optlib": "random",
            "optlib_opts": {"seed": 62},
        }
        for max_time in (0.0, "rate:1e30"):
            with self.subTest(max_time=max_time):
                options = {**base, "max_time": max_time}
                (
                    native,
                    reference,
                    native_global,
                    reference_global,
                ) = self.run_optimizer_pair(
                    inputs,
                    output,
                    size_dict,
                    global_seed=749,
                    native_kwargs=options,
                )
                self.assertEqual(len(native.scores), 1)
                self.assertEqual(len(reference.scores), 1)
                self.assertOptimizerParity(native, reference)
                self.assertEqual(native_global, reference_global)

        class SequenceObjective:
            def __init__(self) -> None:
                self.index = 0

            def __call__(self, trial: Mapping[str, Any]) -> float:
                stats = stats_dict(trial["tree"])
                trial.setdefault("flops", stats["flops"])
                trial.setdefault("write", stats["write"])
                trial.setdefault("size", stats["size"])
                value = float(self.index + 1)
                self.index += 1
                return value

        for amount in (0, 1, 2):
            with self.subTest(equilibrium=amount):
                native_options = {
                    **base,
                    "minimize": SequenceObjective(),
                    "max_time": f"equil:{amount}",
                }
                reference_options = {
                    **base,
                    "minimize": SequenceObjective(),
                    "max_time": f"equil:{amount}",
                }
                (
                    native,
                    reference,
                    native_global,
                    reference_global,
                ) = self.run_optimizer_pair(
                    inputs,
                    output,
                    size_dict,
                    global_seed=750 + amount,
                    native_kwargs=native_options,
                    reference_kwargs=reference_options,
                )
                self.assertEqual(len(native.scores), amount + 2)
                self.assertOptimizerParity(native, reference)
                self.assertEqual(native_global, reference_global)

    def test_compute_score_errors_warnings_and_smudge(self) -> None:
        def native_success() -> dict[str, Any]:
            return {"value": 8.0}

        def reference_success() -> dict[str, Any]:
            return {"value": 8.0}

        score_fn = lambda trial: math.log2(trial["value"])
        for compression, smudge, seed in (
            (0.75, 1e-6, 0),
            (0.5, 0.0, 11),
            (1.0, 1e-4, 91),
            (1.5, 1e-5, 101),
        ):
            with self.subTest(
                compression=compression,
                smudge=smudge,
                seed=seed,
            ):
                native = ComputeScore(
                    native_success,
                    score_fn,
                    score_compression=compression,
                    score_smudge=smudge,
                    seed=seed,
                )
                reference = ctg_hyper.ComputeScore(
                    reference_success,
                    score_fn,
                    score_compression=compression,
                    score_smudge=smudge,
                    seed=seed,
                )
                for _ in range(5):
                    native_trial = native()
                    reference_trial = reference()
                    self.assertGreaterEqual(native_trial.pop("time"), 0.0)
                    self.assertGreaterEqual(reference_trial.pop("time"), 0.0)
                    self.assertEqual(native_trial, reference_trial)
                    self.assertEqual(
                        native.rng.getstate(),
                        reference.rng.getstate(),
                    )

        def raise_bad_native() -> dict[str, Any]:
            raise BadTrial("bad trial")

        def raise_bad_reference() -> dict[str, Any]:
            raise CotengraBadTrial("bad trial")

        native_bad = ComputeScore(raise_bad_native, score_fn, seed=17)
        reference_bad = ctg_hyper.ComputeScore(
            raise_bad_reference,
            score_fn,
            seed=17,
        )
        native_bad_trial = native_bad()
        reference_bad_trial = reference_bad()
        native_bad_trial.pop("time")
        reference_bad_trial.pop("time")
        self.assertEqual(native_bad_trial, reference_bad_trial)
        self.assertEqual(native_bad.rng.getstate(), reference_bad.rng.getstate())

        for mode in ("raise", "warn", "ignore"):
            with self.subTest(mode=mode):
                def fail_native() -> dict[str, Any]:
                    raise ValueError("boom")

                def fail_reference() -> dict[str, Any]:
                    raise ValueError("boom")

                native = ComputeScore(
                    fail_native,
                    score_fn,
                    on_trial_error=mode,
                    seed=19,
                )
                reference = ctg_hyper.ComputeScore(
                    fail_reference,
                    score_fn,
                    on_trial_error=mode,
                    seed=19,
                )
                with warnings.catch_warnings(record=True) as native_warnings:
                    warnings.simplefilter("always")
                    native_error = capture_exception(native)
                with warnings.catch_warnings(record=True) as reference_warnings:
                    warnings.simplefilter("always")
                    reference_error = capture_exception(reference)

                if mode == "raise":
                    self.assertIs(type(native_error), type(reference_error))
                    self.assertEqual(native_error.args, reference_error.args)
                    self.assertEqual(str(native_error), str(reference_error))
                else:
                    self.assertIsNone(native_error)
                    self.assertIsNone(reference_error)
                    native_trial = native()
                    reference_trial = reference()
                    native_trial.pop("time")
                    reference_trial.pop("time")
                    self.assertEqual(native_trial, reference_trial)

                self.assertEqual(len(native_warnings), len(reference_warnings))
                for native_warning, reference_warning in zip(
                    native_warnings,
                    reference_warnings,
                ):
                    self.assertEqual(
                        native_warning.category,
                        reference_warning.category,
                    )
                    self.assertEqual(
                        str(native_warning.message),
                        str(reference_warning.message),
                    )
                self.assertEqual(native.rng.getstate(), reference.rng.getstate())

        native_invalid = capture_exception(
            lambda: ComputeScore(
                native_success,
                score_fn,
                on_trial_error="invalid",
            )
        )
        reference_invalid = capture_exception(
            lambda: ctg_hyper.ComputeScore(
                reference_success,
                score_fn,
                on_trial_error="invalid",
            )
        )
        self.assertIs(type(native_invalid), type(reference_invalid))
        self.assertEqual(native_invalid.args, reference_invalid.args)

    def test_exact_objectives_and_tree_targets(self) -> None:
        names = (
            "flops",
            "write",
            "size",
            "combo",
            "combo-1",
            "combo:2.5",
            "limit",
            "limit-64",
            "limit:32.5",
        )
        for name in names:
            with self.subTest(name=name):
                native = get_score_fn(name)
                reference = ctg_scoring.get_score_fn(name)
                self.assertEqual(
                    type(native).__name__,
                    type(reference).__name__,
                )
                self.assertEqual(repr(native), repr(reference))
                self.assertEqual(hash(native), hash(reference))
                self.assertIs(get_score_fn(name), native)
                for attribute in (
                    "factor",
                    "secondary_weight",
                ):
                    if hasattr(reference, attribute):
                        self.assertEqual(
                            getattr(native, attribute),
                            getattr(reference, attribute),
                        )

        self.assertIsInstance(get_score_fn("flops"), FlopsObjective)
        self.assertIsInstance(get_score_fn("write"), WriteObjective)
        self.assertIsInstance(get_score_fn("size"), SizeObjective)
        self.assertIsInstance(get_score_fn("combo"), ComboObjective)
        self.assertIsInstance(get_score_fn("limit"), LimitObjective)
        self.assertIsInstance(get_score_fn("flops"), ExactObjective)

        def custom(trial: Mapping[str, Any]) -> float:
            return 1.0

        self.assertIs(get_score_fn(custom), custom)
        for invalid in ("bad", "flops-compressed", "", None, 1):
            with self.subTest(invalid=invalid):
                native_error = capture_exception(
                    lambda invalid=invalid: get_score_fn(invalid)
                )
                self.assertIsNotNone(native_error)
                if isinstance(invalid, str):
                    self.assertIsInstance(native_error, ValueError)

        inputs = (
            ("a", "x"),
            ("b", "x"),
            ("c", "y"),
            ("d", "y"),
        )
        output = ("a", "b", "c", "d")
        size_dict = {"a": 2, "b": 2, "c": 2, "d": 2, "x": 3, "y": 4}
        ssa_path = ((0, 1), (2, 3), (4, 5))
        native_tree = ContractionTree.from_ssa_path(
            inputs,
            output,
            size_dict,
            ssa_path,
        )
        reference_tree = ctg.ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=ssa_path,
            autocomplete=False,
        )

        for factor in (64, 1, 2.5):
            for combine in (sum, max):
                for log in (None, 2, 10):
                    with self.subTest(
                        factor=factor,
                        combine=combine,
                        log=log,
                    ):
                        self.assertEqual(
                            native_tree.combo_cost(
                                factor=factor,
                                combine=combine,
                                log=log,
                            ),
                            reference_tree.combo_cost(
                                factor=factor,
                                combine=combine,
                                log=log,
                            ),
                        )
                        self.assertEqual(
                            native_tree.total_cost(
                                factor=factor,
                                combine=combine,
                                log=log,
                            ),
                            reference_tree.total_cost(
                                factor=factor,
                                combine=combine,
                                log=log,
                            ),
                        )

        native_tree.multiplicity = 3
        reference_tree.multiplicity = 3
        self.assertEqual(
            native_tree.combo_cost(factor=8, combine=max),
            reference_tree.combo_cost(factor=8, combine=max),
        )

        for name in names:
            with self.subTest(target=name):
                native_objective = get_score_fn(name)
                reference_objective = ctg_scoring.get_score_fn(name)
                native_trial: dict[str, Any] = {"tree": native_tree}
                reference_trial: dict[str, Any] = {"tree": reference_tree}
                self.assertEqual(
                    native_objective(native_trial),
                    reference_objective(reference_trial),
                )
                self.assertEqual(
                    set(native_trial),
                    set(reference_trial),
                )
                for key in ("flops", "write", "size"):
                    if key in reference_trial:
                        self.assertEqual(
                            native_trial[key],
                            reference_trial[key],
                        )

        local_kwargs_rows = [
            {"flops": 8, "write": 3, "size": 5},
            {"flops": [4, 12], "write": [2, 3], "size": [2, 3]},
        ]
        for kwargs in local_kwargs_rows:
            for name in names:
                native_objective = get_score_fn(name)
                reference_objective = ctg_scoring.get_score_fn(name)
                self.assertEqual(
                    native_objective.score_local(**kwargs),
                    reference_objective.score_local(**kwargs),
                )

        native_tree.set_default_objective("combo-32")
        reference_tree.set_default_objective("combo-32")
        self.assertEqual(
            native_tree.get_default_combo_factor(),
            reference_tree.get_default_combo_factor(),
        )
        self.assertEqual(
            native_tree.get_default_combo_factor(),
            32,
        )
        self.assertEqual(native_tree.get_score(), reference_tree.get_score())
        self.assertEqual(
            native_tree.get_score("size"),
            reference_tree.get_score("size"),
        )
        native_tree.set_default_objective(custom)
        reference_tree.set_default_objective(custom)
        self.assertEqual(
            native_tree.get_default_combo_factor(),
            reference_tree.get_default_combo_factor(),
        )
        self.assertEqual(native_tree.get_score(), 1.0)

        scalar_inputs = ((("a",),), ("a",), {"a": 4})
        scalar_ssa: tuple[tuple[int, ...], ...] = ()
        native_scalar = ContractionTree.from_ssa_path(
            scalar_inputs[0],
            scalar_inputs[1],
            scalar_inputs[2],
            scalar_ssa,
        )
        reference_scalar = ctg.ContractionTree.from_path(
            scalar_inputs[0],
            scalar_inputs[1],
            scalar_inputs[2],
            ssa_path=scalar_ssa,
            autocomplete=False,
        )
        for name in names:
            native_trial = {"tree": native_scalar}
            reference_trial = {"tree": reference_scalar}
            self.assertEqual(
                get_score_fn(name)(native_trial),
                ctg_scoring.get_score_fn(name)(reference_trial),
            )
            self.assertEqual(set(native_trial), set(reference_trial))

    def test_native_supported_boundaries(self) -> None:
        valid = {
            "methods": "greedy",
            "optlib": "random",
            "parallel": False,
            "progbar": False,
            "simulated_annealing_opts": None,
            "slicing_opts": None,
            "slicing_reconf_opts": None,
            "reconf_opts": None,
        }
        invalid_arguments = [
            ("default-constructor", {}),
            ("methods-none", {"methods": None}),
            ("methods-empty", {"methods": ()}),
            ("method-unsupported", {"methods": "labels"}),
            (
                "method-list-unsupported",
                {"methods": ("greedy", "labels")},
            ),
            ("optlib-none", {"optlib": None}),
            ("optlib-unsupported", {"optlib": "sses"}),
            ("parallel-true", {"parallel": True}),
            ("parallel-zero", {"parallel": 0}),
            ("parallel-negative", {"parallel": -1}),
            ("parallel-name", {"parallel": "threads"}),
            ("progress", {"progbar": True}),
            (
                "annealing-refinement",
                {"simulated_annealing_opts": {}},
            ),
            ("slicing-refinement", {"slicing_opts": {}}),
            (
                "slicing-reconf-refinement",
                {"slicing_reconf_opts": {}},
            ),
            ("reconf-refinement", {"reconf_opts": {}}),
            ("auto-refinement", {"reconf_opts": "auto"}),
            (
                "compressed-objective",
                {"minimize": "flops-compressed"},
            ),
        ]
        for label, overrides in invalid_arguments:
            with self.subTest(case=label):
                kwargs = {} if label == "default-constructor" else {
                    **valid,
                    **overrides,
                }
                error = capture_exception(
                    lambda kwargs=kwargs: HyperOptimizer(**kwargs)
                )
                self.assertIsInstance(error, (ValueError, TypeError))

        for parallel in (False, None, "auto"):
            with self.subTest(allowed_parallel=parallel):
                optimizer = HyperOptimizer(**{**valid, "parallel": parallel})
                self.assertIsNone(optimizer._pool)
                self.assertEqual(optimizer._nworkers, 1)
                self.assertEqual(optimizer.parallel, parallel)


if __name__ == "__main__":
    unittest.main()
