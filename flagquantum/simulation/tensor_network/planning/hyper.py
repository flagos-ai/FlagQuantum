"""Hyper-optimized greedy planning derived from cotengra 0.8.3.

Derived from ``cotengra/hyperoptimizers/hyper.py``,
``cotengra/hyperoptimizers/hyper_random.py``, and
``cotengra/pathfinders/path_greedy.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under
Apache-2.0. Modifications: native CPU-only, pure-Python
hyper-optimizer surface, adapted to
FlagQuantum's package layout and type annotations, and given explicit
unsupported-option errors. See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import math
import multiprocessing
import random
import re
import time
import warnings
from collections.abc import Generator, Hashable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from importlib.util import find_spec
from typing import Any

from .compressed_tree import ContractionTreeCompressed
from .cost import Objective, get_score_fn
from .greedy import optimize_greedy
from .hyper_cmaes import CMAESOptLib as CMAESOptLib
from .hyper_defaults import (
    TrialTables,
    get_default_hq_methods,
    get_default_optlib,
    progress_description,
)
from .hyper_es import ESOptLib as ESOptLib
from .hyper_neldermead import NelderMeadOptLib as NelderMeadOptLib
from .hyper_nevergrad import NevergradOptLib as NevergradOptLib
from .hyper_optuna import OptunaOptLib as OptunaOptLib
from .hyper_parallel import pool_results
from .hyper_parallel import run_trial as _run_trial
from .hyper_sbplx import SbplxOptLib as SbplxOptLib
from .hyper_skopt import SkoptOptLib as SkoptOptLib
from .optlib import _OPTLIB_DEFAULTS, _OPTLIB_FNS, HyperOptLib, register_hyper_optlib
from .parallel import get_n_workers, parse_parallel_arg, should_nest
from .partition import jitter, jitter_dict
from .path_labels import LABELS_AGGLOM_SPACE, LABELS_SPACE, labels_to_tree
from .path_random import trial_random
from .registry import (
    _HYPER_CONSTANTS,
    _PATH_FNS,
    get_hyper_constants,
    get_hyper_space,
    list_hyper_functions,
    register_hyper_function,
)
from .tree import ContractionTree
from .utils import get_rng as _get_rng


class BadTrialError(Exception):
    """Signal that a sampled trial contraction tree should be discarded."""


BadTrial = BadTrialError


def sample_bool(rng: Any) -> bool:
    return bool(rng.choice([False, True]))


def sample_int(rng: Any, low: int, high: int) -> int:
    return int(rng.randint(low, high))


def sample_option(rng: Any, options: Sequence[Any]) -> Any:
    return rng.choice(options)


def sample_uniform(rng: Any, low: float, high: float) -> float:
    return float(rng.uniform(low, high))


def sample_loguniform(rng: Any, low: float, high: float) -> float:
    return float(2 ** rng.uniform(math.log2(low), math.log2(high)))


class RandomSpace:
    """Independent uniform sampler over one cotengra hyper-parameter space."""

    def __init__(
        self,
        space: Mapping[str, Mapping[str, Any]],
        seed: int | random.Random | None = None,
    ) -> None:
        self.rng = _get_rng(seed)
        self._samplers: dict[str, Any] = {}

        for key, param in space.items():
            if param["type"] == "BOOL":
                self._samplers[key] = sample_bool
            elif param["type"] == "INT":
                self._samplers[key] = functools.partial(
                    sample_int,
                    low=param["min"],
                    high=param["max"],
                )
            elif param["type"] == "STRING":
                self._samplers[key] = functools.partial(
                    sample_option,
                    options=param["options"],
                )
            elif param["type"] == "FLOAT":
                self._samplers[key] = functools.partial(
                    sample_uniform,
                    low=param["min"],
                    high=param["max"],
                )
            elif param["type"] == "FLOAT_EXP":
                self._samplers[key] = functools.partial(
                    sample_loguniform,
                    low=param["min"],
                    high=param["max"],
                )
            else:
                raise ValueError(f"Didn't understand space {param}.")

    def sample(self) -> dict[str, Any]:
        return {key: sampler(self.rng) for key, sampler in self._samplers.items()}


class LHSRandomSpace:
    """Latin-hypercube warm-up sampler matching cotengra's draw order."""

    def __init__(
        self,
        space: Mapping[str, Mapping[str, Any]],
        n: int,
        seed: int | random.Random | None = None,
    ) -> None:
        self.rng = _get_rng(seed)
        self._n = n
        self._params = list(space.items())
        self._fallback = RandomSpace(space, seed=self.rng)

        columns: dict[str, list[Any]] = {}
        for key, param in self._params:
            param_type = param["type"]
            if param_type == "FLOAT":
                columns[key] = self._stratify_float(
                    n,
                    param["min"],
                    param["max"],
                )
            elif param_type == "FLOAT_EXP":
                log_low = math.log2(param["min"])
                log_high = math.log2(param["max"])
                log_values = self._stratify_float(n, log_low, log_high)
                columns[key] = [2**value for value in log_values]
            elif param_type == "INT":
                columns[key] = self._stratify_int(
                    n,
                    param["min"],
                    param["max"],
                )
            elif param_type == "STRING":
                columns[key] = self._stratify_categorical(
                    n,
                    param["options"],
                )
            elif param_type == "BOOL":
                columns[key] = self._stratify_categorical(
                    n,
                    [False, True],
                )
            else:
                raise ValueError(f"Didn't understand space {param}.")

        self._samples = [
            {key: columns[key][index] for key in columns} for index in range(n)
        ]
        self.rng.shuffle(self._samples)

    def _stratify_float(
        self,
        n: int,
        low: float,
        high: float,
    ) -> list[float]:
        values = []
        for index in range(n):
            stratum_low = low + (high - low) * index / n
            stratum_high = low + (high - low) * (index + 1) / n
            values.append(self.rng.uniform(stratum_low, stratum_high))
        self.rng.shuffle(values)
        return values

    def _stratify_int(
        self,
        n: int,
        low: int,
        high: int,
    ) -> list[int]:
        values = []
        float_low = float(low)
        float_high = float(high + 1)
        for index in range(n):
            stratum_low = float_low + (float_high - float_low) * index / n
            stratum_high = float_low + (float_high - float_low) * (index + 1) / n
            value = int(self.rng.uniform(stratum_low, stratum_high))
            values.append(min(value, high))
        self.rng.shuffle(values)
        return values

    def _stratify_categorical(
        self,
        n: int,
        options: Sequence[Any],
    ) -> list[Any]:
        option_count = len(options)
        full_cycles = (n // option_count) + 1
        values = list(options) * full_cycles
        values = values[:n]
        self.rng.shuffle(values)
        return values

    def sample(self) -> dict[str, Any]:
        if self._samples:
            return self._samples.pop()
        return self._fallback.sample()


class RandomSampler:
    """Choose a method, then draw its parameters with optional LHS warm-up."""

    def __init__(
        self,
        methods: Sequence[str],
        spaces: Mapping[str, Mapping[str, Mapping[str, Any]]],
        n_samples: int | None = None,
        seed: int | random.Random | None = None,
    ) -> None:
        self.rng = _get_rng(seed)
        self._rspaces: dict[str, RandomSpace | LHSRandomSpace]
        self._rmethods = tuple(methods)
        if n_samples is not None and n_samples > 0:
            self._rspaces = {
                method: LHSRandomSpace(
                    spaces[method],
                    n_samples,
                    self.rng,
                )
                for method in methods
            }
        else:
            self._rspaces = {
                method: RandomSpace(spaces[method], self.rng) for method in methods
            }

    def ask(self) -> tuple[str, dict[str, Any]]:
        method = self.rng.choice(self._rmethods)
        params = self._rspaces[method].sample()
        return method, params


class RandomOptLib(HyperOptLib):
    """Cotengra-compatible random/Latin-hypercube optlib."""

    def setup(
        self,
        methods: Sequence[str],
        space: Mapping[str, Any],
        optimizer: HyperOptimizer | None = None,
        lhs: bool = False,
        seed: int | random.Random | None = None,
        **kwargs: Any,
    ) -> None:
        n_samples = None
        if lhs:
            max_repeats = getattr(optimizer, "max_repeats", 128)
            method_count = max(len(methods), 1)
            n_samples = max_repeats // method_count

        self.sampler = RandomSampler(
            methods,
            space,
            n_samples=n_samples,
            seed=seed,
        )

    def get_setting(self) -> dict[str, Any]:
        method, params = self.sampler.ask()
        return {"method": method, "params": params}

    def report_result(
        self,
        setting: Mapping[str, Any],
        trial: Mapping[str, Any],
        score: float,
    ) -> None:
        pass


def trial_greedy(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    random_strength: float = 0.0,
    temperature: float = 0.0,
    costmod: float = 1.0,
    seed: int | None = None,
) -> ContractionTree:
    """Run one cotengra-compatible greedy hyper trial."""

    rng = random.Random(seed) if seed is not None else None
    if random_strength != 0.0:
        greedy_size_dict: Mapping[Hashable, int | float] = jitter_dict(
            size_dict,
            random_strength,
            seed=rng,
        )
    else:
        greedy_size_dict = size_dict

    ssa_path = optimize_greedy(
        inputs,
        output,
        greedy_size_dict,
        costmod=costmod,
        temperature=temperature,
        use_ssa=True,
        seed=rng,
    )
    return ContractionTree.from_ssa_path(
        inputs,
        output,
        size_dict,
        ssa_path,
    )


register_hyper_function(
    "greedy",
    trial_greedy,
    {
        "random_strength": {"type": "FLOAT_EXP", "min": 0.001, "max": 1.0},
        "temperature": {"type": "FLOAT_EXP", "min": 0.001, "max": 1.0},
        "costmod": {"type": "FLOAT", "min": 0.1, "max": 4.0},
    },
    {},
)
register_hyper_function(
    "random-greedy",
    trial_greedy,
    {
        "temperature": {"type": "FLOAT_EXP", "min": 0.001, "max": 0.1},
        "costmod": {"type": "FLOAT", "min": 0.5, "max": 3.0},
    },
    {"random_strength": 0.0},
)
register_hyper_function("labels", labels_to_tree.trial_fn, LABELS_SPACE, {})
register_hyper_function(
    "labels-agglom",
    labels_to_tree.trial_fn_agglom,
    LABELS_AGGLOM_SPACE,
    {"random_strength": 0.0},
)
register_hyper_function("random", trial_random, {}, {})

register_hyper_optlib("random", RandomOptLib, {"lhs": True})
register_hyper_optlib("random-uniform", RandomOptLib, {"lhs": False})


def base_trial_fn(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    method: str,
    **kwargs: Any,
) -> dict[str, Any]:
    n_inputs = len(inputs)
    if n_inputs == 1:
        tree = ContractionTree(inputs, output, size_dict)
    elif n_inputs == 2:
        tree = ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            path=[(0, 1)],
            autocomplete=False,
        )
    else:
        tree = _PATH_FNS[method](
            inputs,
            output,
            size_dict,
            **kwargs,
        )
    return {"tree": tree}


class TrialSetObjective:
    """Attach the requested default objective to every generated tree."""

    def __init__(self, trial_fn: Any, objective: Any, compressed: bool = False) -> None:
        self.compressed = compressed
        self.trial_fn = trial_fn
        self.objective = objective

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trial: dict[str, Any] = self.trial_fn(*args, **kwargs)
        tree = trial["tree"]
        if self.compressed and not isinstance(tree, ContractionTreeCompressed):
            tree.__class__ = ContractionTreeCompressed
        elif not self.compressed and isinstance(tree, ContractionTreeCompressed):
            # Exact plans may borrow an ordering but must budget unsqueezed tensors.
            trial["tree"].__class__ = ContractionTree
        trial["tree"].set_default_objective(self.objective)
        return trial


class ComputeScore:
    """Score trials, apply compression/smudge, and normalize failures."""

    def __init__(
        self,
        fn: Any,
        score_fn: Any,
        score_compression: float = 0.75,
        score_smudge: float = 1e-6,
        on_trial_error: str = "warn",
        seed: int | random.Random | None = 0,
    ) -> None:
        self.fn = fn
        self.score_fn = score_fn
        self.score_compression = score_compression
        self.score_smudge = score_smudge
        self.on_trial_error = {
            "raise": "raise",
            "warn": "warn",
            "ignore": "ignore",
        }[on_trial_error]
        self.rng = _get_rng(seed)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        start = time.time()
        try:
            trial: dict[str, Any] = self.fn(*args, **kwargs)
            score = self.score_fn(trial)
            trial["score"] = score
            trial["score_optimize"] = score**self.score_compression + self.rng.gauss(
                0.0, self.score_smudge
            )
        except BadTrial:
            trial = {
                "score": float("inf"),
                "score_optimize": float("inf"),
                "flops": float("inf"),
                "write": float("inf"),
                "size": float("inf"),
            }
        except Exception as error:
            if self.on_trial_error == "raise":
                raise error
            if self.on_trial_error == "warn":
                warnings.warn(
                    f"Trial error: {error}. Set `HyperOptimizer` kwarg "
                    "`on_trial_error='raise'` to raise this error, or "
                    "`on_trial_error='ignore'` to silence."
                )
            trial = {
                "score": float("inf"),
                "score_optimize": float("inf"),
                "flops": float("inf"),
                "write": float("inf"),
                "size": float("inf"),
            }

        trial["time"] = time.time() - start
        return trial


def _stats_dict(stats: Any) -> dict[str, int]:
    if isinstance(stats, Mapping):
        return dict(stats)
    return {
        "flops": stats.flops,
        "write": stats.write,
        "size": stats.size,
    }


class _RefinedTrial:
    """Preserve pre-refinement counters and score the transformed tree."""

    def __init__(self, fn: Any, stage: str, options: Mapping[str, Any]) -> None:
        self.fn = fn
        self.stage = stage
        self.options = dict(options)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trial: dict[str, Any] = self.fn(*args, **kwargs)
        tree = trial["tree"]
        for key, value in _stats_dict(tree.contract_stats()).items():
            trial.setdefault("original_" + key, value)
        if self.stage == "anneal":
            tree.simulated_anneal_(**self.options)
        elif self.stage == "window":
            tree.windowed_reconfigure_(**self.options)
        elif self.stage == "slice":
            tree.slice_(**self.options)
        else:
            if self.options.get("forested", False):
                tree.subtree_reconfigure_forest_(
                    **{k: v for k, v in self.options.items() if k != "forested"}
                )
            else:
                tree.subtree_reconfigure_(**self.options)
            tree.already_optimized.clear()
        trial.update(_stats_dict(tree.contract_stats()))
        return trial


class _SlicedReconfTrialFn:
    """Apply sliced-and-reconfigured refinement to each native trial."""

    def __init__(
        self,
        trial_fn: Any,
        forested: bool = False,
        parallel: Any = False,
        **opts: Any,
    ) -> None:
        self.forested = forested
        if forested:
            opts["parallel"] = parallel
        elif parallel:
            raise ValueError("parallel requires forested slicing")
        self.trial_fn = trial_fn
        self.opts = opts

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trial: dict[str, Any] = self.trial_fn(*args, **kwargs)
        tree = trial["tree"]
        stats = _stats_dict(tree.contract_stats())
        trial.setdefault("original_flops", stats["flops"])
        trial.setdefault("original_write", stats["write"])
        trial.setdefault("original_size", stats["size"])
        if self.forested:
            tree.slice_and_reconfigure_forest_(**self.opts)
        else:
            tree.slice_and_reconfigure_(**self.opts)
        tree.already_optimized.clear()
        trial.update(_stats_dict(tree.contract_stats()))
        return trial


class HyperOptimizer(TrialTables):
    """Pure-Python hyper-optimizer for native path drivers.

    Search uses registered parameter samplers. Use HyperCompressedOptimizer for compressed trees.
    """

    compressed = False
    multicontraction = False

    def __init__(
        self,
        methods: Sequence[str] | str | None = None,
        minimize: str | Objective | Any = "flops",
        max_repeats: int = 128,
        max_time: float | str | None = None,
        parallel: Any = "auto",
        simulated_annealing_opts: Mapping[str, Any] | str | None = "auto",
        slicing_opts: Mapping[str, Any] | str | None = "auto",
        slicing_reconf_opts: Mapping[str, Any] | str | None = "auto",
        reconf_opts: Mapping[str, Any] | str | None = "auto",
        optlib: str | None = None,
        optlib_opts: Mapping[str, Any] | None = None,
        space: Mapping[str, Any] | None = None,
        score_compression: float = 0.75,
        on_trial_error: str = "warn",
        max_training_steps: int | None = None,
        constants: Mapping[str, Mapping[str, Any]] | None = None,
        progbar: bool = False,
        **kwargs: Any,
    ) -> None:
        if methods is None:
            methods = get_default_hq_methods()
        if isinstance(methods, str):
            normalized_methods = [methods]
        else:
            normalized_methods = list(methods)
        if not normalized_methods:
            raise ValueError(
                "FlagQuantum's native HyperOptimizer requires at least one " "method."
            )
        unsupported_methods = [
            method for method in normalized_methods if method not in _PATH_FNS
        ]
        if unsupported_methods:
            raise ValueError(
                "FlagQuantum's native HyperOptimizer does not support "
                f"methods {unsupported_methods!r}; supported methods are "
                f"{list_hyper_functions()!r}."
            )

        if optlib is None:
            optlib = get_default_optlib()
        if optlib not in _OPTLIB_FNS:
            raise ValueError(
                f"Unknown optlib {optlib!r}. Choose from {sorted(_OPTLIB_FNS)}"
            )
        if all(
            x == "auto"
            for x in (
                simulated_annealing_opts,
                slicing_opts,
                slicing_reconf_opts,
                reconf_opts,
            )
        ):
            reconf_opts = {}
        if simulated_annealing_opts == "auto":
            simulated_annealing_opts = None
        if slicing_opts == "auto":
            slicing_opts = None
        if slicing_reconf_opts == "auto":
            slicing_reconf_opts = None
        if reconf_opts == "auto":
            reconf_opts = None
        if simulated_annealing_opts is not None and not (
            isinstance(simulated_annealing_opts, Mapping)
        ):
            raise ValueError("simulated_annealing_opts must be a mapping or None")
        if slicing_opts is not None and (
            not isinstance(slicing_opts, Mapping)
            or not any(
                slicing_opts.get(key) is not None
                for key in ("target_size", "target_slices", "target_overhead")
            )
        ):
            raise ValueError("slicing_opts requires an explicit slicing target or None")
        if reconf_opts is not None and (not isinstance(reconf_opts, Mapping)):
            raise ValueError("reconf_opts requires explicit options or None")
        self.reconf_opts = None if reconf_opts is None else dict(reconf_opts)
        if self.reconf_opts:
            if not self.reconf_opts.get("forested", False) and self.reconf_opts.pop(
                "parallel", False
            ):
                raise ValueError("reconf_opts requires serial subtree reconfiguration")

        self.max_repeats = max_repeats
        self._repeats_start = 0
        self.max_time = max_time
        self.parallel = parallel

        self.method_choices: list[str] = []
        self.param_choices: list[dict[str, Any]] = []
        self.scores: list[float] = []
        self.times: list[float] = []
        self.costs_flops: list[int | float] = []
        self.costs_write: list[int | float] = []
        self.costs_size: list[int | float] = []

        self.simulated_annealing_opts = (
            dict(simulated_annealing_opts)
            if isinstance(simulated_annealing_opts, Mapping)
            else None
        )
        self.slicing_opts = dict(slicing_opts or {}) or None
        if slicing_reconf_opts is not None:
            if not isinstance(slicing_reconf_opts, Mapping):
                raise ValueError(
                    "slicing_reconf_opts requires explicit options or None"
                )
            target = slicing_reconf_opts.get("target_size")
            if type(target) is not int or target < 1:
                raise ValueError("slicing_reconf_opts requires a positive target_size")
        self.slicing_reconf_opts = dict(slicing_reconf_opts or {}) or None

        self._constants: dict[str, dict[str, Any]]
        self._methods = normalized_methods
        if constants is None:
            self._constants = {method: {} for method in self._methods}
        else:
            self._constants = {name: dict(v) for name, v in constants.items()}

        for method in self._methods:
            for key, value in _HYPER_CONSTANTS[method].items():
                self._constants[method].setdefault(key, value)

        self.minimize = minimize
        self.score_compression = score_compression
        self.on_trial_error = on_trial_error
        self.best_score = float("inf")
        self.max_training_steps = max_training_steps

        infinity = float("inf")
        self.best: dict[str, Any] = {
            "score": infinity,
            "size": infinity,
            "flops": infinity,
        }
        self.trials_since_best = 0

        if space is None:
            space = get_hyper_space()

        self._optimizer = _OPTLIB_FNS[optlib]()
        options = _OPTLIB_DEFAULTS[optlib] | kwargs | dict(optlib_opts or {})
        seed = options.get("seed")
        rng = random.Random(seed) if isinstance(seed, int) else random.SystemRandom()
        self._trial_seed = rng.getrandbits(64)
        self._optimizer.setup(
            self._methods,
            space,
            optimizer=self,
            **options,
        )
        self.progbar = progbar

    @property
    def minimize(self) -> Any:
        return self._minimize

    @minimize.setter
    def minimize(self, minimize: Any) -> None:
        self._minimize = minimize
        if callable(minimize):
            self.objective = minimize
        else:
            self.objective = get_score_fn(minimize)

    @property
    def parallel(self) -> Any:
        return self._parallel

    @parallel.setter
    def parallel(self, parallel: Any) -> None:
        if type(parallel) is int and parallel <= 0:
            raise ValueError("The worker count must be positive")
        if isinstance(parallel, str) and parallel not in {
            "auto",
            "threads",
            "concurrent.futures",
            "loky",
            "dask",
            "ray",
        }:
            raise ValueError(f"Unknown pool backend {parallel!r}")
        # Explicit counts retain the deterministic, proposal-ordered spawn path.
        pool = None if type(parallel) is int else parse_parallel_arg(parallel)
        workers = (
            (parallel if type(parallel) is int else 1)
            if pool is None
            else get_n_workers(pool)
        )
        self._parallel = parallel
        self._pool = pool
        self._nworkers = self._num_workers = workers
        self.pre_dispatch = max(workers + 4, int(1.2 * workers))

    @property
    def tree(self) -> ContractionTree:
        tree: ContractionTree = self.best["tree"]
        return tree

    @property
    def path(self) -> Any:
        return self.tree.get_path()

    def setup(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
    ) -> tuple[ComputeScore, tuple[Any, Any, Any]]:
        trial_fn: Any = TrialSetObjective(
            base_trial_fn, self.objective, self.compressed
        )
        if self.simulated_annealing_opts is not None:
            trial_fn = _RefinedTrial(trial_fn, "anneal", self.simulated_annealing_opts)
        if self.slicing_opts:
            trial_fn = _RefinedTrial(trial_fn, "slice", self.slicing_opts)
        if self.slicing_reconf_opts:
            slicing = dict(self.slicing_reconf_opts)
            if slicing.get("forested"):
                slicing.setdefault("parallel", should_nest(self._pool))
            trial_fn = _SlicedReconfTrialFn(trial_fn, **slicing)
        if self.reconf_opts is not None:
            reconf = dict(self.reconf_opts)
            if reconf.get("forested"):
                reconf.setdefault("parallel", should_nest(self._pool))
            trial_fn = _RefinedTrial(
                trial_fn, "window" if self.compressed else "subtree", reconf
            )
        trial_fn = ComputeScore(
            trial_fn,
            score_fn=self.objective,
            score_compression=self.score_compression,
            on_trial_error=self.on_trial_error,
        )
        return trial_fn, (inputs, output, size_dict)

    def _maybe_report_result(
        self,
        setting: Mapping[str, Any],
        trial: dict[str, Any],
    ) -> None:
        score = trial["score"]
        new_best = score < self.best_score
        if new_best:
            self.best_score = score

        should_report = (
            self.max_training_steps is None
            or len(self.scores) < self.max_training_steps
            or new_best
            or trial["score"] == float("inf")
        )
        if should_report:
            self._optimizer.report_result(
                setting,
                trial,
                trial["score_optimize"],
            )

        self.method_choices.append(setting["method"])
        self.param_choices.append(setting["params"])
        self.costs_flops.append(trial["flops"])
        self.costs_write.append(trial["write"])
        self.costs_size.append(trial["size"])
        self.scores.append(trial["score"])
        self.times.append(trial["time"])

    def _gen_results(
        self,
        repeats: range,
        trial_fn: ComputeScore,
        trial_args: tuple[Any, Any, Any],
    ) -> Generator[dict[str, Any], None, None]:
        if self._pool is not None:
            yield from pool_results(self, repeats, trial_fn, trial_args)
            return
        if self._nworkers > 1:
            # Limit outstanding work to one batch and commit in proposal order.
            workers = min(self._nworkers, len(repeats))
            if not workers:
                return
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                for start in range(0, len(repeats), workers):
                    batch = []
                    for index in repeats[start : start + workers]:
                        setting = self._optimizer.get_setting()
                        method = setting["method"]
                        kwargs = {
                            "method": method,
                            **setting["params"],
                            **self._constants[method],
                        }
                        future = pool.submit(
                            _run_trial,
                            trial_fn,
                            trial_args,
                            kwargs,
                            self._trial_seed + index,
                        )
                        batch.append((setting, future))
                    for setting, future in batch:
                        trial = future.result()
                        self._maybe_report_result(setting, trial)
                        yield trial
            return
        for _ in repeats:
            setting = self._optimizer.get_setting()
            method = setting["method"]
            trial_kwargs = {
                "method": method,
                **setting["params"],
                **self._constants[method],
            }
            trial = trial_fn(*trial_args, **trial_kwargs)
            self._maybe_report_result(setting, trial)
            yield trial

    def _search(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
    ) -> None:
        if self.max_time is not None:
            start = time.time()
            if isinstance(self.max_time, str):
                match = re.match(r"(rate|equil):(.+)", self.max_time)
                if match is None:
                    raise ValueError(
                        "Expected rate:<flops per second> or equil:<trials>"
                    )
                which, amount = match.groups()
                if which == "rate":
                    rate = float(amount)

                    def should_stop() -> bool:
                        return (time.time() - start) > (
                            float(self.best["flops"]) / rate
                        )

                else:
                    patience = int(amount)

                    def should_stop() -> bool:
                        return self.trials_since_best > patience

            else:
                timeout = self.max_time

                def should_stop() -> bool:
                    return (time.time() - start) > timeout

        else:

            def should_stop() -> bool:
                return False

        trial_fn, trial_args = self.setup(inputs, output, size_dict)
        start_repeat = self._repeats_start + len(self.scores)
        stop_repeat = start_repeat + self.max_repeats
        repeats = range(start_repeat, stop_repeat)
        trials = self._gen_results(repeats, trial_fn, trial_args)

        progress: Any = None
        try:
            if self.progbar:
                from tqdm import tqdm

                progress = tqdm(total=self.max_repeats)
                progress.set_description(progress_description(self.best), refresh=False)
            for trial in trials:
                if trial["score"] < self.best["score"]:
                    self.trials_since_best = 0
                    self.best = trial
                    self.best["params"] = dict(self.param_choices[-1])
                    self.best["params"]["method"] = self.method_choices[-1]
                else:
                    self.trials_since_best += 1

                if progress is not None:
                    if not self.trials_since_best:
                        progress.set_description(
                            progress_description(self.best), refresh=False
                        )
                    progress.update()
                if should_stop():
                    break

        finally:
            if progress is not None:
                progress.close()
            trials.close()
            self._optimizer.cleanup()

    def search(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
    ) -> ContractionTree:
        self._search(inputs, output, size_dict)
        return self.tree

    def get_tree(self) -> ContractionTree:
        return self.tree

    def __call__(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
        memory_limit: int | None = None,
    ) -> tuple[Any, ...]:
        self._search(inputs, output, size_dict)
        return tuple(self.path)

    def get_trials(
        self,
        sort: str | None = None,
    ) -> list[
        tuple[
            str,
            int | float,
            int | float,
            int | float,
            dict[str, Any],
        ]
    ]:
        trials = list(
            zip(
                self.method_choices,
                self.costs_size,
                self.costs_flops,
                self.costs_write,
                self.param_choices,
                strict=False,
            )
        )

        if sort == "method":
            trials.sort(key=lambda trial: trial[0])
        if sort == "combo":
            trials.sort(
                key=lambda trial: (
                    math.log2(trial[1]) / 1e3 + math.log2(trial[2] + 256 * trial[3])
                )
            )
        if sort == "size":
            trials.sort(
                key=lambda trial: (
                    math.log2(trial[1])
                    + math.log2(trial[2]) / 1e3
                    + math.log2(trial[3]) / 1e3
                )
            )
        if sort == "flops":
            trials.sort(
                key=lambda trial: (
                    math.log2(trial[1]) / 1e3
                    + math.log2(trial[2])
                    + math.log2(trial[3]) / 1e3
                )
            )
        if sort == "write":
            trials.sort(
                key=lambda trial: (
                    math.log2(trial[1]) / 1e3
                    + math.log2(trial[2]) / 1e3
                    + math.log2(trial[3])
                )
            )
        return trials

    def print_trials(self, sort: str | None = None) -> None:
        header = "{:>11} {:>11} {:>11}     {}"
        print(
            header.format(
                "METHOD",
                "log2[SIZE]",
                "log10[FLOPS]",
                "log10[WRITE]",
                "PARAMS",
            )
        )
        row = "{:>11} {:>11.2f} {:>11.2f} {:>11.2f}    {}"
        for choice, size, flops, write, params in self.get_trials(sort):
            print(
                row.format(
                    choice,
                    math.log2(size),
                    math.log10(flops),
                    math.log10(write),
                    params,
                )
            )


class HyperCompressedOptimizer(HyperOptimizer):
    """Minimize a compression-aware objective over surface-ordered trees."""

    compressed = True

    def __init__(
        self,
        chi: int | None = None,
        methods: Any = None,
        minimize: Any = "peak-compressed",
        **kwargs: Any,
    ) -> None:
        if chi is not None and not callable(minimize):
            minimize += f"-{chi}"
        if methods is None:
            methods = ["greedy-compressed", "greedy-span"]
            if find_spec("kahypar"):
                methods.append("kahypar-agglom")
        for k in ("slicing_opts", "slicing_reconf_opts"):
            if kwargs.pop(k, None) not in (None, "auto"):
                raise ValueError(f"Cannot use {k} with compressed contraction.")
            kwargs[k] = None
        for k in ("simulated_annealing_opts", "reconf_opts"):
            if kwargs.get(k, "auto") == "auto":
                kwargs[k] = None

        super().__init__(methods=methods, minimize=minimize, **kwargs)


UniformOptimizer = functools.partial(HyperOptimizer, optlib="random")

__all__ = [
    "UniformOptimizer",
    "BadTrial",
    "ComputeScore",
    "HyperOptLib",
    "register_hyper_optlib",
    "HyperOptimizer",
    "HyperCompressedOptimizer",
    "LHSRandomSpace",
    "RandomOptLib",
    "RandomSampler",
    "RandomSpace",
    "TrialSetObjective",
    "base_trial_fn",
    "get_hyper_constants",
    "get_hyper_space",
    "jitter",
    "jitter_dict",
    "list_hyper_functions",
    "register_hyper_function",
    "trial_greedy",
]
