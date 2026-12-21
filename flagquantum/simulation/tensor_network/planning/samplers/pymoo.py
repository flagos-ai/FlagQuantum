"""Hyper optimization using pymoo single-objective algorithms.

Derived from ``cotengra/experimental/hyper_pymoo.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from typing import Any

from ..optlib import HyperOptLib, register_hyper_optlib
from ._param_mapping import (
    LCBOptimizer,
    build_params,
    convert_raw,
    num_params,
)


def _get_pymoo_algorithm(name: Any) -> Any:
    if name == "de":
        from pymoo.algorithms.soo.nonconvex.de import DE

        return DE
    if name == "ga":
        from pymoo.algorithms.soo.nonconvex.ga import GA

        return GA
    if name == "pso":
        from pymoo.algorithms.soo.nonconvex.pso import PSO

        return PSO

    if name == "brkga":
        from pymoo.algorithms.soo.nonconvex.brkga import BRKGA

        return BRKGA

    if name == "es":
        from pymoo.algorithms.soo.nonconvex.es import ES

        return ES

    if name == "sres":
        from pymoo.algorithms.soo.nonconvex.sres import SRES

        return SRES

    if name == "isres":
        from pymoo.algorithms.soo.nonconvex.isres import ISRES

        return ISRES

    if name == "nrbo":
        from pymoo.algorithms.soo.nonconvex.nrbo import NRBO

        return NRBO

    raise ValueError(f"Unknown pymoo sampler {name}.")


class HyperPymooSampler:
    """Per-method ask/tell wrapper around a pymoo algorithm."""

    def __init__(
        self,
        space: Any,
        sampler: Any = "de",
        sampler_opts: Any = None,
        exponential_param_power: Any = None,
        seed: Any = None,
    ) -> None:
        import numpy as np
        from pymoo.core.evaluator import Evaluator
        from pymoo.core.problem import Problem
        from pymoo.core.termination import NoTermination
        from pymoo.problems.static import StaticProblem

        self._np = np
        self._Evaluator = Evaluator
        self._StaticProblem = StaticProblem

        self.params = build_params(
            space, exponential_param_power=exponential_param_power
        )
        self._ndim = num_params(self.params)
        self._problem = Problem(
            n_var=self._ndim,
            n_obj=1,
            n_constr=0,
            xl=np.full(self._ndim, -1.0),
            xu=np.full(self._ndim, 1.0),
        )

        sampler_opts = {} if sampler_opts is None else dict(sampler_opts)
        algorithm_type = _get_pymoo_algorithm(sampler)
        self.algorithm = algorithm_type(**sampler_opts)
        self.algorithm.setup(
            self._problem,
            termination=NoTermination(),
            seed=seed,
            verbose=False,
        )

        self._trial_counter = 0
        self._active_batch: Any = None

    def ask(self) -> Any:
        if self._active_batch is None:
            pop = self.algorithm.ask()
            xs = pop.get("X")
            trial_numbers = tuple(
                range(
                    self._trial_counter,
                    self._trial_counter + len(xs),
                )
            )
            self._trial_counter += len(xs)
            settings = tuple(convert_raw(self.params, x.copy()) for x in xs)
            self._active_batch = {
                "pop": pop,
                "trial_numbers": trial_numbers,
                "settings": settings,
                "scores": {},
                "next_index": 0,
            }

        i = self._active_batch["next_index"]
        self._active_batch["next_index"] += 1
        return (
            self._active_batch["trial_numbers"][i],
            self._active_batch["settings"][i],
        )

    def tell(self, trial_number: Any, score: float) -> None:
        batch = self._active_batch
        batch["scores"][trial_number] = score

        if len(batch["scores"]) != len(batch["trial_numbers"]):
            return

        f = self._np.asarray(
            [batch["scores"][t] for t in batch["trial_numbers"]],
            dtype=float,
        ).reshape(-1, 1)
        static = self._StaticProblem(self._problem, F=f)
        self._Evaluator().eval(static, batch["pop"])
        self.algorithm.tell(infills=batch["pop"])
        self._active_batch = None


class PymooOptLib(HyperOptLib):
    """Hyper-optimization using pymoo algorithms with LCB method choice."""

    def setup(
        self,
        methods: Any,
        space: Any,
        optimizer: Any = None,
        sampler: Any = "de",
        sampler_opts: Any = None,
        method_exploration: Any = 1.0,
        method_temperature: Any = 1.0,
        exponential_param_power: Any = None,
        seed: Any = None,
        **kwargs: Any,
    ) -> None:
        if getattr(optimizer, "max_training_steps", None) is not None:
            raise ValueError(
                "This sampler needs feedback for every trial. Leave max_training_steps unset."
            )

        if (
            getattr(optimizer, "_pool", None) is not None
            or getattr(optimizer, "_num_workers", 1) > 1
        ):
            raise ValueError(
                "The 'pymoo' optlib currently only supports serial "
                "hyper-optimization (`parallel=False`)."
            )

        self._method_chooser = LCBOptimizer(
            options=methods,
            exploration=method_exploration,
            temperature=method_temperature,
            seed=seed,
        )
        self._optimizers = {
            method: HyperPymooSampler(
                space[method],
                sampler=sampler,
                sampler_opts=sampler_opts,
                exponential_param_power=exponential_param_power,
                seed=seed,
            )
            for method in methods
        }

    def get_setting(self) -> dict[str, Any]:
        method = self._method_chooser.ask()
        params_token, params = self._optimizers[method].ask()

        return {
            "method": method,
            "params_token": params_token,
            "params": params,
        }

    def report_result(self, setting: Any, trial: Any, score: float) -> None:
        method = setting["method"]
        self._method_chooser.tell(method, score)
        self._optimizers[method].tell(setting["params_token"], score)


register_hyper_optlib("pymoo", PymooOptLib)
