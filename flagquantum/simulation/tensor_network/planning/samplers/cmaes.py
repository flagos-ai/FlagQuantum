"""Optional cmaes adapter for native path search.

Derived from ``cotengra/hyperoptimizers/hyper_cmaes.py`` in cotengra 0.8.3,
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


class HyperCMAESSampler:
    def __init__(
        self,
        space: Any,
        sigma: float = 1.0,
        lr_adapt: bool = True,
        separable: bool = False,
        exponential_param_power: Any = None,
        **kwargs: Any,
    ) -> None:
        import cmaes
        import numpy as np

        self.params = build_params(
            space, exponential_param_power=exponential_param_power
        )
        ndim = num_params(self.params)

        if separable:
            factory = cmaes.SepCMA
        else:
            factory = cmaes.CMA
            kwargs["lr_adapt"] = lr_adapt

        self.opt = factory(
            mean=np.zeros(ndim),
            sigma=sigma,
            bounds=np.array([(-1.0, 1.0)] * ndim),
            **kwargs,
        )

        self._trial_counter = 0
        self._trial_store: dict[int, Any] = {}
        self._batch: list[tuple[Any, float]] = []

    def ask(self) -> Any:
        # raw vector
        x = self.opt.ask()

        # need to store raw trial to report later
        trial_number = self._trial_counter
        self._trial_store[trial_number] = x
        self._trial_counter += 1

        return trial_number, convert_raw(self.params, x)

    def tell(self, trial_number: int, value: Any) -> None:
        # retrieve raw vector
        x = self._trial_store.pop(trial_number)
        # wait until batch has reached population size
        self._batch.append((x, value))
        if len(self._batch) == self.opt.population_size:
            self.opt.tell(self._batch)
            self._batch.clear()


class CMAESOptLib(HyperOptLib):
    """Hyper-optimization using CMA-ES with per-method optimizers and
    a Lower Confidence Bound method selector.
    """

    def setup(
        self,
        methods: Any,
        space: Any,
        optimizer: Any = None,
        sigma: float = 1.0,
        lr_adapt: bool = True,
        method_exploration: float = 1.0,
        method_temperature: float = 1.0,
        exponential_param_power: Any = None,
        **cmaes_opts: Any,
    ) -> None:
        self._method_chooser = LCBOptimizer(
            options=methods,
            exploration=method_exploration,
            temperature=method_temperature,
        )
        self._optimizers = {
            method: HyperCMAESSampler(
                space[method],
                sigma=sigma,
                lr_adapt=lr_adapt,
                exponential_param_power=exponential_param_power,
                **cmaes_opts,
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
        self._method_chooser.tell(setting["method"], score)
        self._optimizers[setting["method"]].tell(setting["params_token"], score)


register_hyper_optlib("cmaes", CMAESOptLib)
