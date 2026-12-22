"""Hyper parameter optimization using SMAC3.

Derived from ``cotengra/experimental/hyper_smac.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from typing import Any

from ..optlib import HyperOptLib, register_hyper_optlib


def build_config_space(method: Any, space: Any) -> Any:
    """Build a SMAC ``ConfigurationSpace`` from a cotengra space dict.

    Parameters
    ----------
    method : str
        The method name (used as a prefix to avoid name collisions when
        multiple methods share the same parameter name).
    space : dict[str, dict]
        The search space for a single method.

    Returns
    -------
    cs : ConfigurationSpace
    """
    from ConfigSpace import (
        CategoricalHyperparameter,
        ConfigurationSpace,
        UniformFloatHyperparameter,
        UniformIntegerHyperparameter,
    )

    cs = ConfigurationSpace()
    for name, param in space.items():
        ptype = param["type"]
        if ptype == "FLOAT":
            hp = UniformFloatHyperparameter(
                name, lower=param["min"], upper=param["max"]
            )
        elif ptype == "FLOAT_EXP":
            hp = UniformFloatHyperparameter(
                name, lower=param["min"], upper=param["max"], log=True
            )
        elif ptype == "INT":
            hp = UniformIntegerHyperparameter(
                name, lower=param["min"], upper=param["max"]
            )
        elif ptype == "STRING":
            hp = CategoricalHyperparameter(name, choices=param["options"])
        elif ptype == "BOOL":
            hp = CategoricalHyperparameter(name, choices=[False, True])
        else:
            raise ValueError(f"Unknown parameter type: {ptype!r}")
        cs.add(hp)
    return cs


def config_to_params(config: Any) -> Any:
    """Convert a SMAC ``Configuration`` to a plain dict of parameters."""
    return dict(config)


class SMACOptLib(HyperOptLib):
    """Hyper-optimization using SMAC3 with per-method facades and
    a Lower Confidence Bound method selector.
    """

    def setup(
        self,
        methods: Any,
        space: Any,
        optimizer: Any = None,
        facade: Any = "BlackBoxFacade",
        n_trials: Any = 10000,
        seed: Any = 0,
        method_exploration: Any = 1.0,
        method_temperature: Any = 1.0,
        **facade_opts: Any,
    ) -> None:
        from smac import BlackBoxFacade, HyperparameterOptimizationFacade
        from smac.scenario import Scenario

        from ._param_mapping import LCBOptimizer

        self._method_chooser = LCBOptimizer(
            options=methods,
            exploration=method_exploration,
            temperature=method_temperature,
        )

        if isinstance(facade, str):
            facade_cls = {
                "BlackBoxFacade": BlackBoxFacade,
                "HyperparameterOptimizationFacade": HyperparameterOptimizationFacade,
            }[facade]
        else:
            facade_cls = facade

        self._facades: dict[str, Any] = {}
        self._trial_infos: dict[tuple[str, int], Any] = {}
        from pathlib import Path
        from tempfile import TemporaryDirectory

        self._output = TemporaryDirectory(prefix="tn-smac-")
        for i, method in enumerate(methods):
            cs = build_config_space(method, space[method])
            scenario = Scenario(
                cs,
                output_directory=Path(self._output.name) / str(i),
                n_trials=n_trials,
                seed=seed,
                deterministic=True,
            )
            self._facades[method] = facade_cls(
                scenario,
                target_function=lambda cfg, seed: 0.0,
                overwrite=True,
                logging_level=False,
                **facade_opts,
            )

    def get_setting(self) -> dict[str, Any]:
        method = self._method_chooser.ask()
        smac = self._facades[method]
        info = smac.ask()
        trial_key = (method, id(info))
        self._trial_infos[trial_key] = info
        return {
            "method": method,
            "trial_key": trial_key,
            "params": config_to_params(info.config),
        }

    def report_result(self, setting: Any, trial: Any, score: float) -> None:
        from smac.runhistory import TrialValue

        method = setting["method"]
        trial_key = setting["trial_key"]
        info = self._trial_infos.pop(trial_key)
        self._method_chooser.tell(method, score)
        value = TrialValue(cost=score)
        self._facades[method].tell(info, value)


register_hyper_optlib("smac", SMACOptLib)
