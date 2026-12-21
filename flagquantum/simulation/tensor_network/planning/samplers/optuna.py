"""Optional optuna adapter for native path search.

Derived from ``cotengra/hyperoptimizers/hyper_optuna.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import warnings
from typing import Any

from ..optlib import HyperOptLib, register_hyper_optlib


def make_getter(name: Any, param: Any) -> Any:
    if param["type"] == "BOOL":
        return lambda trial: trial.suggest_categorical(name, [False, True])
    if param["type"] == "INT":
        return lambda trial: trial.suggest_int(name, param["min"], param["max"])
    if param["type"] == "STRING":
        return lambda trial: trial.suggest_categorical(name, param["options"])
    if param["type"] == "FLOAT":
        return lambda trial: trial.suggest_float(name, param["min"], param["max"])
    if param["type"] == "FLOAT_EXP":
        return lambda trial: trial.suggest_float(
            name, param["min"], param["max"], log=True
        )
    raise ValueError("Didn't understand space {}.".format(param))


def make_retriever(methods: Any, space: Any) -> Any:
    if len(methods) == 1:

        def meth_getter(trial: Any) -> Any:
            return methods[0]

    else:

        def meth_getter(trial: Any) -> Any:
            return trial.suggest_categorical("method", methods)

    getters: dict[str, dict[str, Any]] = {}
    for meth, meth_space in space.items():
        getters[meth] = {}
        for name, param in meth_space.items():
            getters[meth][name] = make_getter(name, param)

    def retriever(trial: Any) -> Any:
        meth = meth_getter(trial)
        return {
            "method": meth,
            "params": {n: getter(trial) for n, getter in getters[meth].items()},
        }

    return retriever


class OptunaOptLib(HyperOptLib):
    """Hyper-optimization using ``optuna``."""

    def setup(
        self,
        methods: Any,
        space: Any,
        optimizer: Any = None,
        sampler: Any = "TPESampler",
        sampler_opts: Any = None,
        **create_study_opts: Any,
    ) -> None:
        import optuna

        if isinstance(sampler, str):
            if sampler_opts is None:
                sampler_opts = {}
            sampler = getattr(optuna.samplers, sampler)(**sampler_opts)

        self._study = optuna.create_study(sampler=sampler, **create_study_opts)
        self._retrieve_params = make_retriever(methods, space)

    def get_setting(self) -> dict[str, Any]:
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message=".*divide by zero.*")
            warnings.filterwarnings(
                action="ignore",
                message=".*invalid value encountered in subtract.*",
            )

            otrial = self._study.ask()
            return {
                "trial_number": otrial.number,
                **self._retrieve_params(otrial),
            }

    def report_result(self, setting: Any, trial: Any, score: float) -> None:
        self._study.tell(setting["trial_number"], score)


register_hyper_optlib("optuna", OptunaOptLib)
