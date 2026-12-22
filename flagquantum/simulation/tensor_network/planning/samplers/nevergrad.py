"""Optional nevergrad adapter for native path search.

Derived from ``cotengra/hyperoptimizers/hyper_nevergrad.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from typing import Any

from ..optlib import HyperOptLib, register_hyper_optlib


def convert_param_to_nevergrad(param: Any) -> Any:
    import nevergrad as ng

    if param["type"] == "BOOL":
        return ng.p.Choice([False, True])
    if param["type"] == "INT":
        return ng.p.TransitionChoice(range(param["min"], param["max"] + 1))
    if param["type"] == "STRING":
        return ng.p.Choice(param["options"])
    if param["type"] == "FLOAT":
        return ng.p.Scalar(lower=param["min"], upper=param["max"])
    if param["type"] == "FLOAT_EXP":
        return ng.p.Log(lower=param["min"], upper=param["max"])
    raise ValueError("Didn't understand space {}.".format(param))


def get_methods_space(methods: Any) -> Any:
    import nevergrad as ng

    return ng.p.Choice(methods)


def convert_to_nevergrad_space(method: Any, space: Any) -> Any:
    import nevergrad as ng

    return ng.p.Dict(
        **{o: convert_param_to_nevergrad(p) for o, p in space[method].items()}
    )


class NevergradOptLib(HyperOptLib):
    """Hyper-optimization using ``nevergrad``."""

    def setup(
        self,
        methods: Any,
        space: Any,
        optimizer: Any = None,
        sampler: Any = "NaiveTBPSA",
        method_sampler: Any = None,
        budget: Any = "auto",
        num_workers: Any = 1,
        method_budget: Any = "auto",
        method_num_workers: Any = 1,
        sampler_opts: Any = None,
        method_sampler_opts: Any = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the ``nevergrad`` optimizer.

        Parameters
        ----------
        methods : list[str]
            The list of contraction methods to optimize over.
        space : dict[str, dict[str, dict]]
            The search space.
        optimizer : HyperOptimizer, optional
            The parent optimizer instance, used for ``max_repeats``
            and ``_num_workers`` when ``budget`` or ``num_workers``
            are ``'auto'``.
        sampler : str, optional
            The optimizer to use to search each method's search space,
            see nevergrad docs.
        method_sampler : str, optional
            The meta-optimizer to use to select overall methods.
        budget : int, optional
            Supplied to optimizer.
        num_workers : int, optional
            Supplied to optimizer.
        method_budget : int, optional
            Supplied to meta-optimizer.
        method_num_workers : int, optional
            Supplied to meta-optimizer.
        """
        import nevergrad as ng

        if kwargs:
            raise TypeError(f"Unknown nevergrad options: {sorted(kwargs)}")

        sampler_opts = {} if sampler_opts is None else dict(sampler_opts)
        method_sampler_opts = (
            {} if method_sampler_opts is None else dict(method_sampler_opts)
        )

        max_repeats = getattr(optimizer, "max_repeats", 128)
        _num_workers = getattr(optimizer, "_nworkers", 1)

        if method_sampler is None:
            if len(methods) == 1:
                # some samplers don't support '1D' search spaces
                method_sampler = "RandomSearch"
            else:
                method_sampler = sampler
        if method_budget == "auto":
            method_budget = max_repeats
        if method_num_workers == "auto":
            method_num_workers = _num_workers

        self._method_chooser = getattr(ng.optimizers, method_sampler)(
            parametrization=get_methods_space(methods),
            budget=method_budget,
            num_workers=method_num_workers,
            **method_sampler_opts,
        )

        if budget == "auto":
            budget = max_repeats
        if num_workers == "auto":
            num_workers = _num_workers

        self._optimizers = {
            m: getattr(ng.optimizers, sampler)(
                parametrization=convert_to_nevergrad_space(m, space),
                budget=budget,
                num_workers=num_workers,
                **sampler_opts,
            )
            for m in methods
        }

    def get_setting(self) -> dict[str, Any]:
        """Get a setting to trial from one of the nevergrad optimizers."""
        method = self._method_chooser.ask()
        params = self._optimizers[method.args[0]].ask()
        return {
            "method_token": method,
            "method": method.args[0],
            "params_token": params,
            "params": params.args[0],
        }

    def report_result(self, setting: Any, trial: Any, score: float) -> None:
        """Report the result of a trial to the nevergrad optimizers."""
        self._method_chooser.tell(setting["method_token"], score)
        self._optimizers[setting["method"]].tell(setting["params_token"], score)


register_hyper_optlib("nevergrad", NevergradOptLib)
