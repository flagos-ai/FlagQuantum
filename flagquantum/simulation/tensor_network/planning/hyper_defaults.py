"""Optional-library discovery, progress and trial summaries.

Derived from ``cotengra/hyperoptimizers/hyper.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import warnings
from typing import Any


@functools.lru_cache(maxsize=None)
def get_default_hq_methods() -> tuple[str, ...]:
    methods = ["greedy"]
    if importlib.util.find_spec("kahypar"):
        methods.append("kahypar")
    else:
        methods.append("labels")
        warnings.warn(
            "Couldn't import `kahypar` - skipping from default hyper optimizer"
            " and using basic `labels` method instead. `kahypar` is highly "
            "recommended for the best quality contraction paths."
        )
    return tuple(methods)


@functools.lru_cache(maxsize=None)
def get_default_optlib_eco() -> str:
    """Get the default optimizer favoring speed."""
    if importlib.util.find_spec("cmaes"):
        optlib = "cmaes"
    elif importlib.util.find_spec("nevergrad"):
        optlib = "nevergrad"
    else:
        # cotengra's dependency free steady state evolutionary strategy
        optlib = "sses"
    return optlib


@functools.lru_cache(maxsize=None)
def get_default_optlib() -> str:
    """Get the default optimizer balancing quality and speed."""
    if importlib.util.find_spec("optuna"):
        optlib = "optuna"
    elif importlib.util.find_spec("cmaes"):
        optlib = "cmaes"
    else:
        # cotengra's dependency free implementation of Nelder-Mead Subplex
        optlib = "sbplx"
    return optlib


def progress_description(best: Any, info: Any = "concise") -> Any:
    try:
        return best["tree"].describe(info=info)
    except KeyError:
        return (
            f"log10[FLOPs]={math.log10(best['flops']):.2f} "
            f"log2[SIZE]={math.log2(best['size']):.2f}"
        )


class TrialTables:
    def to_df(self) -> Any:
        """Create a single ``pandas.DataFrame`` with all trials and scores."""
        opt: Any = self
        import pandas

        return pandas.DataFrame(
            data={
                "run": list(range(len(opt.costs_size))),
                "time": opt.times,
                "method": opt.method_choices,
                "size": list(map(math.log2, opt.costs_size)),
                "flops": list(map(math.log10, opt.costs_flops)),
                "write": list(map(math.log10, opt.costs_write)),
                "random_strength": [
                    p.get("random_strength", 1e-6) for p in opt.param_choices
                ],
                "score": opt.scores,
            }
        ).sort_values(by="method")

    def to_dfs_parametrized(self) -> Any:
        """Create a ``pandas.DataFrame`` for each method, with all parameters
        and scores for each trial.
        """
        opt: Any = self
        import pandas as pd

        rows: dict[str, list[dict[str, Any]]] = {}
        for i in range(len(opt.scores)):
            row = {
                "run": i,
                "time": opt.times[i],
                **opt.param_choices[i],
                "flops": math.log10(opt.costs_flops[i]),
                "write": math.log2(opt.costs_write[i]),
                "size": math.log2(opt.costs_size[i]),
                "score": opt.scores[i],
            }
            method = opt.method_choices[i]
            rows.setdefault(method, []).append(row)

        return {
            method: pd.DataFrame(rows[method]).sort_values(by="score")
            for method in rows
        }
