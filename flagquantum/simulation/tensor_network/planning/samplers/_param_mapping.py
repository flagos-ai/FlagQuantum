"""Shared parameter mapping utilities for hyper-optimization backends.

Derived from ``cotengra/hyperoptimizers/_param_mapping.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import math
from typing import Any

from ..utils import get_rng


class LCBOptimizer:
    """Lower Confidence Bound Optimizer.

    This optimizer selects the option with the lowest lower confidence bound.
    """

    def __init__(
        self,
        options: Any,
        exploration: Any = 1.0,
        temperature: Any = 1.0,
        seed: Any = None,
    ) -> None:
        self.options = tuple(options)
        self.index = {o: i for i, o in enumerate(self.options)}
        self.nopt = len(self.options)
        self.counts = [0] * self.nopt
        self.values = [float("inf")] * self.nopt
        self.total = 0
        self.exploration = exploration
        self.temperature = temperature
        self.rng = get_rng(seed)

    def ask(self) -> Any:
        """Suggest an option based on the lower confidence bound."""
        best_option = best_lcb = None
        for option, ci, vi in zip(self.options, self.counts, self.values, strict=True):
            if ci < 1:
                # need to gather initial samples
                return option

            # modify lcb to include exploration term
            lcb = (
                vi
                # exploration term to favor less sampled options
                - math.sqrt(2 * self.exploration * math.log(self.total) / ci)
                # thermal (via gumbel trick) term to add noise
                - self.temperature * math.log(-math.log(self.rng.random()))
            )

            if best_lcb is None or lcb < best_lcb:
                best_lcb = lcb
                best_option = option

        return best_option

    def tell(self, option: Any, score: float) -> None:
        i = self.index[option]
        self.counts[i] += 1
        self.values[i] = min(score, self.values[i])
        self.total += 1


class Param:
    """A basic parameter class for mapping various types of parameters to
    and from uniform optimization space of [-1, 1].
    """

    def __init__(self, name: Any) -> None:
        self.name = name
        self.size = 1

    def get_raw_bounds(self) -> Any:
        raise NotImplementedError()

    def convert_raw(self, vi: Any) -> Any:
        raise NotImplementedError()


class ParamFloat(Param):
    def __init__(self, min: Any, max: Any, **kwargs: Any) -> None:
        self.min = min
        self.max = max
        super().__init__(**kwargs)

    def convert_raw(self, x: Any) -> Any:
        x += 1.0
        x /= 2.0
        x *= self.max - self.min
        x += self.min
        return x


class ParamFloatExp(ParamFloat):
    """An exponentially distributed (i.e. uniform in logspace) parameter."""

    def __init__(self, min: Any, max: Any, power: Any = 0.5, **kwargs: Any) -> None:
        self.power = power

        if self.power is None:
            mn = math.log(min)
            mx = math.log(max)
        else:
            mn = min**self.power
            mx = max**self.power

        super().__init__(min=mn, max=mx, **kwargs)

    def convert_raw(self, x: Any) -> Any:
        if self.power is None:
            return math.exp(super().convert_raw(x))
        return super().convert_raw(x) ** (1 / self.power)


class ParamInt(Param):
    def __init__(self, min: Any, max: Any, **kwargs: Any) -> None:
        self.min = min
        self.max = max
        super().__init__(**kwargs)

    def convert_raw(self, x: Any) -> Any:
        x += 1.0
        x /= 2.0
        x *= self.max - self.min + 1
        x += self.min
        return min(int(x), self.max)


class ParamString(Param):
    def __init__(self, options: Any, name: Any) -> None:
        self.options = tuple(options)
        self.size = len(self.options)
        self.name = name

    def convert_raw(self, x: Any) -> Any:
        i = max(range(len(self.options)), key=lambda i: x[i])
        return self.options[i]


class ParamBool(Param):
    def __init__(self, name: Any) -> None:
        super().__init__(name)
        self.size = 2
        self.name = name

    def convert_raw(self, x: Any) -> Any:
        return x[0] > x[1]


def build_params(space: Any, exponential_param_power: Any = None) -> Any:
    """Build a list of ``Param`` objects from a search space dict.

    Parameters
    ----------
    space : dict[str, dict]
        The search space for a single method.
    exponential_param_power : float, optional
        Power parameter for ``ParamFloatExp``.

    Returns
    -------
    params : list[Param]
    """
    params: list[Param] = []
    for name, p in space.items():
        if p["type"] == "FLOAT":
            params.append(ParamFloat(p["min"], p["max"], name=name))
        elif p["type"] == "FLOAT_EXP":
            params.append(
                ParamFloatExp(
                    p["min"],
                    p["max"],
                    power=exponential_param_power,
                    name=name,
                )
            )
        elif p["type"] == "INT":
            params.append(ParamInt(p["min"], p["max"], name=name))
        elif p["type"] == "STRING":
            params.append(ParamString(p["options"], name=name))
        elif p["type"] == "BOOL":
            params.append(ParamBool(name=name))
        else:
            raise ValueError(f"Unknown parameter type {p['type']}")
    return params


def convert_raw(params: Any, x: Any) -> Any:
    """Convert a raw vector from [-1, 1] space into named parameters.

    Parameters
    ----------
    params : list[Param]
        The parameter definitions.
    x : array_like
        The raw vector.

    Returns
    -------
    named_params : dict[str, any]
    """
    result = {}
    i = 0
    for p in params:
        if p.size == 1:
            result[p.name] = p.convert_raw(x[i])
            i += 1
        else:
            result[p.name] = p.convert_raw(x[i : i + p.size])
            i += p.size
    return result


def num_params(params: Any) -> Any:
    """Return the total number of raw dimensions for a list of params."""
    return sum(p.size for p in params)


def generate_lhs_points(ndim: Any, n: Any, rng: Any) -> Any:
    """Generate ``n`` Latin Hypercube Sampled points in ``[-1, 1]^ndim``.

    Each dimension is divided into ``n`` equal strata and exactly one
    sample is drawn uniformly within each stratum. The stratum-to-sample
    assignment is independently permuted per dimension, ensuring good
    marginal coverage with no external dependencies.

    Parameters
    ----------
    ndim : int
        Number of raw dimensions.
    n : int
        Number of points to generate.
    rng : random.Random
        Random number generator instance.

    Returns
    -------
    points : list[list[float]]
        ``n`` points, each a list of ``ndim`` floats in ``[-1, 1]``.
    """
    if ndim == 0 or n <= 0:
        return []

    # build a permutation of strata indices for each dimension
    perms = []
    for _ in range(ndim):
        order = list(range(n))
        rng.shuffle(order)
        perms.append(order)

    points = []
    for i in range(n):
        point = []
        for d in range(ndim):
            stratum = perms[d][i]
            lo = -1.0 + 2.0 * stratum / n
            hi = -1.0 + 2.0 * (stratum + 1) / n
            point.append(rng.uniform(lo, hi))
        points.append(point)
    return points
