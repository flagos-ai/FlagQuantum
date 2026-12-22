"""Estimate reuse across dense, uniformly sampled and local configurations.

Derived from ``cotengra/scoring.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import math
from typing import Any

from .cost import FlopsObjective


class MultiObjective(FlopsObjective):
    __slots__ = ("num_configs",)

    def __init__(self, num_configs: int) -> None:
        super().__init__()
        if num_configs < 1:
            raise ValueError("num_configs must be positive")
        self.num_configs = num_configs

    def __repr__(self) -> str:
        coeff = f", coeff={self.coeff}" if hasattr(self, "coeff") else ""
        return f"{type(self).__name__}(num_configs={self.num_configs}{coeff})"

    def compute_mult(self, dims: Any) -> Any:
        raise NotImplementedError

    def estimate_node_mult(self, tree: Any, node: Any) -> Any:
        return self.compute_mult(
            [tree.size_dict[ix] for ix in tree.get_node_var_inds(node)]
        )

    def estimate_node_cache_mult(
        self, tree: Any, node: Any, sliced_ind_ordering: Any
    ) -> Any:
        node_var_inds = tree.get_node_var_inds(node)

        # indices which are the first 'k' in the sliced ordering
        non_heavy_inds = [
            ix
            for ix in tree.get_node_var_inds(node)
            if ix not in sliced_ind_ordering[: len(node_var_inds)]
        ]

        # each of these cycles 'out of sync' and thus must be kept
        return self.compute_mult([tree.size_dict[ix] for ix in non_heavy_inds])


class MultiObjectiveDense(MultiObjective):
    """Number of intermediate configurations is expected to scale as if all
    configurations are present.
    """

    __slots__ = ()

    def compute_mult(self, dims: Any) -> Any:
        return math.prod(dims)


def expected_coupons(num_sub: int, num_total: int) -> Any:
    """If we draw a random 'coupon` which can take `num_sub` different values
    `num_total` times, how many unique coupons will we expect?
    """
    if num_sub == 1:
        return float(num_total > 0)
    return -num_sub * math.expm1(num_total * math.log1p(-1 / num_sub))


class MultiObjectiveUniform(MultiObjective):
    """Number of intermediate configurations is expected to scale as if all
    configurations are randomly draw from a uniform distribution.
    """

    __slots__ = ()

    def compute_mult(self, dims: Any) -> Any:
        return expected_coupons(math.prod(dims), self.num_configs)


class MultiObjectiveLinear(MultiObjective):
    """Number of intermediate configurations is expected to scale linearly with
    respect to number of variable indices (e.g. VMC like 'locally connected'
    configurations).
    """

    __slots__ = ("coeff",)

    def __init__(self, num_configs: int, coeff: float = 1) -> None:
        self.coeff = coeff
        super().__init__(num_configs=num_configs)

    def compute_mult(self, dims: Any) -> Any:
        return min(self.coeff * len(dims), self.num_configs)
