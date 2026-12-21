"""Stateful random-greedy contraction planning derived from cotengra 0.8.3.

Derived from ``cotengra/pathfinders/path_basic.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under
Apache-2.0. Modifications: reduced to the CPU planning surface, fixed to the
pure-Python implementation, adapted to FlagQuantum's package layout and
type annotations, and kept free of tensor execution dependencies. See
``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import math
import random
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

from .greedy import (
    DEFAULT_MAX_NEIGHBORS,
    ContractionProcessor,
    ssa_to_linear,
)
from .oe import PathOptimizer
from .parallel import get_n_workers, parse_parallel_arg, submit
from .tree import ContractionTree
from .utils import get_rng as _get_rng


def optimize_random_greedy_track_flops(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    ntrials: int = 1,
    costmod: float | Sequence[float] = (0.1, 4.0),
    temperature: float | Sequence[float] = (0.001, 1.0),
    seed: int | random.Random | None = None,
    max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
    simplify: bool = True,
    use_ssa: bool = False,
    *,
    _accelerated: bool = False,
) -> tuple[Any, float]:
    """Run random greedy trials and return the best path and ``log10(flops)``.

    Random draws, early flop-limit stopping, and tie breaking match
    cotengra 0.8.3's pure-Python reference implementation exactly.
    """

    rng = _get_rng(seed)
    best_path: Any = None
    best_flops = float("inf")

    cp0 = ContractionProcessor(
        inputs,
        output,
        size_dict,
        track_flops=True,
        _accelerated=_accelerated,
    )
    if simplify:
        cp0.simplify()

    if isinstance(costmod, float):

        def next_costmod() -> float:
            return costmod

    else:

        def next_costmod() -> float:
            return float(rng.uniform(*costmod))

    if isinstance(temperature, float):

        def next_temperature() -> float:
            return temperature

    else:
        logtempmin, logtempmax = map(math.log, temperature)

        def next_temperature() -> float:
            return math.exp(rng.uniform(logtempmin, logtempmax))

    for _ in range(ntrials):
        cp = cp0.copy()
        success = cp.optimize_greedy(
            costmod=next_costmod(),
            temperature=next_temperature(),
            max_neighbors=max_neighbors,
            seed=rng,
        )
        if not success:
            continue

        cp.optimize_remaining_by_size()

        if cp.flops < best_flops:
            best_path = cp.ssa_path
            best_flops = cp.flops
            cp0.flops_limit = best_flops

    best_flops = math.log10(best_flops)

    if not use_ssa:
        best_path = ssa_to_linear(best_path, len(inputs))

    return best_path, best_flops


def get_optimize_random_greedy_track_flops(accel: bool | str = "auto") -> Any:
    if accel is True:
        return functools.partial(optimize_random_greedy_track_flops, _accelerated=True)
    if accel is False or accel == "auto":
        return optimize_random_greedy_track_flops
    raise ValueError(f"Unrecognized value for `accel`: {accel}.")


class RandomGreedyOptimizer(PathOptimizer):
    """Stateful random-greedy optimizer matching cotengra 0.8.3 serial results.

    The optional ``cotengrust`` accelerator is not required. ``accel="auto"`` resolves to the
    pure-Python implementation. Explicit workers split trials into seeded batches.
    """

    minimize = "flops"

    def __init__(
        self,
        max_repeats: int = 32,
        costmod: float | Sequence[float] = (0.1, 4.0),
        temperature: float | Sequence[float] = (0.001, 1.0),
        max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
        seed: int | random.Random | None = None,
        simplify: bool = True,
        accel: bool | str = False,
        parallel: bool | str | int = False,
    ) -> None:
        self.max_repeats = max_repeats

        self.costmod: tuple[float, ...]
        self.temperature: tuple[float, ...]
        if isinstance(costmod, float):
            self.costmod = (costmod, costmod)
        else:
            self.costmod = tuple(costmod)

        if isinstance(temperature, float):
            self.temperature = (temperature, temperature)
        else:
            self.temperature = tuple(temperature)

        self.max_neighbors = max_neighbors
        self.simplify = simplify
        self.rng = _get_rng(seed)
        self.best_ssa_path = None
        self.best_flops = float("inf")
        self.tree: ContractionTree | None = None
        self._optimize_fn = get_optimize_random_greedy_track_flops(accel)

        if isinstance(parallel, int) and type(parallel) is not bool and parallel < 1:
            raise ValueError("Worker count must be positive")
        self._pool = parse_parallel_arg(parallel)
        self._nworkers = 1 if self._pool is None else get_n_workers(self._pool)

    def maybe_update_defaults(self, **kwargs: Any) -> dict[str, Any]:
        options = {
            "costmod": self.costmod,
            "temperature": self.temperature,
            "simplify": self.simplify,
            "max_neighbors": self.max_neighbors,
        }
        options.update(kwargs)
        return options

    def ssa_path(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
        **kwargs: Any,
    ) -> Any:
        if self._pool is None:
            ssa_path, flops = self._optimize_fn(
                inputs,
                output,
                size_dict,
                use_ssa=True,
                ntrials=self.max_repeats,
                seed=self.rng.randint(0, 2**32 - 1),
                **self.maybe_update_defaults(**kwargs),
            )
        else:
            # XXX: just use small batchsize if can't find num_workers?
            nbatches = self._nworkers
            batchsize = self.max_repeats // nbatches
            batchremainder = self.max_repeats % nbatches
            each_ntrials = [batchsize + (i < batchremainder) for i in range(nbatches)]

            fs = [
                submit(
                    self._pool,
                    self._optimize_fn,
                    inputs,
                    output,
                    size_dict,
                    use_ssa=True,
                    ntrials=ntrials,
                    seed=self.rng.randint(0, 2**32 - 1),
                    **self.maybe_update_defaults(**kwargs),
                )
                for ntrials in each_ntrials
                if (ntrials > 0)
            ]
            ssa_path, flops = min((f.result() for f in fs), key=lambda x: x[1])

        if flops < self.best_flops:
            self.best_ssa_path = ssa_path
            self.best_flops = flops

        return self.best_ssa_path

    def search(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
        **kwargs: Any,
    ) -> ContractionTree:
        ssa_path = self.ssa_path(
            inputs,
            output,
            size_dict,
            **self.maybe_update_defaults(**kwargs),
        )
        self.tree = ContractionTree.from_ssa_path(
            inputs,
            output,
            size_dict,
            ssa_path,
        )
        return self.tree

    def __call__(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
        memory_limit: Any = None,
        **kwargs: Any,
    ) -> Any:
        ssa_path = self.ssa_path(
            inputs,
            output,
            size_dict,
            **self.maybe_update_defaults(**kwargs),
        )
        return ssa_to_linear(ssa_path)
