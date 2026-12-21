"""Random and Latin hypercube parameter samplers.

Derived from ``cotengra/hyperoptimizers/hyper_random.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from ..optlib import HyperOptLib, register_hyper_optlib
from ..utils import get_rng as _get_rng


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
        optimizer: Any = None,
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


register_hyper_optlib("random", RandomOptLib, {"lhs": True})
register_hyper_optlib("random-uniform", RandomOptLib, {"lhs": False})
