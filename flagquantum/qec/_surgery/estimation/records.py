"""Per-estimate inputs and results shared between estimation stages."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.device_sampling import _DeviceSampler
from flagquantum.qec._surgery.certification.fifth_order import _Five
from flagquantum.qec._surgery.certification.fourth_order import _Four
from flagquantum.qec._surgery.certification.sixth_order import _Six
from flagquantum.qec._surgery.estimation.replay import _Layout
from flagquantum.qec._surgery.sampling.wide_sampling import _WideLaw
from flagquantum.qec.dem.graph import DecodingGraph


@dataclass(frozen=True, slots=True)
class _Problem:
    layout: _Layout
    events: list[_Row]
    p: NDArray[np.float64]
    ids: NDArray[np.intp]
    budgets: tuple[int, ...]
    initial: int
    cap: int
    masses: list[float]
    tail: float
    initial_tail: float
    added: int
    checked: list[int]
    target: NDArray[np.uint8]
    signs: NDArray[np.int64]
    certain: bool
    sizes: list[int]
    exact: list[bool]


@dataclass(frozen=True, slots=True)
class _Laws:
    four: _Four | None
    five: _Five | None
    six: _Six | None
    wide: _WideLaw | None
    leading: int
    conditional_four: bool
    directed_graph: DecodingGraph | None
    partition_key: Hashable | None
    effects: NDArray[np.uint8] | None


@dataclass(frozen=True, slots=True)
class _Devices:
    device_sampler: _DeviceSampler | None
    device_samplers: dict[torch.device, _DeviceSampler]
    count_order: int


@dataclass(frozen=True, slots=True)
class _Outcome:
    strata: list[_Row]
    allocation: list[_Row]
    pilot_shots: int
    sequential: _Row
    pool: int
