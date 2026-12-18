"""Execute independent fault orders and account for staged or adaptive allocation."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations, islice

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.effect_lookup import _Batch, _Lookup
from flagquantum.qec._surgery.accelerators.multi_device import _DeviceGroup
from flagquantum.qec._surgery.certification.fifth_order import _Five
from flagquantum.qec._surgery.certification.fourth_order import _Four
from flagquantum.qec._surgery.certification.sixth_order import _Six
from flagquantum.qec._surgery.estimation.allocation import _plan_allocation
from flagquantum.qec._surgery.estimation.checkpoint import _Checkpoint
from flagquantum.qec._surgery.estimation.config import _Options
from flagquantum.qec._surgery.estimation.records import (
    _Devices,
    _Laws,
    _Outcome,
    _Problem,
)
from flagquantum.qec._surgery.estimation.replay import (
    _count_packed,
    _directed_groups,
    _interval,
    _sample_directed,
    _stratum,
)
from flagquantum.qec._surgery.estimation.sequential import _stages
from flagquantum.qec._surgery.sampling.paths import _Count
from flagquantum.qec._surgery.sampling.wide_sampling import _WideLaw


def _pair_starts(size: int) -> NDArray[np.int64]:
    """First pair rank for each left index, ending with the total pair count."""
    rows = np.arange(size, dtype=np.int64)
    return rows * (2 * size - rows - 1) // 2


def _pair_indices(
    starts: NDArray[np.int64], start: int, count: int
) -> NDArray[np.int64]:
    """Unrank a contiguous range of the strict upper triangle in row order."""
    rank = np.arange(start, start + count, dtype=np.int64)
    left = np.searchsorted(starts, rank, side="right") - 1
    right = left + 1 + (rank - starts[left])
    return np.column_stack((left, right))


@dataclass(slots=True)
class _Orders:
    plan: _Row
    options: _Options
    problem: _Problem
    laws: _Laws
    devices: _Devices
    alpha: float
    lookup: _Lookup | None
    sampling_pool: ThreadPoolExecutor | None
    strata: list[_Row]
    log_empty: float
    queued: dict[tuple[int, ...], Callable[[], int]] = field(default_factory=dict)

    def run_order(
        self,
        k: int,
        budget: int,
        eight_shots: int | None,
        *,
        pilot: bool = False,
        stage: int = 0,
    ) -> _Row:
        directed: _Four | _Five | _Six | _WideLaw | None
        directed = (
            self.laws.wide
            if k == self.laws.leading and self.laws.wide is not None
            else {4: self.laws.four, 5: self.laws.five, 6: self.laws.six}.get(k)
        )
        if directed is not None and self.lookup is not None:
            return _sample_directed(
                directed,
                self.problem.layout,
                self.plan,
                self.problem.events,
                self.lookup,
                int((self.problem.signs[0] < 0) ^ self.problem.target[0]),
                self.strata[0]["conditional_rate"],
                self.problem.masses[k],
                budget,
                self.options.batch_shots,
                self.alpha,
                pilot,
                stage,
                eight_shots,
                self.options.sampling_workers,
                self.sampling_pool,
                self.devices.device_sampler,
                self.devices.device_samplers,
                self.queued,
            )
        n = self.problem.sizes[k] if self.problem.exact[k] else budget
        key: tuple[int, ...] = (k, 0) if pilot else (k,)
        if stage:
            key = (k, 2, stage)
        if self.options.sampling_device == "cuda" and k == self.devices.count_order:
            # Sample the entire conditional stratum, including hidden mechanisms.
            reference = self.strata[0]["conditional_rate"]
            if self.devices.device_samplers:
                assert self.problem.layout.group is not None
                hits = self.problem.layout.group.submit_device(
                    self.devices.device_samplers,
                    n,
                    self.options.batch_shots,
                    self.options.seed,
                    key,
                    int(reference),
                )()
            else:
                assert self.devices.device_sampler is not None
                hits = _count_packed(
                    self.problem.layout,
                    self.plan,
                    self.problem.events,
                    self.devices.device_sampler.batches(
                        n, self.options.batch_shots, self.options.seed, key
                    ),
                    int((self.problem.signs[0] < 0) ^ self.problem.target[0]),
                    reference,
                )
            lo, hi = _interval(hits, n, self.alpha)
            return _stratum(
                k, self.problem.masses[k], n, hits, False, True, hits / n, lo, hi
            )
        return self._sample_host(k, n, key)

    def _sample_host(self, k: int, n: int, key: tuple[int, ...]) -> _Row:
        """Replay exact subsets or draw from the conditional count law."""
        rng = np.random.default_rng(
            np.random.SeedSequence(self.options.seed, spawn_key=key)
        )
        sampler = (
            self.problem.layout.ideal.compile_sampler(seed=int(rng.integers(2**63)))
            if not self.problem.certain
            else None
        )
        law = _Count(self.problem.p, k)
        packed = self.lookup is not None and self.problem.exact[k] and k in (1, 2)
        if packed and k == 2:
            starts = _pair_starts(len(self.problem.ids))
        patterns = (
            combinations(self.problem.ids, k)
            if self.problem.exact[k] and not packed
            else None
        )
        hits = 0
        totals = []

        def draws() -> Iterator[tuple[_Batch, NDArray[np.int64] | None]]:
            for start in range(0, n, self.options.batch_shots):
                count = min(self.options.batch_shots, n - start)
                chosen = None
                if packed and self.lookup is not None:
                    if k == 1:
                        chosen = self.problem.ids[start : start + count, None]
                    else:
                        chosen = self.problem.ids[_pair_indices(starts, start, count)]
                    bits = self.lookup(chosen)
                else:
                    bits = np.zeros((count, len(self.problem.p) // 8), dtype=np.uint8)
                    if patterns is None:
                        law.force(bits, rng)
                    else:
                        chosen = np.array(list(islice(patterns, count)), dtype=np.int64)
                        np.bitwise_or.at(
                            bits,
                            (np.arange(count)[:, None], chosen // 8),
                            (1 << (chosen % 8)).astype(np.uint8),
                        )
                yield bits, chosen

        for flips, chosen in self.problem.layout._batches(
            self.plan, self.problem.events, draws(), self.problem.checked, packed
        ):
            count = len(flips)
            ideal = (
                (self.problem.signs < 0) if sampler is None else sampler.sample(count)
            )
            wrong = np.any((ideal ^ flips) != self.problem.target, axis=1)
            hits += int(wrong.sum())
            if chosen is not None and wrong.any():
                # Conditional subset weights are proportional to products of odds.
                probs = self.problem.p[chosen[wrong]]
                logs = (np.log(probs) - np.log1p(-probs)).sum(axis=1)
                totals.append(
                    float(np.exp(logs + (self.log_empty - law.log_mass)).sum())
                )
        if self.problem.exact[k]:
            rate = 1.0 if hits == n else min(1.0, math.fsum(totals))
            lo = hi = rate
        else:
            rate = hits / n
            lo, hi = _interval(hits, n, self.alpha)
        return _stratum(
            k,
            self.problem.masses[k],
            n,
            hits,
            self.problem.exact[k],
            packed,
            rate,
            lo,
            hi,
        )

    def evaluate(
        self,
        certified: int,
        pool: int,
        sampled: int,
        eight_active: bool,
        saved: _Checkpoint | None,
        group: _DeviceGroup | None,
    ) -> _Outcome:
        if not self.strata and self.problem.exact[0]:
            self.strata.append(self.run_order(0, self.problem.budgets[0], None))
        allocation: list[_Row] = []
        if self.options.adaptive and self.options.target_width is None:
            allocation = _plan_allocation(
                self.problem.budgets,
                self.problem.exact,
                eight_active,
                self.alpha,
                lambda k, n, extra: self.run_order(k, n, extra, pilot=True),
            )
        pilot_shots = sum(r["pilot_shots"] for r in allocation)
        assigned: dict[int, int] = {}
        eight_count = None
        for row in allocation:
            k = row["order"]
            assigned[k] = assigned.get(k, 0) + row["shots"]
            if row["subgroup"] == "length_eight":
                eight_count = row["shots"]

        first_stage = 0
        if self.options.target_width is not None and sampled:
            first_stage = 1
            count = min(2048, max(1, pool // (16 * sampled)))
            if eight_active:
                eight_count = count
            assigned = {
                k: count * (2 if k == 4 and eight_active else 1)
                for k in range(len(self.problem.budgets))
                if not self.problem.exact[k]
            }
            # Spend a final partial group here when no further full look fits.
            if pool - count * sampled < sampled:
                assigned[min(assigned)] += pool - count * sampled
        # Only fixed budgets are known before the first observation.
        # Each lane executes its own queue in order, so it can cross a subgroup
        # boundary while another lane is still processing the previous group.
        if (
            not self.options.adaptive
            and self.options.target_width is None
            and self.devices.device_samplers
            and group is not None
            and group.pipeline
            and group.width > 1
        ):
            reference = self.strata[0]["conditional_rate"]
            for order, law in (
                (4, self.laws.four),
                (5, self.laws.five),
                (6, self.laws.six),
            ):
                if law is None:
                    continue
                groups = _directed_groups(
                    law, reference, self.problem.budgets[order], None
                )
                for i, (_, shots, _) in enumerate(groups):
                    if shots:
                        key = (order, i)
                        self.queued[key] = group.submit_device(
                            self.devices.device_samplers,
                            shots,
                            self.options.batch_shots,
                            self.options.seed,
                            key,
                            int(reference),
                        )
        for k in range(len(self.strata), len(self.problem.budgets)):
            budget = self.problem.budgets[k]
            if 1 <= k <= certified:
                # A corrected trajectory has the same output as the zero-fault
                # reference, which may itself disagree with the user's expectation.
                rate = self.strata[0]["conditional_rate"]
                mass = self.problem.masses[k]
                self.strata.append(
                    dict(
                        order=k,
                        mass=mass,
                        shots=0,
                        failures=0,
                        exact=True,
                        certified_patterns=self.problem.sizes[k],
                        packed_effects=False,
                        conditional_rate=rate,
                        conditional_lower=rate,
                        conditional_upper=rate,
                        contribution=mass * rate,
                        lower=mass * rate,
                        upper=mass * rate,
                    )
                )
                continue
            self.strata.append(
                self.run_order(
                    k, assigned.get(k, budget), eight_count, stage=first_stage
                )
            )
        sequential = {}
        if self.options.target_width is not None:
            sequential = _stages(
                self.strata,
                pool,
                self.problem.tail,
                self.alpha,
                self.options.target_width,
                lambda k, n, extra, stage: self.run_order(k, n, extra, stage=stage),
                tilted=self.options.tilted,
                checkpoint=saved,
            )
            if saved is not None and saved.extra:
                pool += saved.extra
                sequential["extra_shots"] = saved.extra

        return _Outcome(self.strata, allocation, pilot_shots, sequential, pool)
