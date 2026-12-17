"""Reserved 15-to-1 batches with heralded, shot-dependent dispatch."""

from __future__ import annotations

from functools import lru_cache
from itertools import groupby
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec.resources.error_model import LogicalErrorModel, SurfaceCodeScheme
from flagquantum.qec.resources.fifteen_to_one import FifteenToOneFactory
from flagquantum.simulation.density_matrix import density_matrix_from_ir

# Each input Z contributes the Pauli word of its rotation. Every nonzero
# check mask occurs once. The output bit makes each word odd weight.
_WORDS = np.array(
    [m | (16 if m.bit_count() % 2 == 0 else 0) for m in range(1, 16)], dtype=np.uint8
)


@lru_cache(maxsize=64)
def _outcomes(distance: int, noise: float, raw: bool) -> NDArray[np.float64]:
    """Joint X-check and twirled A measurement, output in the high bit."""
    model = LogicalErrorModel(noise, SurfaceCodeScheme.gidney_fowler())
    ir = FifteenToOneFactory(distance, distance, distance)._factory_ir(
        model, raw_inputs=raw
    )
    rho = density_matrix_from_ir(ir, device="cpu", dtype=torch.complex128)[0].numpy()
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    basis = np.diag([1, np.exp(1j * np.pi / 4)]) @ h
    for _ in range(4):
        basis = np.kron(basis, h)
    p = np.diag(basis.conj().T @ rho @ basis).real
    if p.min() < -1e-12 or abs(p.sum() - 1) > 1e-10:
        raise ValueError("invalid factory measurement distribution")
    p = p.clip(min=0)
    return cast(NDArray[np.float64], p / p.sum())


class _Pipeline:
    def __init__(self, levels: list[_Row], noise: float, seed: int, pooled: bool):
        self.levels = levels
        self.rng = np.random.default_rng([seed, 1502])
        self.pooled = pooled
        self.probs = []
        self.stages: list[_Row] = []
        for i, level in enumerate(levels):
            if i and (
                level["upstream_batches"] != 2
                or levels[i - 1]["lanes"] != 8 * level["lanes"]
            ):
                raise ValueError("expected eight upstream lanes per factory")
            d = level["distance"]
            self.probs.append(_outcomes(d, noise, i == 0))
            self.stages.append(
                dict(
                    distance=d,
                    lanes=level["lanes"],
                    attempt_limit=level["attempt_limit"],
                    attempts=0,
                    retries=0,
                    rejections=0,
                    starved=0,
                    accepted=0,
                    discarded=0,
                    stored_state_cycles=0,
                    storage_faults=0,
                    storage_z_per_cycle=SurfaceCodeScheme.gidney_fowler().logical_error_rate(
                        d, noise
                    ),
                )
            )

    def store(self, i: int, bits: np.ndarray, age: np.ndarray) -> np.ndarray:
        if np.any(age < 0):
            raise ValueError("resource missed its deadline")
        stats = self.stages[i]
        stats["stored_state_cycles"] += int(age.sum())
        parity = (1 - np.power(1 - 2 * stats["storage_z_per_cycle"], age)) / 2
        flips = self.rng.random(age.shape) < parity
        stats["storage_faults"] += int(flips.sum())
        return cast(np.ndarray, bits ^ flips)

    def inputs(self, i: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Two upstream waves per parent. Store until the parent's start."""
        # Bound intermediate arrays as the tree fans out by 15 or 16.
        if n > 8192:
            ready = np.empty(n, dtype=bool)
            mask = np.empty(n, dtype=np.uint8)
            for a in range(0, n, 8192):
                b = min(a + 8192, n)
                ready[a:b], mask[a:b] = self.inputs(i, b - a)
            return ready, mask
        period = self.levels[i]["period"]
        left = self.batch(i, n, 8, 8)
        width = 8 if self.pooled else 7
        right = self.batch(i, n, width, width)
        ok, bits, ages = (
            np.column_stack(pair) for pair in zip(left, right, strict=True)
        )
        ages[:, :8] += period
        # Never inspect hidden Z bits to decide which deliveries to keep.
        pick = np.argsort(~ok, axis=1, kind="stable")[:, :15]
        ready = ok.sum(axis=1) >= 15
        self.stages[i]["discarded"] += int(ok.sum()) - 15 * int(ready.sum())
        rows = np.flatnonzero(ready)[:, None]
        idx = (rows, pick[ready])
        faults = self.store(i, bits[idx], ages[idx])
        mask = np.zeros(n, dtype=np.uint8)
        mask[ready] = np.bitwise_xor.reduce(faults * _WORDS, axis=1)
        return ready, mask

    def batch(
        self, i: int, n: int, need: int, width: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run independent groups of lanes up to their reserved deadline."""
        level = self.levels[i]
        stats = self.stages[i]
        limit = level["attempt_limit"]
        spacing = level["period"] // limit
        ok = np.zeros((n, width), dtype=bool)
        bits = np.zeros_like(ok)
        ages = np.zeros((n, width), dtype=np.int64)
        for k in range(limit):
            active = (~ok) & (ok.sum(axis=1) < need)[:, None]
            count = int(active.sum())
            if not count:
                break
            if i:
                ready, mask = self.inputs(i - 1, count)
            else:
                ready = np.ones(count, dtype=bool)
                mask = np.zeros(count, dtype=np.uint8)
            stats["starved"] += count - int(ready.sum())
            stats["attempts"] += int(ready.sum())
            if k:
                stats["retries"] += int(ready.sum())
            outcome = (
                self.rng.choice(32, size=count, p=self.probs[i]).astype(np.uint8) ^ mask
            )
            passed = ready & ((outcome & 15) == 0)
            stats["rejections"] += int(ready.sum()) - int(passed.sum())
            stats["accepted"] += int(passed.sum())
            ok[active] = passed
            bits[active] = (outcome & 16) != 0
            ages[active] = (limit - 1 - k) * spacing
        return ok, bits, ages


def _sample_pipeline(
    plan: _Row, shots: int, seed: int, noise: float, pooled: bool
) -> tuple[_Row, dict[int, np.ndarray]]:
    levels = plan["factory_levels"]
    pipeline = _Pipeline(levels, noise, seed, pooled)
    top = levels[-1]
    errors = {}
    complete = np.ones(shots, dtype=bool)
    faulty = 0
    ops = (op for op in plan["operations"] if op["gate"] == "t")
    for batch, group in groupby(ops, key=lambda op: op["batch"]):
        requests = list(group)
        demand = len(requests)
        width = top["lanes"] if pooled else demand
        ok, bits, ages = pipeline.batch(len(levels) - 1, shots, demand, width)
        complete &= ok.sum(axis=1) >= demand
        if pooled:
            pick = np.argsort(~ok, axis=1, kind="stable")[:, :demand]
            pipeline.stages[-1]["discarded"] += int(
                np.maximum(ok.sum(axis=1) - demand, 0).sum()
            )
            ok, bits, ages = (
                np.take_along_axis(x, pick, axis=1) for x in (ok, bits, ages)
            )
        deadline = top["first_output"] + batch * top["period"]
        for j, op in enumerate(requests):
            age = np.where(ok[:, j], ages[:, j] + op["start"] - deadline, 0)
            z = ok[:, j] & pipeline.store(-1, bits[:, j], age)
            faulty += int(z.sum())
            errors[op["index"]] = z
    report = dict(
        pipeline.stages[-1],
        noise=noise,
        policy="pooled" if pooled else "reserved",
        stages=pipeline.stages,
        completed_shots=int(complete.sum()),
        aborted_shots=shots - int(complete.sum()),
        supply_blocked_cycles=plan["supply_blocked_cycles"],
        faulty_deliveries=faulty,
        raw_states=15 * pipeline.stages[0]["attempts"],
    )
    return report, {k: v[complete].astype(np.uint8) for k, v in errors.items()}
