"""Profile decoder routes on independent records and audit the chosen route."""

from __future__ import annotations

import hashlib
import math
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local import get_platform_runtime
from flagquantum.errors import ValidationError
from flagquantum.qec import RotatedSurfaceCode, build_memory_circuit
from flagquantum.qec.adapters.stim import compile_stim_sampler, memory_to_stim_text
from flagquantum.qec.decoders.surface import AdaptiveParity
from flagquantum.qec.execution.spacetime_memory import spacetime_dem
from flagquantum.qec.execution.twin_noise import memory_noise
from flagquantum.twin.model import QPUDigitalTwin

from ._workflow_training import _local_stage
from .distributed.context import TorchDistributedContext


@dataclass(frozen=True)
class MemoryPlan:
    """The loss budget bounds dropped model mass, not observed logical errors."""

    distance: int = 5
    rounds: int = 2
    bond: int = 32
    shots: int = 4096
    pilot_shots: int = 1024
    seed: int = 13000
    round_seconds: float = 2e-6
    max_discarded_mass: float = 0.0

    def validate(self, world: int) -> None:
        if (self.distance, self.rounds) not in ((3, 2), (3, 3), (5, 2), (5, 3), (7, 2)):
            raise ValidationError("unsupported bounded surface memory layout")
        if (
            any(
                type(v) is not int or v < 1
                for v in (
                    self.shots,
                    self.pilot_shots,
                    self.bond,
                    self.distance,
                    self.rounds,
                )
            )
            or self.shots < world
            or not 2 <= self.bond <= 1024
        ):
            raise ValidationError(
                "invalid memory budgets or insufficient shots for all ranks"
            )
        if type(self.seed) is not int or not 0 <= self.seed < 2**31 - 2 * world:
            raise ValidationError("seed must allow independent pilot and audit streams")
        if (
            type(self.max_discarded_mass) not in (int, float)
            or not 0 <= self.max_discarded_mass < 1
        ):
            raise ValidationError("max_discarded_mass must be in [0,1)")


def _eligible(decoder: AdaptiveParity, budget: float) -> tuple[str, ...]:
    if not decoder.small.truncated:
        return ("full",)
    routes: tuple[str, ...] = ("full", "adaptive")
    if (
        budget > 0
        and max(0.0, 1 - decoder.small.retained_mass) + decoder.guard <= budget
    ):
        routes += ("compressed",)
    return routes


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        get_platform_runtime(device.type).synchronize(device)


def _predict(
    decoder: AdaptiveParity, mode: str, bits: torch.Tensor
) -> tuple[torch.Tensor, int]:
    if mode == "full":
        return decoder.exact(bits), 0
    if mode == "compressed":
        return decoder.compressed(bits), 0
    if mode != "adaptive":
        raise ValidationError("unknown memory route")
    result = decoder.decode(bits)
    return result.predictions, int(result.refined.sum())


def _profile(
    decoder: AdaptiveParity,
    modes: tuple[str, ...],
    bits: torch.Tensor,
    ctx: TorchDistributedContext,
) -> dict[str, float]:
    durations: dict[str, list[float]] = {mode: [] for mode in modes}
    for mode in modes:
        _predict(decoder, mode, bits)
    for i in range(3):
        shift = i % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            _sync(ctx.device)
            start = time.perf_counter()
            _predict(decoder, mode, bits)
            _sync(ctx.device)
            durations[mode].append(time.perf_counter() - start)
    return {m: statistics.median(durations[m]) for m in modes}


def run_memory(
    plan: MemoryPlan, twin: QPUDigitalTwin, ctx: TorchDistributedContext
) -> dict[str, Any]:
    """Use the slowest rank's median pilot time. Exclude reference audit from timing."""
    rank, world = ctx.rank, ctx.world_size
    with _local_stage(ctx, "surface memory pilot") as facts:
        plan.validate(world)
        code = RotatedSurfaceCode(plan.distance)
        noise = memory_noise(twin.noise_model, code, round_seconds=plan.round_seconds)
        memory = build_memory_circuit(code, rounds=plan.rounds)
        dem, order = spacetime_dem(memory, noise)
        circuit = memory_to_stim_text(memory, noise=noise)
        decoder = AdaptiveParity(dem, bond=plan.bond, device=ctx.device)
        modes = _eligible(decoder, plan.max_discarded_mass)
        with compile_stim_sampler(circuit, seed=plan.seed + rank) as sampler:
            pilot = (
                sampler.sample(shots=plan.pilot_shots)
                .detectors[:, order]
                .to(ctx.device)
            )
        timings = _profile(decoder, modes, pilot, ctx)
        medians = torch.tensor(
            [timings[m] for m in modes], device=ctx.device, dtype=torch.float64
        )
        facts.update(plan=asdict(plan), modes=modes)
    if world > 1:
        dist.all_reduce(
            medians,
            op=dist.ReduceOp.MAX,
            group=ctx.process_group,
        )
    timings = dict(zip(modes, medians.tolist(), strict=True))
    with _local_stage(ctx, "surface memory audit"):
        chosen = min(modes, key=timings.__getitem__)
        local = plan.shots // world + int(rank < plan.shots % world)
        elapsed = 0.0
        counts = torch.zeros(5, dtype=torch.int64, device=ctx.device)
        with compile_stim_sampler(circuit, seed=plan.seed + world + rank) as sampler:
            for start in range(0, local, plan.pilot_shots):
                sample = sampler.sample(shots=min(plan.pilot_shots, local - start))
                bits = sample.detectors[:, order].to(ctx.device)
                truth = sample.observables.flatten().to(ctx.device)
                _sync(ctx.device)
                begin = time.perf_counter()
                predicted, refined = _predict(decoder, chosen, bits)
                _sync(ctx.device)
                elapsed += time.perf_counter() - begin
                exact = decoder.exact(bits)
                counts[0] += len(bits)
                counts[1] += (predicted != truth).sum()
                counts[2] += (exact != truth).sum()
                counts[3] += (predicted != exact).sum()
                counts[4] += refined
        clock = torch.tensor(elapsed, dtype=torch.float64, device=ctx.device)
    if world > 1:
        dist.all_reduce(counts, group=ctx.process_group)
        dist.all_reduce(
            clock,
            op=dist.ReduceOp.MAX,
            group=ctx.process_group,
        )
    shots, failures, reference, disagreements, refined = counts.tolist()
    approximate = chosen == "compressed" and decoder.small.truncated
    if shots != plan.shots or (not approximate and disagreements):
        raise ArithmeticError(
            "decoder audit failed the requested exactness or shot budget"
        )
    return dict(
        plan=asdict(plan),
        snapshot=twin.snapshot.identity,
        circuit_sha256=hashlib.sha256(circuit.encode()).hexdigest(),
        detectors=dem.num_detectors,
        pilot_seeds=list(range(plan.seed, plan.seed + world)),
        test_seeds=list(range(plan.seed + world, plan.seed + 2 * world)),
        pilot_median_seconds=timings,
        selected=chosen,
        approximate=approximate,
        full_bond=decoder.full.peak_bond,
        compressed_bond=decoder.small.peak_bond,
        discarded_mass=max(0.0, 1 - decoder.small.retained_mass),
        refined=refined,
        shots=shots,
        failures=failures,
        logical_error_rate=failures / shots,
        reference_failures=reference,
        disagreements=disagreements,
        decode_seconds=float(clock),
        shots_per_second=shots / max(float(clock), math.ulp(1.0)),
    )
