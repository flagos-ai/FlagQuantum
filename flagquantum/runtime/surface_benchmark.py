"""Distributed shot evaluation of a calibrated one-round surface memory."""

from __future__ import annotations

import hashlib
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.qec import RotatedSurfaceCode, build_memory_circuit
from flagquantum.qec.adapters.stim import compile_stim_sampler, memory_to_stim_text
from flagquantum.qec.decoders._ai.assessment import paired_p_value
from flagquantum.qec.decoders._ai.parity_train import compile_train
from flagquantum.qec.decoders._ai.surface_pairs import (
    discover,
    fit_pair,
    fold,
    hypotheses,
    score,
    signatures,
    surface_dem,
)
from flagquantum.qec.execution.twin_noise import memory_noise
from flagquantum.twin.model import QPUDigitalTwin

from ._workflow_training import _agree
from .distributed.context import TorchDistributedContext
from .distributed.scope_state import _group_global_rank


def surface_study(
    twin: QPUDigitalTwin,
    *,
    distance: int = 7,
    burst: float = 0.02,
    injected: tuple[int, int] = (6, 17),
    seed: int = 8100,
    shots: int = 1000000,
    training: int = 50000,
    validation: int = 50000,
    bond: int = 24,
    context: TorchDistributedContext,
) -> dict[str, Any]:
    """Use disjoint training, validation and per-rank test streams."""
    rank, world, device = context.rank, context.world_size, context.device
    process_group = context.process_group
    if (
        world < 1
        or not 0 <= rank < world
        or (
            world > 1
            and (
                not dist.is_initialized()
                or not context.initialized
                or dist.get_world_size(process_group) != world
                or dist.get_rank(process_group) != rank
            )
        )
    ):
        raise ValueError("inconsistent distributed context")
    if world > 1:
        _agree(
            (
                twin.snapshot.identity,
                twin.noise_model.identity,
                distance,
                burst,
                injected,
                seed,
                shots,
                training,
                validation,
                bond,
            ),
            context,
        )
    if (
        distance not in (5, 7)
        or not 0 <= burst < 0.5
        or not 0 <= injected[0] < injected[1] < distance**2
    ):
        raise ValueError(
            "expected a supported surface distance, rate and ordered wire pair"
        )
    if (
        any(type(b) is not int or b < 1 for b in (training, validation, shots))
        or shots < world
    ):
        raise ValueError(
            "positive budgets and at least one test shot per rank required"
        )
    if type(seed) is not int or not 0 <= seed < 2**31 - world - 3:
        raise ValueError("invalid seed block")
    if twin.noise_model.identity != twin.snapshot.noise_model_identity:
        raise ValueError("frozen Twin was modified")
    code = RotatedSurfaceCode(distance)
    noise = memory_noise(twin.noise_model, code, round_seconds=2e-6)
    rates = noise.data_flip_per_qubit
    assert rates is not None
    circuit = memory_to_stim_text(build_memory_circuit(code, rounds=1), noise=noise)
    if burst:
        circuit = f"CORRELATED_ERROR({burst}) X{injected[0]} X{injected[1]}\n" + circuit
    dem = surface_dem(code, rates)
    reference = compile_train(dem, bond=128, device=device)
    if abs(reference.retained_mass - 1) > 1e-10:
        raise ValueError("reference contraction truncated")
    compressed = compile_train(dem, bond=bond, device=device)
    signs = signatures(code, device)
    width = dem.num_detectors
    # Replicate the small training set. Test streams alone are sharded.
    with compile_stim_sampler(circuit, seed=seed) as sampler:
        bits = fold(sampler.sample(shots=training).detectors, width).to(device)
    matches, estimate = discover(bits, signs, rates)
    shifts, flips = hypotheses(code, signs, matches[0])
    weights = fit_pair(reference, bits, shifts, flips, seed + 1)
    if world > 1:
        _agree(matches, context)
        dist.broadcast(
            weights,
            src=_group_global_rank(process_group, 0),
            group=process_group,
        )

    def run(count: int, stream: int) -> dict[str, int | float]:
        totals = torch.zeros(9, dtype=torch.int64, device=device)
        with compile_stim_sampler(circuit, seed=stream) as sampler:
            for start in range(0, count, 16384):
                batch = sampler.sample(shots=min(16384, count - start))
                records = fold(batch.detectors, width).to(device)
                totals += score(
                    records,
                    batch.observables.to(device),
                    reference,
                    compressed,
                    shifts,
                    flips,
                    weights,
                )
        if world > 1 and stream >= seed + 3:
            dist.all_reduce(totals, group=process_group)
        values = totals.tolist()
        return dict(
            baseline_failures=values[0],
            full_failures=values[1],
            compressed_failures=values[2],
            wins=values[3],
            losses=values[4],
            changed_by_compression=values[5],
            fallback_shots=values[6],
            full_wins=values[7],
            full_losses=values[8],
            full_paired_p_value=paired_p_value(values[7], values[8]),
            paired_p_value=paired_p_value(values[3], values[4]),
        )

    val = run(validation, seed + 2)
    enabled = (
        len(matches) == 1
        and val["wins"] > val["losses"]
        and val["paired_p_value"] < 0.025
    )
    test = run(shots // world + int(rank < shots % world), seed + 3 + rank)
    return dict(
        distance=distance,
        rounds=1,
        raw_detectors=2 * width,
        folded_detectors=width,
        snapshot=twin.snapshot.identity,
        data_flip=list(rates),
        circuit_sha256=hashlib.sha256(circuit.encode()).hexdigest(),
        injected_pair=injected if burst else None,
        injected_probability=burst,
        candidates=distance**2 * (distance**2 - 1) // 2,
        top_equivalent_pairs=matches,
        moment_estimate=estimate,
        weights_none_first_second_both=weights.tolist(),
        reference_bond=reference.peak_bond,
        compressed_bond=compressed.peak_bond,
        retained_mass=compressed.retained_mass,
        device=device.type,
        world_size=world,
        backend=context.backend,
        seed=seed,
        test_seeds=list(range(seed + 3, seed + 3 + world)),
        training=training,
        validation_shots=validation,
        validation=val,
        enabled=enabled,
        shots=shots,
        test=test,
        selected_failures=test[
            "compressed_failures" if enabled else "baseline_failures"
        ],
    )
