"""Measure a reusable full-channel decoder on fresh rotated memory records."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import statistics
import sys
from dataclasses import asdict
from time import perf_counter
from typing import Any

import torch

from flagquantum.compute.local import get_platform_runtime
from flagquantum.qec.adapters.stim import compile_stim_sampler
from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.execution.circuit_pauli import (
    CircuitPauli,
    CorrelatedDecoder,
    DecoderProfile,
    compile_pauli_memory,
)


def measure(
    distance: int,
    rounds: int,
    basis: str,
    device: str,
    batch_size: int,
    batches: int,
    seed: int,
    profile: bool = False,
) -> dict[str, Any]:
    """One configuration per process so peak RSS includes only that experiment."""
    if (
        distance not in (3, 5, 7, 9, 11)
        or not 2 <= rounds <= 7
        or basis not in ("x", "z")
        or not 1 <= batch_size <= 256
        or not 2 <= batches <= 256
        or not 0 <= seed < 2**31 - 1
    ):
        raise ValueError("invalid memory benchmark configuration")
    text, model, _ = compile_pauli_memory(
        RotatedSurfaceCode(distance), rounds, basis, CircuitPauli()
    )

    target = torch.device(device)
    platform = get_platform_runtime(target.type)
    start = perf_counter()
    counters = DecoderProfile() if profile else None
    decoder = CorrelatedDecoder(
        model, device=device, batch_size=batch_size, profile=counters
    )
    platform.synchronize(target)
    compile_seconds = perf_counter() - start
    with compile_stim_sampler(text, seed=seed + 1) as warm:
        decoder.decode(warm.sample(shots=batch_size).detectors)
    baseline = asdict(counters) if counters is not None else {}
    hits = decoder.cache_hits
    durations = []
    errors = 0
    with compile_stim_sampler(text, seed=seed) as sampler:
        for _ in range(batches):
            data = sampler.sample(shots=batch_size)
            start = perf_counter()
            predictions = decoder.decode(data.detectors)
            platform.synchronize(target)
            durations.append(perf_counter() - start)
            errors += int((predictions != data.observables.flatten().bool()).sum())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    shots = batch_size * batches
    return dict(
        distance=distance,
        rounds=rounds,
        basis=basis,
        bp_device=device,
        native_enabled=decoder.native_enabled,
        shots=shots,
        seed=seed,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        detectors=model.num_detectors,
        mechanisms=len(model.errors),
        edges=sum(len(e.detectors) for e in model.errors),
        batch_size=batch_size,
        batches=batches,
        compile_seconds=compile_seconds,
        hits=decoder.cache_hits - hits,
        decode_seconds=sum(durations),
        profile={k: v - baseline[k] for k, v in asdict(counters).items()}
        if counters is not None
        else None,
        errors=errors,
        logical_error_rate=errors / shots,
        shots_per_second=shots / sum(durations),
        batch_median_ms=statistics.median(durations) * 1000,
        batch_p95_ms=sorted(durations)[math.ceil(0.95 * batches) - 1] * 1000,
        process_peak_mib=peak / (2**20 if sys.platform == "darwin" else 1024),
        device_allocated_bytes=platform.memory_snapshot(target).allocated_bytes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=int, default=9)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--basis", choices=("x", "z"), default="z")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument(
        "--profile", action="store_true", help="Synchronize decode stages for timing"
    )
    parser.add_argument("--seed", type=int, default=19000)
    print(json.dumps(measure(**vars(parser.parse_args())), allow_nan=False))


if __name__ == "__main__":
    main()
