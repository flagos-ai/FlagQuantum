"""Compare single-device decoder batches on one fixed set of memory records."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from flagquantum.compute.local import get_platform_runtime
from flagquantum.qec.adapters.stim import compile_stim_sampler
from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.execution.circuit_pauli import (
    CircuitPauli,
    CorrelatedDecoder,
    compile_pauli_memory,
)


def sweep(device: str, distance: int, shots: int, repeats: int) -> dict[str, Any]:
    if (
        distance not in (3, 5, 7, 9, 11)
        or shots % 256
        or not 256 <= shots <= 65536
        or not 2 <= repeats <= 10
    ):
        raise ValueError(
            "use 256 to 65536 shots in multiples of 256 and 2 to 10 repeats"
        )
    import stim

    target = torch.device(device)
    platform = get_platform_runtime(target.type)
    text, model, _ = compile_pauli_memory(
        RotatedSurfaceCode(distance), 3, "z", CircuitPauli()
    )
    with compile_stim_sampler(text, seed=27000) as sampler:
        data = sampler.sample(shots=shots)
    records = data.detectors
    labels = data.observables.flatten().bool()
    digest = hashlib.sha256(
        bytes(records.flatten().tolist()) + bytes(labels.tolist())
    ).hexdigest()
    sizes = (32, 128, 256)
    # Warm each shape with a disposable cache. Every timed trial starts empty.
    for size in sizes:
        decoder = CorrelatedDecoder(model, device=device, batch_size=size, native=True)
        decoder.decode(records[:size])
    reference = None
    trials = []
    for i in range(repeats):
        offset = i % len(sizes)
        for size in sizes[offset:] + sizes[:offset]:
            decoder = CorrelatedDecoder(
                model, device=device, batch_size=size, native=True
            )
            chunks = records.split(size)
            platform.synchronize(target)
            if target.type == "cuda":
                torch.cuda.reset_peak_memory_stats(target)
            started = time.time()
            start = time.perf_counter()
            prediction = torch.cat([decoder.decode(chunk) for chunk in chunks])
            platform.synchronize(target)
            elapsed = time.perf_counter() - start
            ended = time.time()
            if reference is None:
                reference = prediction
            elif not torch.equal(reference, prediction):
                raise ArithmeticError(
                    "prediction changed with batch size or repetition"
                )
            trials.append(
                dict(
                    batch_size=size,
                    repeat=i,
                    started=started,
                    ended=ended,
                    seconds=elapsed,
                    cache_hits=decoder.cache_hits,
                    cached_records=decoder.cached_records,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(target)
                    if target.type == "cuda"
                    else None,
                )
            )
    assert reference is not None
    rates = {
        str(size): shots
        / statistics.median(t["seconds"] for t in trials if t["batch_size"] == size)
        for size in sizes
    }
    return dict(
        distance=distance,
        rounds=3,
        basis="z",
        shots=shots,
        seed=27000,
        repeats=repeats,
        torch=str(torch.__version__),
        stim=stim.__version__,
        device=device,
        hardware=torch.cuda.get_device_name(target) if target.type == "cuda" else "cpu",
        native_enabled=decoder.native_enabled,
        world_size=1,
        local_world_size=1,
        node_count=1,
        rank_ownership="all shots on rank 0",
        communication="none",
        distribution_semantics="local",
        scalability_claim_allowed=False,
        blockers=["Single-device decode timing only"],
        circuit_sha256=hashlib.sha256(text.encode()).hexdigest(),
        input_sha256=digest,
        prediction_sha256=hashlib.sha256(bytes(reference.tolist())).hexdigest(),
        errors=int((labels != reference).sum()),
        trials=trials,
        shots_per_second=rates,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--distance", type=int, default=11)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = sweep(args.device, args.distance, args.shots, args.repeats)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
