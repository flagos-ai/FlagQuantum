"""Paired CUDA graph timing and exact checks on large surface-code memories."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

try:
    import stim
except ModuleNotFoundError as error:
    raise SystemExit(
        "this development script requires the optional development dependencies"
    ) from error
import torch

from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.dem import DetectorErrorModel
from flagquantum.qec.execution._resident_bp import CapturedCounts, ResidentBP


def measure(
    distance: int,
    shots: int,
    iterations: int,
    seed: int,
    reps: int,
    legacy_dem: bool,
    budget_mib: int,
) -> None:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=0.003,
        before_measure_flip_probability=0.003,
        after_reset_flip_probability=0.003,
    )
    source = (
        DetectorErrorModel.from_stim_text(
            str(circuit.detector_error_model().flattened())
        )
        if legacy_dem
        else str(circuit)
    )
    pipes = [
        ResidentBP(
            source,
            seed=seed,
            max_iterations=iterations,
            fuse_checks=True,
            precision=torch.float64,
            osd=True,
            optimize=fast,
            budget_bytes=budget_mib * 1024**2,
        )
        for fast in (False, True)
    ]
    old, new = pipes
    if (
        new.plan._ordered_edges is None
        or old.plan.model_digest != new.plan.model_digest
    ):
        raise ValueError("Benchmark requires identical eligible models")
    graphs = [CapturedCounts.for_shots(p, shots) for p in pipes]
    samples = [[], []]
    totals = [0, 0, 0]
    for i in range(reps + 4):
        results = [[], []]
        for index in (i % 2, 1 - i % 2):
            start = time.perf_counter_ns()
            results[index] = graphs[index].counts(shots).tolist()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 4:
                samples[index].append(elapsed)
        if results[0] != results[1] or sum(results[0]) != shots:
            raise ValueError("Count mismatch")
        totals = [a + b for a, b in zip(totals, results[0], strict=True)]
    # Check the full posterior, even on converged rows where OSD is ignored.
    for (bits, obs), (other, truth) in zip(
        old.engine.device_batches(shots, old.rows),
        new.engine.device_batches(shots, new.rows),
        strict=True,
    ):
        if not torch.equal(bits, other) or not torch.equal(obs, truth):
            raise ValueError("Sampler mismatch")
        for a, b in zip(
            bp._run_chunk(old.plan, bits), bp._run_chunk(new.plan, bits), strict=True
        ):
            if not torch.equal(a, b):
                raise ValueError("BP changed a decision, iteration or posterior")
        left, right = old._predict(bits), new._predict(bits)
        if not all(torch.equal(a, b) for a, b in zip(left, right, strict=True)):
            raise ValueError("OSD prediction or validity mismatch")
    a, b = map(statistics.median, samples)
    print(
        json.dumps(
            dict(
                distance=distance,
                legacy_dem=legacy_dem,
                budget_mib=budget_mib,
                shots=shots,
                seed=seed,
                iterations=iterations,
                graph_rows=graphs[1].rows,
                widths=new.engine.widths[:2],
                mechanisms=new.plan._graph.num_mechanisms,
                baseline_ms=a,
                optimized_ms=b,
                speedup=a / b,
                counts_with_warmup=totals,
                raw_ms=samples,
            )
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", nargs="+", type=int, default=[9, 11, 13])
    parser.add_argument("--shots", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument(
        "--legacy-dem",
        action="store_true",
        help="Use the previous flat DEM input, subject to the 1 MiB limit",
    )
    parser.add_argument("--budget-mib", type=int, default=256)
    args = parser.parse_args()
    if min(args.shots, args.reps, args.iterations, args.budget_mib) < 1:
        parser.error("shots, repetitions, iterations and budget must be positive")
    os.environ["FQ_STABILIZER_DEVICE"] = "cuda"
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(), torch.__version__, stim.__version__, flush=True)
    for distance in args.distances:
        measure(
            distance,
            args.shots,
            args.iterations,
            71,
            args.reps,
            args.legacy_dem,
            args.budget_mib,
        )


if __name__ == "__main__":
    main()
