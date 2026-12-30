"""Measure independent-shot matching throughput and single-shot host latency."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from unittest.mock import patch

try:
    import numpy as np
    import stim
except ModuleNotFoundError as error:
    raise SystemExit(
        "this development script requires the optional development dependencies"
    ) from error
import torch

from flagquantum.experimental.qec import SparseBlossomDecoder
from flagquantum.qec import DecodingGraph, DetectorErrorModel, PyMatchingDecoder
from flagquantum.simulation.stabilizer._embedded_sampler import _EmbeddedDetectorSampler


def _measure(
    distance: int, shots: int, threads: int, seed: int, reps: int
) -> dict[str, object]:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=0.003,
        before_measure_flip_probability=0.003,
        after_reset_flip_probability=0.003,
    )
    # Use decomposition only to build the matching graph. Draw the original
    # circuit so all components of a correlated fault fire together.
    dem = circuit.detector_error_model(decompose_errors=True).flattened()
    model = DetectorErrorModel.from_stim_text(
        str(dem), use_decomp_suggestions=True
    ).merge_duplicate_mechanisms()
    graph = DecodingGraph.from_detector_error_model(model)
    reference = PyMatchingDecoder.from_decoding_graph(graph)
    with patch.dict(os.environ, FQ_SPARSE_BLOSSOM_THREADS="1"):
        serial = SparseBlossomDecoder(graph)
    with patch.dict(os.environ, FQ_SPARSE_BLOSSOM_THREADS=str(threads)):
        parallel = SparseBlossomDecoder(graph)
    sampler = _EmbeddedDetectorSampler(
        str(circuit), seed, circuit.num_detectors, circuit.num_observables
    )
    methods = [
        ("pymatching_adapter", reference.decode_packed_batch),
        ("serial", serial.decode_packed_batch),
        ("parallel", parallel.decode_packed_batch),
    ]
    times: dict[str, list[float]] = {name: [] for name, _ in methods}
    times["pipeline"] = []
    failures = 0
    samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(reps + 4):
        start = time.perf_counter_ns()
        bits, logical = sampler.sample(shots)
        packed = torch.from_numpy(np.packbits(bits.numpy(), axis=1, bitorder="little"))
        predicted = parallel.decode_packed_batch(packed)
        errors = int((predicted != logical).sum().item())
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i >= 4:
            times["pipeline"].append(elapsed)
            failures += errors
            if len(samples) < 1024:
                samples.extend(
                    (packed[j : j + 1], predicted[j : j + 1])
                    for j in range(min(shots, 1024 - len(samples)))
                )
        for name, decode in methods:
            start = time.perf_counter_ns()
            actual = decode(packed)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if not torch.equal(actual, predicted):
                raise ValueError(f"{name} disagrees on batch {i}")
            if i >= 4:
                times[name].append(elapsed)
        methods = methods[1:] + methods[:1]

    latency = []
    for row, expected in samples:
        start = time.perf_counter_ns()
        actual = parallel.decode_packed_batch(row)
        latency.append((time.perf_counter_ns() - start) / 1000)
        if not torch.equal(actual, expected):
            raise ValueError("Single-shot prediction disagrees with batch")
    return dict(
        distance=distance,
        shots=shots,
        threads=threads,
        seed=seed,
        checked=(reps + 4) * shots,
        measured=reps * shots,
        failures=failures,
        median_ms={key: statistics.median(values) for key, values in times.items()},
        single_shot_us=dict(
            count=len(latency),
            p50=statistics.median(latency),
            p99=float(np.percentile(latency, 99)),
        ),
        raw_ms=times,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=int, nargs="+", default=[9, 11, 13, 15])
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    if args.reps < 1 or args.shots < 1 or not 1 <= args.threads <= 32:
        parser.error("Use positive shots and reps and 1 to 32 threads")
    torch.set_num_threads(1)
    with patch.dict(
        os.environ,
        FQ_STABILIZER_DEVICE="cpu",
        FQ_STABILIZER_DETECTORS="dem",
        FQ_STABILIZER_THREADS="1",
    ):
        for d in args.distances:
            print(
                json.dumps(_measure(d, args.shots, args.threads, args.seed, args.reps)),
                flush=True,
            )


if __name__ == "__main__":
    main()
