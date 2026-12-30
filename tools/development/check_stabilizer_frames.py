"""Local CPU regression check for prepared, noisy surface-code detector batches."""

from __future__ import annotations

import argparse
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

from flagquantum.simulation.stabilizer._embedded_sampler import _EmbeddedDetectorSampler


def measure(distance: int, shots: int, rate: float, threads: int) -> float:
    """Return median embedded time divided by SDK time for the same workload."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=rate,
        before_measure_flip_probability=rate,
        after_reset_flip_probability=rate,
    )
    serial_frame = (
        threads == 1
        and os.getenv("FQ_STABILIZER_DEVICE", "cpu") in ("cpu", "auto")
        and os.getenv("FQ_STABILIZER_DETECTORS", "frame") == "frame"
    )
    sampler = _EmbeddedDetectorSampler(
        str(circuit), 71, circuit.num_detectors, circuit.num_observables
    )
    sdk = circuit.compile_detector_sampler(seed=71)
    times: list[list[float]] = [[], []]
    hits = [0, 0]
    for rep in range(9):
        results: dict[int, tuple[torch.Tensor, ...]] = {}
        for j in (0, 1) if rep % 2 else (1, 0):
            start = time.perf_counter_ns()
            pair = (
                sampler.sample(shots)
                if j == 0
                else sdk.sample(shots, separate_observables=True)
            )
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if rep >= 2:
                times[j].append(elapsed)
            results[j] = tuple(torch.as_tensor(t) for t in pair)
            hits[j] += int(results[j][0].count_nonzero())
        for actual, reference in zip(results[0], results[1], strict=True):
            if actual.shape != reference.shape or actual.dtype != reference.dtype:
                raise ValueError("Detector or observable format mismatch")
            if serial_frame and not torch.equal(actual, reference):
                raise ValueError(
                    "Serial streams differ. Check Stim version and SIMD width."
                )
    if abs(hits[0] - hits[1]) > 0.1 * hits[1]:
        raise ValueError(f"Detector hit counts differ by more than 10%: {hits}")
    embedded_ms, sdk_ms = map(statistics.median, times)
    print(distance, shots, rate, round(embedded_ms, 4), round(sdk_ms, 4), hits, times)
    return embedded_ms / sdk_ms


def main() -> None:
    """Run two warmups and seven alternating timed draws per implementation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-time-ratio",
        type=float,
        help="Maximum embedded / SDK median time per case",
    )
    args = parser.parse_args()
    if stim.__version__ != "1.16.0":
        parser.error("use Stim 1.16.0 with the same SIMD width as the embedded build")
    torch.set_num_threads(1)
    threads = int(os.getenv("FQ_STABILIZER_THREADS", "1"))
    ratios = [
        measure(distance, shots, rate, threads)
        for distance, shots in ((3, 65536), (5, 32768), (9, 16384))
        for rate in (0.0001, 0.003)
    ]
    if args.max_time_ratio is not None and max(ratios) > args.max_time_ratio:
        raise SystemExit(f"Worst embedded/SDK ratio {max(ratios):.3f} exceeds limit")


if __name__ == "__main__":
    main()
