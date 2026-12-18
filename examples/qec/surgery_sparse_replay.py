"""Measure already prepared dense, packed and coordinate inputs on fresh samples."""

from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from examples.qec.surgery_throughput import _inputs
from flagquantum.qec._surgery.decoding.probe import _Program
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache


def _measure(
    distance: int, shots: int, samples: int, warmup: int, seed: int, noise: float
) -> dict:
    program = _Program.gate("inject", distance, noise)
    modes = ["dense", "packed", "sparse"]
    # Do not give the next input mode the previous mode's cached answers.
    caches = {name: _WindowCache(program.graph) for name in modes}
    times: dict[str, list[int]] = {name: [] for name in modes}
    stats: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    for i in range(warmup + samples):
        rows = _inputs(program, shots, seed + i)
        packed = [
            (np.packbits(row.T, axis=1, bitorder="little").tobytes(), (row.shape[1],))
            for row in rows
        ]
        sparse = [
            (np.argwhere(row).astype(np.int64, copy=False), row.shape[1])
            for row in rows
        ]
        expected = None
        for name in modes:
            stream = _Stream(
                program.graph, shots, 9, 3, cache=caches[name], backend="native"
            )
            start = perf_counter_ns()
            if name == "dense":
                for row in rows:
                    stream.push(row)
            elif name == "packed":
                for data, widths in packed:
                    stream.push_packed(data, widths, by_detector=True)
            else:
                for events, width in sparse:
                    stream.push_sparse(events, width)
            out = stream.finish()
            elapsed = perf_counter_ns() - start
            if expected is None:
                expected = out
            else:
                np.testing.assert_array_equal(out, expected)
            if i >= warmup:
                times[name].append(elapsed)
                if name == "sparse":
                    stats.update(stream.matching_stats())
                    stats.update(stream.component_stats())
        if i >= warmup:
            sizes["dense"] += sum(row.nbytes for row in rows)
            sizes["packed"] += sum(len(data) for data, _ in packed)
            sizes["sparse"] += sum(events.nbytes for events, _ in sparse)
        modes.append(modes.pop(0))
    return dict(
        distance=distance, shots=shots, times_ns=times, stats=stats, input_bytes=sizes
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 128])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if (
        a.samples < 1
        or a.warmup < 0
        or min(a.shots) < 1
        or a.seed < 0
        or not 0 <= a.noise < 0.01
    ):
        parser.error("invalid replay settings")
    if a.output.exists():
        parser.error("use a new output path")
    runs = []
    for d in a.distances:
        for n in a.shots:
            row = _measure(d, n, a.samples, a.warmup, a.seed, a.noise)
            runs.append(row)
            print(d, n, "sparse counters", row["stats"])
            for mode, times in row["times_ns"].items():
                print(
                    mode,
                    "P50 / P95 us",
                    np.percentile(times, [50, 95], method="higher") / 1000,
                )
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(
            dict(
                host=platform.machine(),
                seed=a.seed,
                noise=a.noise,
                warmup=a.warmup,
                samples=a.samples,
                window=9,
                commit=3,
                runs=runs,
            ),
            out,
            indent=2,
        )


if __name__ == "__main__":
    main()
