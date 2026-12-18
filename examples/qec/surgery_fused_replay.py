"""Time frame simulation and window decoding together on paired injection probes."""

from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from flagquantum.qec._surgery.decoding.probe import _Probe, _Program


def _measure(distance: int, shots: int, samples: int, warmup: int, seed: int) -> dict:
    program = _Program.gate("inject", distance, 0.001)
    planner = _Probe(program, 1, seed, 9, 3, Counter())
    ends = []
    for end in range(1, len(program.rounds) + 1):
        previous = planner.decoder.decisions
        planner.advance(1, {})
        if planner.decoder.decisions != previous or end == len(program.rounds):
            ends.append(end)

    runs: dict[str, list[list[int]]] = {"native": [], "fused": []}
    for trial in range(warmup + samples):
        frames = {}
        traces = {}
        for name in ("native", "fused") if trial % 2 else ("fused", "native"):
            program.backend = name
            probe = _Probe(program, shots, seed + trial, 9, 3, Counter())
            trace = []
            times = []
            begin = 0
            for end in ends:
                start = perf_counter_ns()
                probe.advance(end - begin, {})
                if end == ends[-1]:
                    frames[name] = probe.finish()
                times.append(perf_counter_ns() - start)
                trace.append((probe.decoder.decisions, probe.counts.copy()))
                begin = end
            traces[name] = trace
            if trial >= warmup:
                runs[name].append(times)
        if traces["native"] != traces["fused"]:
            raise RuntimeError("different detector counts or decision boundaries")
        np.testing.assert_array_equal(frames["native"], frames["fused"])

    return dict(distance=distance, shots=shots, ends=ends, samples_ns=runs)


def main() -> None:
    import stim

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 128])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.samples < 1 or a.warmup < 0 or min(a.shots) < 1 or a.seed < 0:
        parser.error("invalid replay settings")
    if a.output.exists():
        parser.error("use a new output path")
    result = dict(
        scope="frame simulation and decoding",
        stim=stim.__version__,
        host=platform.machine(),
        python=platform.python_version(),
        window=9,
        commit=3,
        noise=0.001,
        seed=a.seed,
        warmup=a.warmup,
        runs=[],
    )
    for distance in a.distances:
        for shots in a.shots:
            row = _measure(distance, shots, a.samples, a.warmup, a.seed)
            result["runs"].append(row)
            for name, times in row["samples_ns"].items():
                quantiles = np.percentile(
                    np.sum(times, axis=1), [50, 95], method="higher"
                )
                print(distance, shots, name, "P50 / P95 us", quantiles / 1000)
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
