"""Time identical pre-sampled injection streams on real CPU worker threads."""

from __future__ import annotations

import argparse
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, get_ident
from time import perf_counter_ns, thread_time_ns

import numpy as np

from flagquantum.qec._surgery.decoding.probe import _Program
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache


def _inputs(program: _Program, shots: int, seed: int) -> list[np.ndarray]:
    import stim

    sim = stim.FlipSimulator(batch_size=shots, seed=seed)
    data = []
    for fragment in [*program.rounds, program.tail]:
        before = sim.num_detectors
        sim.do(fragment)
        if before < sim.num_detectors:
            bits = np.stack(
                [
                    sim.get_detector_flips(detector_index=i)
                    for i in range(before, sim.num_detectors)
                ],
                axis=1,
            ).astype(np.uint8)
            bits.flags.writeable = False
            data.append(bits)
    return data


def _decode(cache: _WindowCache, inputs: list[np.ndarray], backend: str) -> np.ndarray:
    stream = _Stream(cache.graph, len(inputs[0]), 9, 3, cache=cache, backend=backend)
    for row in inputs:
        stream.push(row)
    return stream.finish()


def _bench(
    cache: _WindowCache,
    data: list[np.ndarray],
    backend: str,
    workers: int,
    repeats: int,
    expected: np.ndarray,
) -> dict:
    barrier = Barrier(workers, timeout=120)

    def worker(i: int) -> tuple[int, int, int, int, int, int]:
        try:
            prediction = _decode(cache, data, backend)
            np.testing.assert_array_equal(prediction, expected)
        except BaseException:
            barrier.abort()
            raise
        barrier.wait()
        state = cache.local
        builds, hits = state.builds, state.hits
        cpu = thread_time_ns()
        start = perf_counter_ns()
        for _ in range(i, repeats, workers):
            prediction = _decode(cache, data, backend)
        end = perf_counter_ns()
        cpu = thread_time_ns() - cpu
        np.testing.assert_array_equal(prediction, expected)
        return get_ident(), start, end, cpu, state.builds - builds, state.hits - hits

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(worker, range(workers)))
    ids, starts, ends, cpu, builds, hits = zip(*rows, strict=True)
    assert len(set(ids)) == workers
    wall = max(ends) - min(starts)
    return dict(
        threads=workers,
        wall_ns=wall,
        thread_cpu_ns=sum(cpu),
        cpu_over_wall=sum(cpu) / wall,
        builds=sum(builds),
        hits=sum(hits),
        shots_per_second=len(expected) * repeats * 1e9 / wall,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--backend", choices=["pymatching", "native"], default="native")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if (
        min(a.workers) < 1
        or max(a.workers) > a.repeats
        or min(a.batch, a.trials) < 1
        or a.output.exists()
    ):
        parser.error("require positive sizes, repeats >= workers and a new output path")
    program = _Program.gate("inject", a.distance, 0.001)
    data = _inputs(program, a.batch, 2026)
    cold = _WindowCache(program.graph, edge_budget=0)
    expected = _decode(cold, data, "pymatching")
    cache = program.cache
    runs = []
    for trial in range(a.trials):
        for workers in a.workers if trial % 2 == 0 else reversed(a.workers):
            runs.append(_bench(cache, data, a.backend, workers, a.repeats, expected))
    result = dict(
        backend=a.backend,
        distance=a.distance,
        batch=a.batch,
        repeats=a.repeats,
        trials=a.trials,
        host=platform.machine(),
        seed=2026,
        noise=0.001,
        window=9,
        commit=3,
        runs=runs,
    )
    for n in a.workers:
        rows = [r for r in runs if r["threads"] == n]
        print(
            n,
            round(np.median([r["shots_per_second"] for r in rows])),
            round(np.median([r["cpu_over_wall"] for r in rows]), 2),
        )
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
