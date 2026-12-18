"""Measure one-shot incremental injection decoding on this host."""

from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from flagquantum.qec._surgery.decoding.probe import _Probe, _Program
from flagquantum.qec._surgery.decoding.stream import _Stream


def _measure(
    d: int,
    window: int,
    commit: int,
    noise: float,
    samples: int,
    warmup: int,
    seed: int,
    backend: str = "pymatching",
    packed: bool = False,
    stim_record: bool = False,
) -> dict:
    if packed and stim_record:
        raise ValueError("choose one input mode")
    grouped = packed or stim_record
    if grouped and backend != "native":
        raise ValueError("packed calibration requires native matching")
    program = _Program.gate("inject", d, noise)
    # Decision boundaries depend only on topology and detector counts.
    # Establish them with zero syndromes, without reading a future sample.
    stops = set()
    if grouped:
        planner = _Stream(program.graph, 1, window, commit, backend=backend)
        for i, fragment in enumerate(program.rounds, 1):
            if fragment.num_detectors:
                previous = planner.decisions
                planner.push(np.zeros((1, fragment.num_detectors), dtype=np.uint8))
                if planner.decisions > previous and i < len(program.rounds):
                    stops.add(i)
    runs = []
    boundaries = None
    for k in range(warmup + samples):
        probe = _Probe(program, 1, seed + k, window, commit, Counter())
        decoder = _Stream(
            program.graph, 1, window, commit, cache=program.cache, backend=backend
        )
        times = []
        ends = []
        elapsed = 0
        widths = []
        # Generate detector rows outside the timed section. Replay them through
        # a fresh stream and record actual prefix decisions, including stalls.
        for i, fragment in enumerate([*program.rounds, program.tail], 1):
            before = probe.sim.num_detectors
            probe.sim.do(fragment)
            after = probe.sim.num_detectors
            previous = decoder.decisions
            if grouped:
                if after > before:
                    widths.append(after - before)
                if widths and (i in stops or i == len(program.rounds) + 1):
                    packet = tuple(widths)
                    if stim_record:
                        start = perf_counter_ns()
                        decoder.push_stim(probe.sim, packet)
                    else:
                        bits = probe.sim.get_detector_flips(instance_index=0)[
                            after - sum(widths) :
                        ]
                        payload = np.packbits(bits, bitorder="little").tobytes()
                        start = perf_counter_ns()
                        decoder.push_packed(payload, packet)
                    elapsed += perf_counter_ns() - start
                    widths.clear()
            elif after > before:
                bits = np.stack(
                    [
                        probe.sim.get_detector_flips(detector_index=j)
                        for j in range(before, after)
                    ],
                    axis=1,
                ).astype(np.uint8)
                start = perf_counter_ns()
                decoder.push(bits)
                elapsed += perf_counter_ns() - start
            if decoder.decisions > previous and i < len(program.rounds):
                times.append(elapsed)
                ends.append(i)
                elapsed = 0
        start = perf_counter_ns()
        decoder.finish()
        elapsed += perf_counter_ns() - start
        ends.append(len(program.rounds))
        times.append(elapsed)
        if boundaries is not None and boundaries != ends:
            raise RuntimeError("inconsistent stream commit boundaries")
        boundaries = ends
        if k >= warmup:
            runs.append(times)
    return dict(
        ends=boundaries,
        service_ns=np.percentile(runs, 95, axis=0, method="higher")
        .astype(int)
        .tolist(),
        samples_ns=runs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=int, nargs="+", default=[3])
    parser.add_argument("--cycle-ns", type=int, required=True)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--window", type=int, default=9)
    parser.add_argument("--commit", type=int, default=3)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--backend", choices=("pymatching", "native"), default="pymatching"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stim-record",
        action="store_true",
        help="include Stim record export and direct native decoding",
    )
    mode.add_argument(
        "--packed",
        action="store_true",
        help="time prepacked packets at native decision boundaries",
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if (
        a.cycle_ns < 1
        or a.samples < 1
        or a.warmup < 0
        or not 0 <= a.noise < 0.01
        or not 1 <= a.commit < a.window
    ):
        parser.error("invalid calibration settings")
    if (a.packed or a.stim_record) and a.backend != "native":
        parser.error("--packed and --stim-record require --backend native")
    if a.output.exists():
        parser.error("use a new output path")
    profile = dict(
        format="surgery.decoder.v1",
        cycle_ns=a.cycle_ns,
        window=a.window,
        commit=a.commit,
        noise=a.noise,
        seed=a.seed,
        warmup=a.warmup,
        statistic="p95 higher",
        host=platform.machine(),
        backend=a.backend,
        packed=a.packed,
        stim_record=a.stim_record,
        python=platform.python_version(),
        pymatching=version("pymatching"),
        stim=version("stim"),
        distances={},
    )
    for d in sorted(set(a.distances)):
        row = _measure(
            d,
            a.window,
            a.commit,
            a.noise,
            a.samples,
            a.warmup,
            a.seed,
            a.backend,
            a.packed,
            a.stim_record,
        )
        profile["distances"][str(d)] = row
        print(d, row["ends"], row["service_ns"])
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(profile, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
