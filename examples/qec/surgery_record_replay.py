"""Compare copied and borrowed Stim detector records on identical live prefixes."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING

import numpy as np

from flagquantum.qec._surgery.decoding.probe import _Program
from flagquantum.qec._surgery.decoding.stream import _read_individual_rows, _Stream

if TYPE_CHECKING:
    import stim


def _copied(
    stream: _Stream,
    sim: stim.FlipSimulator,
    widths: tuple[int, ...],
    *,
    tuned: bool = False,
) -> int:
    """Replay the byte-copy path used before native record ingestion."""
    before = sim.num_detectors - sum(widths)
    by_detector = stream.shots > 1
    individual = (
        _read_individual_rows(sim.num_detectors, sum(widths), stream.shots)
        if tuned
        else before > 8 * sum(widths)
    )
    if individual:
        rows = [
            sim.get_detector_flips(detector_index=i, bit_packed=by_detector)
            for i in range(before, sim.num_detectors)
        ]
        if by_detector:
            data = b"".join(row.tobytes() for row in rows)
        else:
            data = np.packbits(np.asarray(rows), bitorder="little").tobytes()
    elif by_detector:
        data = sim.get_detector_flips(bit_packed=True)[before:].tobytes()
    else:
        bits = sim.get_detector_flips(instance_index=0)[before:]
        data = np.packbits(bits, bitorder="little").tobytes()
    stream.push_packed(data, widths, by_detector=by_detector)
    return int.from_bytes(data, "little").bit_count()


def _tuned(stream: _Stream, sim: stim.FlipSimulator, widths: tuple[int, ...]) -> int:
    return _copied(stream, sim, widths, tuned=True)


def _trial(program: _Program, shots: int, seed: int) -> list[int]:
    import stim

    sim = stim.FlipSimulator(batch_size=shots, seed=seed)
    streams = [
        _Stream(program.graph, shots, 9, 3, cache=program.cache, backend="native")
        for _ in range(3)
    ]
    elapsed = [0, 0, 0]
    pending = 0
    widths = []
    order = [(seed + i) % 3 for i in range(3)]
    push = (_copied, _tuned, _Stream.push_stim)
    for i, fragment in enumerate([*program.rounds, program.tail]):
        before = sim.num_detectors
        sim.do(fragment)
        if sim.num_detectors > before:
            widths.append(sim.num_detectors - before)
            pending += 1
        if not widths or (pending < 9 and i + 1 < len(program.rounds)):
            continue
        packet = tuple(widths)
        previous = streams[0].decisions
        fired = [0, 0, 0]
        for index in order:
            start = perf_counter_ns()
            fired[index] = push[index](streams[index], sim, packet)
            elapsed[index] += perf_counter_ns() - start
        if len(set(fired)) != 1 or len({s.start for s in streams}) != 1:
            raise RuntimeError("inconsistent prefix results")
        pending -= 3 * (streams[0].decisions - previous)
        widths.clear()
    frames = {}
    for index in order:
        start = perf_counter_ns()
        frames[index] = streams[index].finish()
        elapsed[index] += perf_counter_ns() - start
    np.testing.assert_array_equal(frames[0], frames[1])
    np.testing.assert_array_equal(frames[0], frames[2])
    return elapsed


def main() -> None:
    import stim

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 128])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0 or min(args.shots) < 1 or args.seed < 0:
        parser.error("invalid replay settings")
    if args.output.exists():
        parser.error("use a new output path")
    runs = []
    for d in args.distances:
        program = _Program.gate("inject", d, 0.001)
        for shots in args.shots:
            times = [
                _trial(program, shots, args.seed + k)
                for k in range(args.warmup + args.samples)
            ][args.warmup :]
            quantiles = np.percentile(times, [50, 95], axis=0, method="higher")
            print(
                d,
                shots,
                "previous / tuned copy / borrowed P50, P95 (us)",
                quantiles / 1000,
            )
            runs.append(dict(distance=d, shots=shots, samples_ns=times))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(
            dict(
                runs=runs,
                modes=["previous", "tuned_copy", "borrowed"],
                host=platform.machine(),
                python=platform.python_version(),
                stim=stim.__version__,
                numpy=np.__version__,
                warmup=args.warmup,
                seed=args.seed,
                noise=0.001,
                window=9,
                commit=3,
            ),
            out,
            indent=2,
        )


if __name__ == "__main__":
    main()
