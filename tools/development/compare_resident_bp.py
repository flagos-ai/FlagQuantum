"""Compare a CPU round trip and resident BP with the same CUDA decoder."""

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

from flagquantum.qec.dem import DetectorErrorModel
from flagquantum.qec.execution._resident_bp import CapturedCounts, ResidentBP


def staged(pipe: ResidentBP, shots: int) -> torch.Tensor:
    d, o, _ = pipe.engine.run(shots)
    device = pipe.engine.device
    d, o = d.to(device), o.to(device)
    counts = torch.zeros(3, dtype=torch.int64, device=device)
    for start in range(0, shots, pipe.rows):
        span = slice(start, start + pipe.rows)
        b = pipe._decode(d[span], o[span])
        counts += b.counts()
    return counts


def compare(
    d: int,
    rounds: int,
    shots: int,
    lookup: bool,
    fused: bool,
    iterations: int,
    osd: bool,
) -> None:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=0.003,
        before_measure_flip_probability=0.003,
        after_reset_flip_probability=0.003,
    )
    model = DetectorErrorModel.from_stim_text(
        str(circuit.detector_error_model().flattened())
    )
    start = time.perf_counter_ns()
    left, right, replay = [
        ResidentBP(
            model,
            seed=71,
            max_iterations=iterations,
            fuse_checks=fused,
            lookup=lookup,
            osd=osd,
            precision=torch.float64 if osd else torch.float32,
        )
        for _ in range(3)
    ]
    torch.cuda.synchronize()
    setup_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    graph = CapturedCounts.for_shots(replay, shots)
    torch.cuda.synchronize()
    capture_ms = (time.perf_counter_ns() - start) / 1e6
    times = [[], [], []]
    totals = [0, 0, 0]
    for i in range(16):
        results = [[], [], []]
        for j in (i % 3, (i + 1) % 3, (i + 2) % 3):
            start = time.perf_counter_ns()
            result = (
                staged(left, shots)
                if j == 0
                else right.counts(shots) if j == 1 else graph.counts(shots)
            )
            results[j] = result.tolist()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 4:
                times[j].append(elapsed)
        if not (results[0] == results[1] == results[2]) or sum(results[0]) != shots:
            raise ValueError(f"Inconsistent outcomes {results}")
        totals = [a + b for a, b in zip(totals, results[0], strict=True)]
    a, b, c = map(statistics.median, times)
    print(
        json.dumps(
            dict(
                d=d,
                rounds=rounds,
                shots=shots,
                lookup=lookup,
                fused=fused,
                osd=osd,
                rows=left.rows,
                graph_rows=graph.rows,
                iterations=iterations,
                three_setup_ms=setup_ms,
                capture_ms=capture_ms,
                graph_ms=c,
                graph_speedup=a / c,
                staged_ms=a,
                resident_ms=b,
                speedup=a / b,
                resident_shots_per_second=shots * 1000 / b,
                graph_shots_per_second=shots * 1000 / c,
                counts_16_draws=totals,
                raw_ms=times,
            )
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--osd", action="store_true")
    args = parser.parse_args()
    os.environ["FQ_STABILIZER_DEVICE"] = "cuda"
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(), torch.__version__, stim.__version__, flush=True)
    for d, rounds, n, lookup in [
        (3, 1, 65536, True),
        (3, 1, 65536, False),
        (3, 3, 1024, False),
        (5, 5, 256, False),
        (9, 9, 64, False),
    ]:
        compare(d, rounds, n, lookup, args.fused or args.osd, args.iterations, args.osd)


if __name__ == "__main__":
    main()
