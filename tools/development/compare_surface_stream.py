"""Replay packed rounds from one rotating Z memory at a time on a host clock."""

from __future__ import annotations

import argparse
import json
from time import perf_counter_ns

try:
    import numpy as np
    import pymatching
    import stim
except ModuleNotFoundError as error:
    raise SystemExit(
        "this development script requires the optional development dependencies"
    ) from error

from flagquantum.qec.decoders import _sparse_blossom as native

_Packet = tuple[bytes, tuple[int, ...]]


def _packets(bits: np.ndarray, widths: tuple[int, ...], stride: int) -> list[_Packet]:
    # The initial and terminal half-rounds can end inside a byte. Include
    # terminal data readout with the last extraction packet.
    result = []
    cursor = 0
    for start in range(0, len(widths) - 1, stride):
        stop = start + stride
        packet = widths[start : None if stop == len(widths) - 1 else stop]
        end = cursor + sum(packet)
        result.append(
            (np.packbits(bits[cursor:end], bitorder="little").tobytes(), packet)
        )
        cursor = end
    if cursor != len(bits):
        raise ValueError("Detector schedule does not cover the trajectory")
    return result


def _replay(
    graph: object,
    packets: list[_Packet],
    stride: int,
    lookahead: int,
    period_ns: int,
) -> tuple[int, int, int, int]:
    state = native.create_stream(graph, 1, stride + lookahead, stride, -1)
    clock = perf_counter_ns
    start = clock()
    due = start
    max_lag = 0
    for data, widths in packets:
        if period_ns:
            due += period_ns * stride
            now = clock()
            while now < due:
                now = clock()
            max_lag = max(max_lag, now - due)
        result = native.push_packet(state, data, widths, False)
        if result[5]:
            raise RuntimeError("A decoder window was built during replay")
    result = native.advance_stream(state)
    end = clock()
    if result[5] or len(result[-1]) != 1:
        raise RuntimeError("Expected one logical bit from a prepared graph")
    return result[-1][0], end - start, end - due, max_lag


def measure(
    d: int, blocks: int, trajectories: int, noise: float, seed: int, lookahead: int
) -> dict[str, object]:
    rounds = d * blocks
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=noise,
        before_measure_flip_probability=noise,
        after_reset_flip_probability=noise,
    )
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    n = circuit.num_detectors
    edges = tuple(
        (
            *sorted((a, n if b is None else b)),
            attrs["weight"],
            tuple(attrs["fault_ids"]),
        )
        for a, b, attrs in matching.edges()
    )
    graph = native.create_graph(n, 1, edges, 3 * len(edges))
    del edges
    width = d * d - 1
    widths = (width // 2,) + (width,) * (rounds - 1) + (width // 2,)
    initial = native.create_stream(graph, 1, d + lookahead, d, -1)
    native.prewarm_stream(initial, widths)
    sampler = circuit.compile_detector_sampler(seed=seed)
    times: list[int] = []
    feedback: list[int] = []
    delay: list[int] = []
    wrong = reference_wrong = disagreements = 0
    for i in range(trajectories + 4):
        bits, obs = sampler.sample(1, separate_observables=True)
        expected = int(matching.decode(bits[0])[0])
        packets = _packets(bits[0], widths, d)
        # Replay the same trajectory twice. Never reuse cached corrections
        # from the other pass, and alternate which pass goes first.
        runs = {}
        for period in (0, 1000) if i % 2 else (1000, 0):
            native.clear_corrections(graph)
            runs[period] = _replay(graph, packets, d, lookahead, period)
        prediction, elapsed, _, _ = runs[0]
        paced, _, latency, lag = runs[1000]
        if prediction != paced:
            raise ValueError("Paced and unpaced predictions differ")
        if i < 4:
            continue
        times.append(elapsed)
        feedback.append(latency)
        delay.append(lag)
        wrong += int(prediction != obs[0, 0])
        reference_wrong += int(expected != obs[0, 0])
        disagreements += int(prediction != expected)
    return dict(
        distance=d,
        rounds=rounds,
        commit=d,
        lookahead=lookahead,
        seed=seed,
        noise=noise,
        trajectories=trajectories,
        mean_us_per_round=sum(times) / (1000 * trajectories * rounds),
        feedback_p50_us=float(np.median(feedback)) / 1000,
        feedback_p99_us=float(np.percentile(feedback, 99)) / 1000,
        peak_packet_lag_us=max(delay) / 1000,
        trajectories_late_one_packet=sum(x >= 1000 * d for x in delay),
        failures=wrong,
        full_graph_failures=reference_wrong,
        disagreements=disagreements,
        service_ns=times,
        feedback_ns=feedback,
        max_packet_lag_ns=delay,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distances", type=int, nargs="+", default=[5, 7, 9, 11, 13, 15]
    )
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--trajectories", type=int, default=128)
    parser.add_argument("--noise", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--lookahead", type=int)
    args = parser.parse_args()
    if not 2 <= args.blocks <= 62 or args.trajectories < 1 or not 0 < args.noise < 0.5:
        parser.error("Use 2–62 blocks, positive trajectories and noise in (0, 0.5)")
    for d in args.distances:
        ahead = d if args.lookahead is None else args.lookahead
        if d < 3 or d % 2 == 0 or not 1 <= ahead <= d:
            parser.error("Use odd distances >=3 and 1 to d lookahead rounds")
        print(
            json.dumps(
                measure(d, args.blocks, args.trajectories, args.noise, args.seed, ahead)
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
