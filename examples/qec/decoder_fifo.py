"""Validate ordered CPU matching or four-slot CUDA BP against its batch path."""

from __future__ import annotations

import argparse
from collections import deque
from time import perf_counter_ns

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec.adapters._correlated import CorrelatedMatcher
from flagquantum.qec.adapters._matching_stream import MatchingStream
from flagquantum.qec.decoders._batch_bp import prepare_bp
from flagquantum.qec.decoders._cuda_pipeline import CudaPipeline, Ticket
from flagquantum.qec.dem import DetectorErrorModel


def cpu_fifo(dem: str, rows: NDArray[np.bool_]) -> None:
    expected = CorrelatedMatcher(dem).decode_batch(rows)
    stream = MatchingStream(dem)
    sent = received = 0
    arrivals = np.full(len(rows), perf_counter_ns(), dtype=np.int64)
    try:
        while received < len(rows):
            if sent < len(rows):
                sent += stream.submit(rows[sent:], arrivals[sent:])
                if sent == len(rows):
                    stream.finish()
            block = stream.read(timeout=10)
            if block is None or block.offset != received:
                raise RuntimeError("missing or out-of-order result")
            stop = received + len(block.predictions)
            np.testing.assert_array_equal(block.predictions, expected[received:stop])
            received = stop
    finally:
        stream.close()


def paced_minute(
    pipe: CudaPipeline, rows: torch.Tensor, expected: torch.Tensor
) -> None:
    """Measure from fixed due times, including backlogged rows and final drain."""
    count, period = 300_000, 200_000
    trace = np.full((count, 4), -1, dtype=np.int64)
    pending: deque[tuple[int, int, Ticket]] = deque()
    sent = done = 0
    origin = perf_counter_ns()
    while done < count:
        now = perf_counter_ns() - origin
        if min(count, now // period + 1) - done > 4096:
            raise RuntimeError(f"overload after {done} FIFO deliveries")
        if sent < count and sent * period <= now and len(pending) < 4:
            index = sent % len(rows)
            pending.append((sent, now, pipe.submit(rows[index : index + 1])))
            sent += 1
        elif pending and (len(pending) == 4 or sent == count or pending[0][2].ready()):
            key, start, ticket = pending.popleft()
            trace[done, 0] = key
            trace[done, 1] = start
            trace[done, 3] = ticket.result_bit()
            trace[done, 2] = perf_counter_ns() - origin
            done += 1
    ids = np.arange(count)
    np.testing.assert_array_equal(trace[:, 0], ids)
    np.testing.assert_array_equal(trace[:, 3], expected[:, 0].numpy()[ids % len(rows)])
    latency = trace[:, 2] - ids * period
    misses = int(np.sum(latency > 1_000_000))
    p50, p99, p999 = np.percentile(latency, [50, 99, 99.9], method="higher") / 1000
    print(
        f"{done} paced deliveries, {misses} over 1 ms, limit 30, passed={misses <= 30}"
    )
    print(f"Latency in us, median {p50:.3f}, P99 {p99:.3f}, P99.9 {p999:.3f}")


def cuda_fifo(dem: str, rows: torch.Tensor, paced: bool) -> None:
    plan = prepare_bp(
        DetectorErrorModel.from_stim_text(dem, use_decomp_suggestions=False),
        device="cuda",
        kernel="native",
        fuse_checks=True,
        max_iterations=8,
        osd_order="least_reliable_first",
        budget_bytes=512 << 20,
    )
    padding = -len(rows) % 32
    padded = torch.cat((rows, rows[:padding]))
    with CudaPipeline(plan, 32, depth=1) as reference:
        expected = torch.cat(
            [reference.submit(batch).result().predictions for batch in padded.split(32)]
        )[: len(rows)]
    queue: deque[Ticket] = deque()
    actual = []
    with CudaPipeline(
        plan, 1, depth=4, fused_single=True, panel_single=True, fast_order=True
    ) as pipe:
        for row in rows[:512].split(1):
            if len(queue) == 4:
                actual.append(queue.popleft().result_bit())
            queue.append(pipe.submit(row))
        while queue:
            actual.append(queue.popleft().result_bit())
        torch.testing.assert_close(torch.tensor(actual), expected[: len(actual), 0])
        if paced:
            paced_minute(pipe, rows, expected)


def main() -> None:
    import stim

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--paced", action="store_true", help="run a one-minute CUDA pilot"
    )
    args = parser.parse_args()
    if args.paced and not args.cuda:
        parser.error("--paced requires --cuda")
    torch.set_num_threads(1)
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=7,
        rounds=7,
        after_clifford_depolarization=0.005,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.005,
    )
    rows = np.ascontiguousarray(
        circuit.compile_detector_sampler(seed=780220).sample(
            shots=250000 if args.paced else 256
        )
    )
    dem = str(circuit.detector_error_model(decompose_errors=not args.cuda))
    if args.cuda:
        cuda_fifo(dem, torch.from_numpy(rows), args.paced)
    else:
        cpu_fifo(dem, rows)
    if not args.paced:
        print(f"{len(rows)} FIFO predictions matched the batch reference")


if __name__ == "__main__":
    main()
