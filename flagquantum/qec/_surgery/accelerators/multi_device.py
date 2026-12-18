"""Batch parallelism for directed CUDA surgery replay."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.compute.local.pytorch import (
    cuda_current_stream,
    cuda_device,
    cuda_device_count,
)
from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerators.matching import _tables, _TritonReplay

if TYPE_CHECKING:
    from flagquantum.qec._surgery._types import _Row
    from flagquantum.qec._surgery.accelerators.device_sampling import _DeviceSampler
    from flagquantum.qec._surgery.accelerators.effect_lookup import _Lookup
    from flagquantum.qec._surgery.decoding.probe import _Program
    from flagquantum.qec.dem.graph import DecodingGraph


@dataclass(frozen=True)
class _Rank:
    index: int
    width: int
    reduce: Callable[[tuple[int, ...], int, int], int]
    claim: Callable[[int], int] | None = None


# Set only around an estimate inside a spawned worker. Submission threads
# receive their local ranges directly and never touch the control pipe.
_process_rank: ContextVar[_Rank | None] = ContextVar("surgery_rank", default=None)


def _validate_devices(devices: tuple[int, ...]) -> None:
    if (
        not isinstance(devices, tuple)
        or not devices
        or any(type(i) is not int or i < 0 for i in devices)
        or len(set(devices)) != len(devices)
    ):
        raise ValueError(
            "decoder_devices must be a nonempty tuple of distinct nonnegative indices"
        )
    if max(devices) >= cuda_device_count():
        raise CapabilityError("decoder_devices includes an unavailable CUDA device")


class _Worker:
    """Each matcher has one submission thread and independent replay state."""

    def __init__(self, matcher: _TritonReplay, executor: ThreadPoolExecutor):
        self.matcher = matcher
        self.executor = executor
        self.batches = 0

    def submit(
        self,
        ids: NDArray[np.int64],
        lookup: _Lookup,
        baseline: int,
        retries: ThreadPoolExecutor,
        workers: int,
    ) -> Future[int]:
        def run() -> int:
            with cuda_device(self.matcher.device):
                packed = lookup(ids)
                assert isinstance(packed, np.ndarray)
                # The final X frame toggles on observable 1. Keep the
                # original batch boundaries for native singleton retries.
                finish = self.matcher.submit(
                    packed[:, :-1], pool=retries, workers=workers
                )
                predicted, _ = finish()
                actual = (packed[:, -1] >> 1) & 1
                return int(np.count_nonzero(actual ^ predicted[:, 1] ^ baseline))

        self.batches += 1
        return self.executor.submit(run)


class _DeviceGroup:
    def __init__(
        self,
        lanes: list[_Worker],
        retries: ThreadPoolExecutor,
        workers: int,
        pipeline: bool,
    ):
        self.lanes = lanes
        self.retries = retries
        self.workers = workers
        self.pipeline = pipeline
        self.cursor = 0
        self.rank = _process_rank.get()
        self.width = self.rank.width if self.rank is not None else len(lanes)

    def count(
        self, batches: Iterable[NDArray[np.int64]], lookup: _Lookup, baseline: int
    ) -> int:
        # Never split one sampled batch or change the caller's RNG stream.
        pending: deque[Future[int]] = deque()
        hits = 0
        limit = len(self.lanes) * (2 if self.pipeline else 1)
        for ids in batches:
            if len(pending) == limit:
                hits += pending.popleft().result()
            lane = self.lanes[self.cursor % len(self.lanes)]
            self.cursor += 1
            pending.append(
                lane.submit(ids, lookup, baseline, self.retries, self.workers)
            )
        return hits + sum(task.result() for task in pending)

    def submit_device(
        self,
        samplers: dict[torch.device, _DeviceSampler],
        shots: int,
        batch: int,
        seed: int,
        key: tuple[int, ...],
        baseline: int,
    ) -> Callable[[], int]:
        """Queue each strided range on its device and defer the group barrier."""

        def run(lane: _Worker, indices: Iterable[int]) -> int:
            matcher = lane.matcher
            sampler = samplers[matcher.device]
            pending = None
            hits = 0
            with cuda_device(matcher.device):
                for index in indices:
                    size = min(batch, shots - index * batch)
                    packed = sampler.draw_batch(size, seed, key, index)
                    finish = matcher.submit_count(
                        packed,
                        baseline,
                        pool=self.retries,
                        workers=self.workers,
                        defer=self.pipeline,
                    )
                    if pending is not None:
                        hits += pending()
                    if self.pipeline:
                        pending = finish
                    else:
                        hits += finish()
                if pending is not None:
                    hits += pending()
            return hits

        tasks = []
        width = self.width
        rank = self.rank
        count = (shots + batch - 1) // batch
        if rank is not None and rank.claim is not None:
            # Adaptive subgroups are drained before the next one starts.
            # Claim only when ready to submit, preserving the global RNG index.
            claim = rank.claim
            lane = self.lanes[0]

            def indices_for_rank() -> Iterator[int]:
                while (index := claim(count)) < count:
                    lane.batches += 1
                    yield index

            task = lane.executor.submit(run, lane, indices_for_rank())
            return lambda: rank.reduce(key, shots, task.result())

        for first in range(min(width, count)):
            owner = (self.cursor + first) % width
            if rank is not None and owner != rank.index:
                continue
            lane = self.lanes[owner if rank is None else 0]
            indices = range(first, count, width)
            lane.batches += len(indices)
            tasks.append(lane.executor.submit(run, lane, indices))
        self.cursor += count

        def collect() -> int:
            hits = sum(task.result() for task in tasks)
            # Even idle ranks participate in every subgroup reduction.
            return rank.reduce(key, shots, hits) if rank is not None else hits

        return collect

    def summary(
        self, samplers: dict[torch.device, _DeviceSampler] | None = None
    ) -> _Row:
        shards = [
            dict(
                device=str(lane.matcher.device),
                batches=lane.batches,
                records=lane.matcher.records,
                fallback_records=lane.matcher.fallback,
            )
            for lane in self.lanes
        ]
        if samplers:
            for shard, lane in zip(shards, self.lanes, strict=True):
                shard["sampling_records"] = samplers[lane.matcher.device].records
        return dict(
            decoder_device="cuda",
            decoder_pipeline=self.pipeline,
            decoder_records=sum(lane.matcher.records for lane in self.lanes),
            decoder_fallback_records=sum(lane.matcher.fallback for lane in self.lanes),
            decoder_distribution=dict(
                world_size=1,
                local_world_size=1,
                node_count=1,
                distribution_semantics="data_parallel_replicated",
                rank_ownership="single process, disjoint directed batches in round-robin order",
                memory=(
                    "replicated sampling and matching tables on each device"
                    if samplers
                    else "replicated matching tables on each device"
                ),
                communication=(
                    "device-local batches, host summaries and native retries"
                    if samplers
                    else "host-staged batches, host reduction of failure counts"
                ),
                scalability_claim_allowed=False,
                blockers=[
                    "single host",
                    "replicated decoder",
                    "host synchronization" if samplers else "host sampling",
                ],
                shards=shards,
            ),
        )


@contextmanager
def _device_group(
    devices: tuple[int, ...] | None,
    graph: DecodingGraph | None,
    program: _Program | None,
    window: int,
    commit: int,
    retries: ThreadPoolExecutor | None,
    workers: int,
    pipeline: bool,
) -> Iterator[_DeviceGroup | None]:
    if devices is None:
        yield None
        return
    assert graph is not None and retries is not None and program is not None
    widths = program.detector_widths
    # All lanes replay the same compiled program. Fork once per estimate so
    # each CPU thread can reuse its own native matcher across device queues.
    retry_cache = program.cache.fork(None)

    @lru_cache(maxsize=1)
    def host_tables() -> tuple[NDArray[np.int32], NDArray[np.int32]]:
        return _tables(graph, widths, window, commit)

    with ExitStack() as stack:
        lanes = []
        for index in devices:
            with cuda_device(index):
                matcher = _TritonReplay(
                    graph,
                    widths,
                    window,
                    commit,
                    host_tables=host_tables,
                    retry_cache=retry_cache,
                )
                cuda_current_stream().synchronize()
            executor = stack.enter_context(
                ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix=f"surgery-cuda-{index}"
                )
            )
            lanes.append(_Worker(matcher, executor))
        host_tables.cache_clear()
        yield _DeviceGroup(lanes, retries, workers, pipeline)
