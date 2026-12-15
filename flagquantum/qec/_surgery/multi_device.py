"""Single-process batch parallelism for directed CUDA surgery replay."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerator import _tables, _TritonReplay

if TYPE_CHECKING:
    from flagquantum.qec._surgery.effect_lookup import _Lookup
    from flagquantum.qec._surgery.vm import _Row
    from flagquantum.qec.dem.graph import DecodingGraph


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
    if max(devices) >= torch.cuda.device_count():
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
            with torch.cuda.device(self.matcher.device):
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

    def summary(self) -> _Row:
        shards = [
            dict(
                device=str(lane.matcher.device),
                batches=lane.batches,
                records=lane.matcher.records,
                fallback_records=lane.matcher.fallback,
            )
            for lane in self.lanes
        ]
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
                memory="replicated matching tables on each device",
                communication="host-staged batches, host reduction of failure counts",
                scalability_claim_allowed=False,
                blockers=["single host", "replicated decoder", "host sampling"],
                shards=shards,
            ),
        )


@contextmanager
def _device_group(
    devices: tuple[int, ...] | None,
    graph: DecodingGraph | None,
    widths: tuple[int, ...],
    window: int,
    commit: int,
    retries: ThreadPoolExecutor | None,
    workers: int,
    pipeline: bool,
) -> Iterator[_DeviceGroup | None]:
    if devices is None:
        yield None
        return
    assert graph is not None and retries is not None

    @lru_cache(maxsize=1)
    def host_tables() -> tuple[NDArray[np.int32], NDArray[np.int32]]:
        return _tables(graph, widths, window, commit)

    with ExitStack() as stack:
        lanes = []
        for index in devices:
            with torch.cuda.device(index):
                matcher = _TritonReplay(
                    graph, widths, window, commit, host_tables=host_tables
                )
                torch.cuda.current_stream().synchronize()
            executor = stack.enter_context(
                ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix=f"surgery-cuda-{index}"
                )
            )
            lanes.append(_Worker(matcher, executor))
        host_tables.cache_clear()
        yield _DeviceGroup(lanes, retries, workers, pipeline)
