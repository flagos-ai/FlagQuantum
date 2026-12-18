"""Single-host CUDA processes for directed surgery estimates."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import traceback
from multiprocessing.connection import Connection, wait
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, cast

from flagquantum.compute.local.pytorch import cuda_set_device, cuda_synchronize
from flagquantum.qec._surgery.accelerators.multi_device import (
    _process_rank,
    _Rank,
    _validate_devices,
)
from flagquantum.qec._surgery.estimation.strata import (
    _CudaTailError,
    estimate_surgery_stratified,
)

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess
    from multiprocessing.sharedctypes import Synchronized
    from types import TracebackType

    from flagquantum.qec._surgery._types import _Row


def _worker(
    pipe: Connection, device: int, index: int, width: int, counter: Synchronized[int]
) -> None:
    def claim(count: int) -> int:
        with counter.get_lock():
            index = counter.value
            if index < count:
                counter.value = index + 1
            return int(index)

    def reduce(key: tuple[int, ...], shots: int, hits: int) -> int:
        pipe.send(("reduce", (key, shots, hits)))
        return cast(int, pipe.recv())

    try:
        cuda_set_device(device)
        pipe.send(("ready", os.getpid()))
        while (request := pipe.recv()) is not None:
            dynamic = request["adaptive"] or request["target_width"] is not None
            rank = _Rank(index, width, reduce, claim if dynamic else None)
            token = _process_rank.set(rank)
            try:
                report = estimate_surgery_stratified(
                    **request, decoder_devices=(device,)
                )
                cuda_synchronize(device)
            except _CudaTailError as exc:
                pipe.send(("unreachable", str(exc)))
                continue
            finally:
                _process_rank.reset(token)
            pipe.send(("done", report))
    except EOFError:
        return
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def _merge(
    reports: list[_Row],
    devices: tuple[int, ...],
    workers: tuple[int, ...],
    *,
    dynamic: bool = False,
) -> _Row:
    shards = []
    for rank, report in enumerate(reports):
        (shard,) = report.pop("decoder_distribution")["shards"]
        if (
            shard["device"] != f"cuda:{devices[rank]}"
            or report.pop("sampling_records") != shard["sampling_records"]
            or report.pop("decoder_records") != shard["records"]
            or report.pop("decoder_fallback_records") != shard["fallback_records"]
            or report.pop("decoder_workers", 1) != workers[rank]
            or shard["records"] != shard["sampling_records"]
        ):
            raise RuntimeError(f"inconsistent counters on rank {rank}")
        shards.append(shard)
    result = reports[0]
    if any(r != result for r in reports[1:]):
        raise RuntimeError("surgery process reports disagree")
    records = sum(s["records"] for s in shards)
    if records != result["total_shots"] - 1:
        raise RuntimeError("incomplete directed sample coverage")
    if sum(workers) > 1:
        result["decoder_workers"] = sum(workers)
    result.update(
        decoder_records=records,
        sampling_records=records,
        decoder_fallback_records=sum(s["fallback_records"] for s in shards),
        decoder_distribution=dict(
            world_size=len(devices),
            local_world_size=len(devices),
            node_count=1,
            distribution_semantics="data_parallel_replicated",
            rank_ownership=(
                "one process per device, directed batches claimed on demand"
                if dynamic
                else "one process per device, directed batches in round-robin order"
            ),
            memory="replicated host plan, sampling and matching tables per rank",
            communication=(
                "shared batch cursor and host pipes for subgroup counts and reports"
                if dynamic
                else "host pipes for requests, subgroup failure counts and reports"
            ),
            scalability_claim_allowed=False,
            blockers=["single host", "replicated decoder", "host synchronization"],
            workers_per_rank=list(workers),
            shards=shards,
        ),
    )
    return result


class SurgeryProcessPool:
    """Run repeated directed estimates with one spawned process per CUDA device.

    Use as a context manager from an importable, main-guarded Python script.
    Calls are serialized. Worker errors and timeouts permanently close the pool.

    Args:
        devices: Ordered, distinct local CUDA indices.
        decoder_workers: Total CPU retry threads, defaulting to one per device.
            Each process receives between one and ten threads.
        timeout: Maximum seconds to wait for startup or a collective response.
    """

    def __init__(
        self,
        devices: tuple[int, ...],
        *,
        decoder_workers: int | None = None,
        timeout: float = 300.0,
    ) -> None:
        _validate_devices(devices)
        n = len(devices)
        total = n if decoder_workers is None else decoder_workers
        if type(total) is not int or not n <= total <= 10 * n:
            raise ValueError("decoder_workers must provide 1 to 10 threads per device")
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be finite and positive")
        self._devices = devices
        self._workers = tuple(total // n + int(i < total % n) for i in range(n))
        self._timeout = timeout
        self._lock = Lock()
        self._pipes: list[Connection] = []
        self._children: list[BaseProcess] = []
        self._closed = False

    def __enter__(self) -> SurgeryProcessPool:
        with self._lock:
            if self._closed or self._children:
                raise RuntimeError("surgery process pool cannot be reopened")
            ctx = mp.get_context("spawn")
            try:
                self._counter = ctx.Value("Q", 0)
                for i, device in enumerate(self._devices):
                    parent, child = ctx.Pipe()
                    self._pipes.append(parent)
                    proc = ctx.Process(
                        target=_worker,
                        args=(child, device, i, len(self._devices), self._counter),
                        daemon=True,
                    )
                    try:
                        proc.start()
                        self._children.append(proc)
                    finally:
                        child.close()
                self._receive("ready")
            except BaseException:
                self._shutdown(True)
                raise
        return self

    def _receive(self, expected: str | None = None) -> tuple[str, list[Any]]:
        pending = {pipe: i for i, pipe in enumerate(self._pipes)}
        values: list[Any] = [None] * len(pending)
        deadline = monotonic() + self._timeout
        while pending:
            ready = wait(list(pending), timeout=max(0.0, deadline - monotonic()))
            if not ready:
                raise TimeoutError(f"surgery ranks timed out: {list(pending.values())}")
            for pipe in cast(list[Connection], ready):
                i = pending.pop(pipe)
                try:
                    kind, value = pipe.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f"surgery rank {i} exited unexpectedly") from exc
                if kind == "error":
                    raise RuntimeError(
                        f"surgery rank {i} failed on cuda:{self._devices[i]}\n{value}"
                    )
                if expected is None:
                    expected = kind
                if kind != expected:
                    raise RuntimeError("surgery ranks reached different phases")
                values[i] = value
        assert expected is not None
        return expected, values

    def estimate(
        self,
        plan: _Row,
        *,
        expected: str,
        noise: float,
        shots_by_order: tuple[int, ...],
        batch_shots: int = 512,
        seed: int = 2026,
        confidence: float = 0.95,
        refine_four: bool | Literal["pair"] = False,
        bound_eight: bool = False,
        tilted: bool | Literal["multiscale"] = False,
        direct_six: bool = False,
        adaptive: bool = False,
        target_width: float | None = None,
        auto_extend: bool = False,
        sampling_kernel: Literal["torch", "triton"] = "torch",
        split_eight: bool = False,
        bound_four: bool = False,
        window: int = 9,
        commit: int = 3,
    ) -> _Row:
        """Estimate a directed budget through order four, five or six.

        Uses native matching, CUDA sampling, pipelined retries and the same
        batch-indexed streams as explicit devices in estimate_surgery_stratified.
        Set refine_four="pair" for paired anchor proposals, bound_eight=True
        for eight-edge correction proofs or tilted=True for staged odds tests.
        Set direct_six=True to sample only the unresolved sixth-order mass.
        Set adaptive=True for independent pilot allocation or target_width
        for sequential stopping. In both cases ranks claim batches on demand.
        The budget length selects the initial order. With target_width,
        auto_extend can raise the cutoff through six within the same budget.
        An unreachable sixth-order tail raises ValueError before sampling
        and leaves the pool available for a revised request.
        """
        if not isinstance(shots_by_order, tuple) or len(shots_by_order) not in (
            5,
            6,
            7,
        ):
            raise ValueError("shots_by_order must end at fourth, fifth or sixth order")
        if type(auto_extend) is not bool:
            raise ValueError("auto_extend must be boolean")
        if auto_extend and target_width is None:
            raise ValueError("auto_extend requires target_width")
        request = dict(
            plan=plan,
            expected=expected,
            noise=noise,
            shots_by_order=shots_by_order,
            direct_four=True,
            refine_four=refine_four,
            bound_eight=bound_eight,
            tilted=tilted,
            direct_six=direct_six,
            direct_five=len(shots_by_order) >= 6,
            split_eight=split_eight,
            bound_four=bound_four,
            batch_shots=batch_shots,
            seed=seed,
            confidence=confidence,
            adaptive=adaptive,
            target_width=target_width,
            auto_extend=auto_extend,
            matching_backend="native",
            decoder_device="cuda",
            decoder_pipeline=True,
            sampling_device="cuda",
            sampling_kernel=sampling_kernel,
            window=window,
            commit=commit,
        )
        dynamic = adaptive or target_width is not None
        with self._lock:
            if self._closed or not self._children:
                raise RuntimeError("use an open surgery process pool")
            try:
                for pipe, workers in zip(self._pipes, self._workers, strict=True):
                    pipe.send(dict(request, decoder_workers=workers))
                while True:
                    kind, values = self._receive()
                    if kind == "unreachable":
                        if any(message != values[0] for message in values):
                            raise RuntimeError("surgery ranks disagree on omitted tail")
                        break
                    if kind == "done":
                        return _merge(
                            values, self._devices, self._workers, dynamic=dynamic
                        )
                    if kind != "reduce" or any(v[:2] != values[0][:2] for v in values):
                        raise RuntimeError("surgery subgroup mismatch")
                    hits = sum(v[2] for v in values)
                    if not 0 <= hits <= values[0][1]:
                        raise RuntimeError("invalid subgroup failure count")
                    if dynamic:
                        # All lanes drained this subgroup and are waiting for hits.
                        count = (values[0][1] + batch_shots - 1) // batch_shots
                        if self._counter.value != count:
                            raise RuntimeError("incomplete adaptive batch coverage")
                        self._counter.value = 0
                    for pipe in self._pipes:
                        pipe.send(hits)
            except BaseException:
                self._shutdown(True)
                raise
            raise ValueError(values[0])

    def _shutdown(self, failed: bool) -> None:
        self._closed = True
        for pipe in self._pipes:
            if not failed:
                try:
                    pipe.send(None)
                except OSError:
                    pass
            pipe.close()
        for proc in self._children:
            if failed and proc.is_alive():
                proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join()
            proc.close()
        self._children.clear()
        self._pipes.clear()

    def close(self) -> None:
        """Wait for an active estimate and release worker processes and pipes."""
        with self._lock:
            self._shutdown(False)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
