"""Persistent worker-process pool for deterministic binary-path trials."""

from __future__ import annotations

import os
import pickle
import select
import subprocess
import sys
from typing import IO

_Path = tuple[tuple[int, int], ...]
_HeapEntry = tuple[int, int, int, int]
_SerializedSearchState = tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[_HeapEntry, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
]
_WorkerPayload = tuple[
    tuple[int, ...],
    _SerializedSearchState,
    tuple[int, ...],
    bool,
    int,
    int,
]
_TrialRow = tuple[
    int,
    _Path,
    tuple[int, int, int],
    _Path,
    tuple[int, int, int],
]


class _WorkerPoolError(RuntimeError):
    pass


class _ExactReader:
    """Adapt an unbuffered pipe to pickle's exact-read contract."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            return self._stream.read()
        chunks = bytearray()
        while len(chunks) < size:
            chunk = self._stream.read(size - len(chunks))
            if not chunk:
                break
            chunks.extend(chunk)
        return bytes(chunks)

    def readline(self, size: int = -1) -> bytes:
        return self._stream.readline(size)


def _read_message(stream: IO[bytes]) -> object:
    return pickle.load(_ExactReader(stream))


class _WorkerPoolBase:
    """Small persistent pool of clean, dependency-free worker processes."""

    def __init__(self, workers: int, worker_script: str) -> None:
        self.processes: list[subprocess.Popen[bytes]] = []
        self._ready = False
        self._worker_ready = [False] * workers
        self._worker_generations = [-1] * workers
        self._generation = 0
        self._state_masks: tuple[int, ...] | None = None
        self._state: _SerializedSearchState | None = None
        self._state_blob: bytes | None = None
        self._state_send_count = 0
        self._run_send_count = 0
        try:
            command = [
                sys.executable,
                "-I",
                # Workers only use the standard library. Skipping site setup
                # removes interpreter startup work while preserving isolation.
                "-S",
                worker_script,
            ]
            for _ in range(workers):
                self.processes.append(
                    subprocess.Popen(
                        command,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                    )
                )
        except _WorkerPoolError:
            self.terminate()
            raise
        except (
            EOFError,
            OSError,
            ValueError,
            pickle.PickleError,
            subprocess.SubprocessError,
        ) as error:
            self.terminate()
            raise _WorkerPoolError("search worker failed handshake") from error
        except BaseException:
            self.terminate()
            raise

    def ready(self) -> None:
        """Finish worker handshakes after their imports had time to overlap."""
        try:
            while not all(self._worker_ready):
                pending = {
                    process.stdout.fileno(): index
                    for index, (process, is_ready) in enumerate(
                        zip(
                            self.processes,
                            self._worker_ready,
                            strict=True,
                        )
                    )
                    if not is_ready and process.stdout is not None
                }
                readable, _, _ = select.select(
                    tuple(pending),
                    (),
                    (),
                    None,
                )
                for descriptor in readable:
                    if os.read(descriptor, 1) != b"R":
                        raise _WorkerPoolError("search worker failed handshake")
                    self._worker_ready[pending[descriptor]] = True
        except _WorkerPoolError:
            raise
        except (
            EOFError,
            OSError,
            ValueError,
            pickle.PickleError,
            subprocess.SubprocessError,
        ) as error:
            raise _WorkerPoolError("search worker failed handshake") from error
        self._ready = True

    @staticmethod
    def _write_message(process: subprocess.Popen[bytes], blob: bytes) -> None:
        assert process.stdin is not None
        remaining = memoryview(blob)
        while remaining:
            written = process.stdin.write(remaining)
            if not written:
                raise _WorkerPoolError("search worker state write failed")
            remaining = remaining[written:]

    def map(
        self,
        payloads: tuple[_WorkerPayload, ...],
    ) -> list[_TrialRow]:
        if not payloads:
            return []
        masks, state = payloads[0][0], payloads[0][1]
        for payload in payloads[1:]:
            if payload[0] is not masks or not self._same_state(payload[1], state):
                raise _WorkerPoolError("search worker batch mixed state")

        # Round-robin flattening restores the caller's original seed order
        # while turning the fixed chunks into one worker-local work queue.
        width = max(len(payload[2]) for payload in payloads)
        jobs: list[tuple[int, bool, int, int]] = [
            (payload[2][offset], payload[3], payload[4], payload[5])
            for offset in range(width)
            for payload in payloads
            if offset < len(payload[2])
        ]
        if not jobs:
            return []

        send_state = self._state_masks is not masks or not self._same_state(
            state, self._state
        )
        if send_state:
            self._generation += 1
            self._state_send_count += 1
            cached_blob: bytes | None = pickle.dumps(
                ("state", self._generation, masks, state),
                protocol=5,
            )
        else:
            cached_blob = self._state_blob
        if cached_blob is None:
            raise _WorkerPoolError("search worker state cache is empty")
        state_blob = cached_blob
        generation = self._generation

        phases = [0] * len(self.processes)
        job_index = 0
        rows: list[_TrialRow] = []

        def dispatch(index: int) -> None:
            nonlocal job_index
            if job_index >= len(jobs) or not self._worker_ready[index] or phases[index]:
                return
            process = self.processes[index]
            assert process.stdin is not None and process.stdout is not None
            seed, refine, pool_size, threshold = jobs[job_index]
            run_blob = pickle.dumps(
                (
                    "run_one",
                    generation,
                    seed,
                    refine,
                    pool_size,
                    threshold,
                ),
                protocol=5,
            )
            if self._worker_generations[index] != generation:
                self._write_message(process, state_blob)
                phases[index] = 1
            else:
                phases[index] = 2
            self._write_message(process, run_blob)
            self._worker_generations[index] = generation
            job_index += 1

        try:
            for index in range(len(self.processes)):
                dispatch(index)
            while job_index < len(jobs) or any(phase != 0 for phase in phases):
                monitored = [
                    index
                    for index, phase in enumerate(phases)
                    if phase != 0
                    or (job_index < len(jobs) and not self._worker_ready[index])
                ]
                if not monitored:
                    raise _WorkerPoolError("search worker dispatch stalled")
                descriptors = [
                    self.processes[index].stdout.fileno()  # type: ignore[union-attr]
                    for index in monitored
                ]
                readable, _, _ = select.select(descriptors, (), (), None)
                by_descriptor = dict(zip(descriptors, monitored, strict=True))
                for descriptor in readable:
                    index = by_descriptor[descriptor]
                    process = self.processes[index]
                    assert process.stdout is not None
                    phase = phases[index]
                    if not self._worker_ready[index]:
                        if os.read(descriptor, 1) != b"R":
                            raise _WorkerPoolError("search worker failed handshake")
                        self._worker_ready[index] = True
                        dispatch(index)
                    elif phase == 1:
                        ack = _read_message(process.stdout)
                        if ack != ("ack", generation):
                            raise _WorkerPoolError(
                                f"search worker rejected state: {ack!r}"
                            )
                        phases[index] = 2
                    else:
                        result = _read_message(process.stdout)
                        if (
                            isinstance(result, tuple)
                            and result
                            and result[0] == "error"
                        ):
                            raise _WorkerPoolError(f"search worker failed: {result!r}")
                        if not isinstance(result, tuple) or len(result) != 5:
                            raise _WorkerPoolError(
                                f"search worker returned malformed row: {result!r}"
                            )
                        rows.append(result)
                        phases[index] = 0
                        dispatch(index)

            # A worker that died before announcing readiness is noticed
            # without waiting for a healthy worker that is merely starting.
            if any(
                not is_ready and process.poll() is not None
                for process, is_ready in zip(
                    self.processes,
                    self._worker_ready,
                    strict=True,
                )
            ):
                raise _WorkerPoolError("search worker died during startup")
            self._run_send_count += 1
            self._state_masks = masks
            self._state = state
            self._state_blob = state_blob
            self._ready = True
            return rows
        except _WorkerPoolError:
            raise
        except (
            BrokenPipeError,
            EOFError,
            OSError,
            ValueError,
            pickle.PickleError,
            subprocess.SubprocessError,
        ) as error:
            raise _WorkerPoolError("search worker communication failed") from error

    @staticmethod
    def _same_state(
        left: _SerializedSearchState,
        right: _SerializedSearchState | None,
    ) -> bool:
        return (
            right is not None
            and len(left) == len(right)
            and all(first is second for first, second in zip(left, right, strict=True))
        )

    def close(self) -> None:
        for process in self.processes:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
        for process in self.processes:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
        for process in self.processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.stdout is not None:
                process.stdout.close()

    def terminate(self) -> None:
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
        for process in self.processes:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdin is not None:
                process.stdin.close()
            if process.stdout is not None:
                process.stdout.close()

    def abandon_in_child(self) -> None:
        """Drop inherited pipe handles without stopping the parent's workers."""
        for process in self.processes:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
