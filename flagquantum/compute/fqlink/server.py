"""A single producer with a bounded shared-memory request and response ring."""

from __future__ import annotations

import ctypes as ct
import math
import multiprocessing as mp
from collections.abc import Sequence
from contextlib import ExitStack
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

from flagquantum.compute import realtime as rt

from .native import build, worker


def _stop(process: BaseProcess, pipe: Connection) -> None:
    try:
        if process.is_alive():
            pipe.send(None)
    except OSError:
        pass
    process.join(2)
    if process.is_alive():
        process.kill()
        process.join()
    process.close()


class Server:
    """One simulated controller owns the ring; submit up to slot_count calls at once."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        slot_size: int = 256,
        slot_count: int = 16,
        timeout: float = 5.0,
    ) -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if (
            type(slot_size) is not int
            or type(slot_count) is not int
            or slot_size < rt.HEADER_SIZE
            or slot_count < 1
            or slot_size * slot_count > 64 * 1024**2
        ):
            raise ValueError("invalid ring geometry (limit 64 MiB per ring)")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self._device = device
        self._size = slot_size
        self._count = slot_count
        self._timeout = timeout
        self._lock = RLock()
        self._resources: ExitStack | None = None
        self._table: dict[str, int] = {}
        self._pipe: Connection
        self._rx: ct.Array[ct.c_ubyte]
        self._tx: ct.Array[ct.c_ubyte]

    @property
    def slot_size(self) -> int:
        return self._size

    def register(self, name: str, handler: str) -> None:
        """Assign a protocol name to a compiled handler, once per entry point."""
        with self._lock:
            if self._resources is not None:
                raise RuntimeError("registration is closed while running")
            if handler not in ("echo", "majority_vote"):
                raise ValueError("unknown native handler")
            identity = rt.function_id(name)
            if handler in self._table or identity in self._table.values():
                raise ValueError("duplicate handler or function id")
            self._table[handler] = identity

    def start(self) -> None:
        """Wait for device initialization before accepting a batch."""
        with self._lock, ExitStack() as stack:
            if self._resources is not None:
                raise RuntimeError("already running")
            directory = stack.enter_context(TemporaryDirectory())
            library = build(self._device, Path(directory))
            ctx = mp.get_context("spawn")
            size = self._size * self._count
            rx = ctx.RawArray(ct.c_ubyte, size)
            tx = ctx.RawArray(ct.c_ubyte, size)
            parent, child = ctx.Pipe()
            stack.callback(parent.close)
            stack.callback(child.close)
            mask = int("echo" in self._table) | (
                int("majority_vote" in self._table) << 1
            )
            entries = (
                self._table.get("echo", 0),
                self._table.get("majority_vote", 0),
                mask,
            )
            process = ctx.Process(
                target=worker,
                args=(
                    child,
                    library,
                    rx,
                    tx,
                    self._size,
                    self._count,
                    entries,
                ),
            )
            process.start()
            stack.callback(_stop, process, parent)
            child.close()
            if not parent.poll(30):
                raise TimeoutError("worker startup timed out")
            message = parent.recv()
            if message != "ready":
                raise RuntimeError(message)
            self._rx, self._tx = rx, tx
            self._pipe = parent
            self._first = 0
            self._resources = stack.pop_all()

    def exchange(self, frames: Sequence[bytes]) -> list[bytes]:
        """Exchange a bounded batch. Invalidate the session on a lost completion."""
        with self._lock:
            if self._resources is None:
                raise RuntimeError("server is stopped")
            n = len(frames)
            if not 0 < n <= self._count:
                raise ValueError("batch must fit the ring")
            offsets = [((self._first + i) % self._count) * self._size for i in range(n)]
            for offset, frame in zip(offsets, frames, strict=True):
                if not isinstance(frame, bytes) or len(frame) != self._size:
                    raise ValueError("expected a full bytes slot")
                ct.memmove(ct.addressof(self._rx) + offset, frame, self._size)
            try:
                self._pipe.send((self._first, n))
                if not self._pipe.poll(self._timeout):
                    raise TimeoutError("batch timed out; restart the server")
                status = self._pipe.recv()
                if status not in (0, -1):
                    raise RuntimeError("native device dispatch failed")
            except BaseException:
                # An interrupted wait leaves slot ownership unknown.
                self.close()
                raise
            if status == -1:
                raise rt.RealtimeProtocolError("malformed request batch")
            self._first = (self._first + n) % self._count
            return [
                ct.string_at(ct.addressof(self._tx) + offset, self._size)
                for offset in offsets
            ]

    def close(self) -> None:
        with self._lock:
            if self._resources is not None:
                self._resources.close()
                self._resources = None
                del self._rx, self._tx

    def __enter__(self) -> Server:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
