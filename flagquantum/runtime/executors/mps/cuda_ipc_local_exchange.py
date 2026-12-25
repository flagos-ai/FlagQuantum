"""Lifecycle wrapper for ordered same-host CUDA IPC MPS links."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import torch

from flagquantum.compute.local.pytorch import CUDAStream

from .cuda_ipc_contract import (
    CudaIpcCleanupError,
    CudaIpcExchangeError,
    CudaIpcRuntimeError,
)
from .cuda_ipc_exchange import CudaIpcExchangeStats
from .cuda_ipc_p2p import CudaIpcMPSTensorTransport
from .cuda_ipc_tensor import CudaIpcTensorExchangeStats
from .p2p_transport import TORCH_DISTRIBUTED_P2P, MPSTensorTransport


class CudaIpcTensorLink(Protocol):
    """Lifecycle and ordered tensor surface required from one peer link."""

    def send(
        self,
        tensor: torch.Tensor,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Send one ordered tensor."""

    def receive(
        self,
        *,
        device: torch.device | str,
        timeout_seconds: float | None = None,
    ) -> torch.Tensor:
        """Receive one ordered tensor onto ``device``."""

    def drain(self) -> None:
        """Drain the current forward scope while retaining the link."""

    def finish(self) -> None:
        """Terminate the link after its final forward scope."""

    def close(self) -> None:
        """Release link resources."""

    def stats(self) -> CudaIpcTensorExchangeStats:
        """Return logical tensor counters for this link."""

    def exchange_stats(self) -> CudaIpcExchangeStats:
        """Return physical protocol and CUDA timing counters for this link."""


@dataclass(frozen=True)
class CudaIpcLocalExchangeStats:
    """Route lifecycle and per-peer tensor statistics."""

    peers: tuple[int, ...]
    state: str
    drain_count: int
    links: tuple[tuple[int, CudaIpcTensorExchangeStats], ...]


class CudaIpcLocalExchange:
    """Own reusable same-host links and expose the production MPS transport.

    The wrapper keeps route lifecycle and aggregate statistics separate from
    :class:`CudaIpcMPSTensorTransport`, which handles per-message routing and
    fallback accounting. Call :meth:`drain` after each forward scope, then
    :meth:`finish` and :meth:`close` at session shutdown.
    """

    def __init__(
        self,
        ipc_links: Mapping[int, CudaIpcTensorLink],
        *,
        timeout_seconds: float = 60.0,
        receive_stream: CUDAStream | None = None,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
        if not isinstance(ipc_links, Mapping):
            raise TypeError("ipc_links must be a mapping from peer rank to link")
        if not ipc_links:
            raise ValueError("at least one same-host CUDA IPC peer link is required")

        checked: dict[int, CudaIpcTensorLink] = {}
        for peer, link in ipc_links.items():
            if isinstance(peer, bool) or not isinstance(peer, int) or peer < 0:
                raise ValueError("CUDA IPC peer ranks must be non-negative integers")
            for method in (
                "send",
                "receive",
                "drain",
                "finish",
                "close",
                "stats",
                "exchange_stats",
            ):
                if not callable(getattr(link, method, None)):
                    raise TypeError(
                        f"CUDA IPC link for rank {peer} must define {method}"
                    )
            checked[peer] = link

        self._links = checked
        self._peers = frozenset(checked)
        self._timeout_seconds = float(timeout_seconds)
        self._receive_stream = receive_stream
        self._state = "open"
        self._drain_count = 0
        self._transport: CudaIpcMPSTensorTransport | None = None
        self._transport_fallback: MPSTensorTransport | None = None
        self._cleanup_error: CudaIpcCleanupError | None = None

    @property
    def ipc_peer_ranks(self) -> tuple[int, ...]:
        """Global ranks routed through CUDA IPC by this provider."""
        return tuple(sorted(self._peers))

    @property
    def receive_stream(self) -> CUDAStream | None:
        """Optional side stream used by the underlying CUDA exchanges."""
        return self._receive_stream

    def stats(self) -> CudaIpcLocalExchangeStats:
        """Return a consistent route snapshot and each link's tensor counters."""
        return CudaIpcLocalExchangeStats(
            peers=self.ipc_peer_ranks,
            state=self._state,
            drain_count=self._drain_count,
            links=tuple(
                (peer, self._links[peer].stats()) for peer in sorted(self._links)
            ),
        )

    def exchange_stats(self) -> dict[int, CudaIpcExchangeStats]:
        """Return physical protocol and CUDA timing counters for every link."""
        return {
            peer: self._links[peer].exchange_stats() for peer in sorted(self._links)
        }

    def stream_signals_enabled(self) -> dict[int, bool]:
        """Report which peer links negotiated CUDA stream memory signals."""
        return {
            peer: bool(getattr(self._links[peer], "stream_signals_enabled", False))
            for peer in sorted(self._links)
        }

    def transport(
        self,
        fallback_transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
    ) -> MPSTensorTransport:
        """Return the ordered MPS transport for this session.

        Peers in this route use CUDA IPC. Every other peer delegates to
        ``fallback_transport``, which preserves cross-host NCCL execution in a
        mixed single-node or multi-node job.
        """
        self._require_open("construct a transport")
        if (
            self._transport is None
            or self._transport_fallback is not fallback_transport
        ):
            self._transport = CudaIpcMPSTensorTransport(
                self._links,
                fallback_transport=fallback_transport,
                timeout_seconds=self._timeout_seconds,
            )
            self._transport_fallback = fallback_transport
        return self._transport

    def drain(self) -> None:
        """Finish every queued transfer while retaining live links."""
        self._require_open("drain")
        self._drain_count += 1
        errors: list[Exception] = []
        for peer in sorted(self._links):
            try:
                self._links[peer].drain()
            except Exception as exc:
                errors.append(_with_peer(exc, peer, "drain"))
        if errors:
            self._state = "failed"
            _raise_combined(errors, "CUDA IPC local exchange drain")

    def finish(self) -> None:
        """Publish terminal link shutdown after every forward scope is done."""
        if self._state == "closed":
            raise CudaIpcExchangeError("cannot finish CUDA IPC exchange after close")
        if self._state == "failed":
            raise CudaIpcExchangeError(
                "cannot finish CUDA IPC exchange after fail-closed error"
            )
        if self._state == "finished":
            return

        errors: list[Exception] = []
        for peer in sorted(self._links):
            try:
                self._links[peer].finish()
            except Exception as exc:
                errors.append(_with_peer(exc, peer, "finish"))
        if errors:
            self._state = "failed"
            _raise_combined(errors, "CUDA IPC local exchange finish")
        self._state = "finished"

    def close(self) -> None:
        """Release every link, preserving all cleanup failures."""
        if self._state == "closed":
            if self._cleanup_error is not None:
                raise self._cleanup_error
            return

        failures: list[str] = []
        for peer in sorted(self._links):
            try:
                self._links[peer].close()
            except Exception as exc:
                failures.append(f"peer={peer}: {type(exc).__name__}: {exc}")
        self._state = "closed"
        if failures:
            self._cleanup_error = CudaIpcCleanupError(failures)
            raise self._cleanup_error

    def __enter__(self) -> CudaIpcLocalExchange:
        self._require_open("enter context")
        return self

    def __exit__(
        self,
        exc_type: object,
        exc: BaseException | None,
        tb: object,
    ) -> Literal[False]:
        del exc_type, tb
        finish_error: Exception | None = None
        if exc is None:
            try:
                self.finish()
            except Exception as error:
                finish_error = error

        close_error: Exception | None = None
        try:
            self.close()
        except Exception as error:
            close_error = error

        if exc is not None:
            if close_error is not None:
                _add_note(exc, f"CUDA IPC route cleanup also failed: {close_error}")
            return False
        if finish_error is not None and close_error is not None:
            _add_note(
                finish_error,
                f"CUDA IPC route cleanup also failed: {close_error}",
            )
        if finish_error is not None:
            raise finish_error
        if close_error is not None:
            raise close_error
        return False

    def _require_open(self, action: str) -> None:
        if self._state == "closed":
            raise CudaIpcExchangeError(f"cannot {action} after close")
        if self._state == "failed":
            raise CudaIpcExchangeError(
                f"cannot {action} CUDA IPC exchange after fail-closed error"
            )
        if self._state == "finished":
            raise CudaIpcExchangeError(f"cannot {action} after finish")


def _with_peer(error: Exception, peer: int, operation: str) -> Exception:
    if isinstance(error, CudaIpcExchangeError):
        _add_note(error, f"CUDA IPC peer={peer} failed while attempting {operation}")
        return error
    return CudaIpcRuntimeError(
        f"CUDA IPC peer={peer} {operation} failed: {type(error).__name__}: {error}"
    )


def _raise_combined(errors: list[Exception], operation: str) -> None:
    primary = errors[0]
    for index, error in enumerate(errors[1:], start=1):
        _add_note(
            primary,
            f"{operation} failure {index}: {type(error).__name__}: {error}",
        )
    raise primary


def _add_note(error: BaseException, note: str) -> None:
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(note)


__all__ = (
    "CudaIpcLocalExchange",
    "CudaIpcLocalExchangeStats",
    "CudaIpcTensorLink",
)
