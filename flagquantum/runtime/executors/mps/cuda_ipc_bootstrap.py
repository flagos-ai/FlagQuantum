"""Discover same-host CUDA IPC peers and construct reusable exchange links."""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias

import torch
import torch.distributed as dist

from flagquantum.compute.local.pytorch import (
    CUDAStream,
    cuda_create_stream,
    cuda_current_device,
    cuda_device_context,
    cuda_device_count,
    cuda_device_properties,
    cuda_is_available,
)

from .cuda_ipc_contract import (
    CudaIpcCleanupError,
    CudaIpcDevice,
    CudaIpcExchangeError,
    CudaIpcSupportError,
)
from .cuda_ipc_control import CudaIpcSocketControlPlane
from .cuda_ipc_cuda import CudaIpcCudaRuntime
from .cuda_ipc_exchange import CudaIpcExchange, CudaIpcExchangeStats
from .cuda_ipc_local_exchange import (
    CudaIpcLocalExchange,
    CudaIpcLocalExchangeStats,
    CudaIpcTensorLink,
)
from .cuda_ipc_tensor import CudaIpcTensorTransport
from .metadata_transport import all_gather_json
from .p2p_transport import TORCH_DISTRIBUTED_P2P, MPSTensorTransport

BOOTSTRAP_PROTOCOL_VERSION = 1
_HANDSHAKE_MAGIC = "FlagQuantum-CUDA-IPC"
_HANDSHAKE_MAX_BYTES = 64 * 1024
_FRAME_LENGTH = struct.Struct("!I")
_LOOPBACK = "127.0.0.1"


class CudaIpcBootstrapError(CudaIpcExchangeError):
    """CUDA IPC peer discovery, connection, or coordinated setup failed."""


@dataclass(frozen=True)
class CudaIpcVisibleDevice:
    """One CUDA device visible in the current process."""

    device_index: int
    physical_device_id: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.device_index, bool)
            or not isinstance(self.device_index, int)
            or self.device_index < 0
        ):
            raise ValueError("CUDA device_index must be a non-negative integer")
        if (
            not isinstance(self.physical_device_id, str)
            or not self.physical_device_id
            or self.physical_device_id.strip() != self.physical_device_id
        ):
            raise ValueError("physical_device_id must be a non-empty trimmed string")


@dataclass(frozen=True)
class CudaIpcTransportConfig:
    """Ring and timeout settings shared by all links in one session.

    ``piggyback_acknowledgements`` defaults to enabled. Cumulative
    acknowledgements ride on reverse data submissions when one is ready and
    are flushed as standalone frames before blocking waits, ``drain()`` and
    ``finish()``. Both peers must run the same setting; a peer with the
    feature disabled rejects the extended protocol frame instead of miscomputing.
    """

    slot_count: int = 2
    slot_bytes: int = 16 * 1024 * 1024
    max_tensor_bytes: int = 1024 * 1024 * 1024
    exchange_timeout_seconds: float = 60.0
    setup_timeout_seconds: float = 30.0
    poll_interval_seconds: float = 0.001
    piggyback_acknowledgements: bool = True

    def __post_init__(self) -> None:
        for name in ("slot_count", "slot_bytes", "max_tensor_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "exchange_timeout_seconds",
            "setup_timeout_seconds",
            "poll_interval_seconds",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be positive and finite")
        if not isinstance(self.piggyback_acknowledgements, bool):
            raise ValueError("piggyback_acknowledgements must be a bool")


class CudaIpcLinkFactory(Protocol):
    """Build one reusable link from an authenticated localhost socket."""

    def __call__(
        self,
        local: CudaIpcDevice,
        peer: CudaIpcDevice,
        control_socket: socket.socket,
    ) -> CudaIpcTensorLink:
        """Return a link that owns protocol state but not the socket."""


CudaIpcGather: TypeAlias = Callable[[Any], Sequence[Any]]


@dataclass(frozen=True)
class _RankRecord:
    rank: int
    host_id: str
    device_index: int
    physical_device_id: str
    visible_devices: tuple[CudaIpcVisibleDevice, ...]


@dataclass(frozen=True)
class _PeerPlan:
    rank: int
    host_id: str
    physical_device_id: str
    local_visible_index: int


@dataclass(frozen=True)
class _ConnectedPeer:
    peer: int
    socket: socket.socket


class CudaIpcSession:
    """Own one routed CUDA IPC exchange and its control sockets.

    Use the session as a context manager around a sequence of forward
    scopes. :meth:`transport` returns the ordered MPS transport, while each
    forward drains the exchange and retains imported memory and sequence
    state. Normal context exit calls :meth:`finish`, then releases CUDA
    resources and closes sockets.
    """

    def __init__(
        self,
        exchange: CudaIpcLocalExchange | None,
        sockets: Sequence[socket.socket],
    ) -> None:
        self._exchange = exchange
        self._sockets = tuple(sockets)
        self._state = "open"
        self._cleanup_error: CudaIpcCleanupError | None = None

    @property
    def exchange(self) -> CudaIpcLocalExchange | None:
        """Underlying local exchange, or ``None`` when no peer is local."""
        return self._exchange

    @property
    def ipc_peer_ranks(self) -> tuple[int, ...]:
        """Global ranks routed through CUDA IPC in this session."""
        if self._exchange is None:
            return ()
        return self._exchange.ipc_peer_ranks

    def stats(self) -> CudaIpcLocalExchangeStats | None:
        """Return a route snapshot when this process has IPC peers."""
        if self._exchange is None:
            return None
        return self._exchange.stats()

    def exchange_stats(self) -> dict[int, CudaIpcExchangeStats]:
        """Return physical protocol and CUDA timing counters per peer."""
        if self._exchange is None:
            return {}
        return self._exchange.exchange_stats()

    def stream_signals_enabled(self) -> dict[int, bool]:
        """Report negotiated CUDA stream-signal mode for every local peer."""
        if self._exchange is None:
            return {}
        return self._exchange.stream_signals_enabled()

    def transport(
        self,
        fallback_transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
    ) -> MPSTensorTransport:
        """Return the point-to-point transport for one distributed MPS forward."""
        self._require_open("construct a transport")
        if self._exchange is None:
            return fallback_transport
        return self._exchange.transport(fallback_transport)

    def drain(self) -> None:
        """Complete queued CUDA IPC work while retaining reusable links."""
        self._require_open("drain")
        if self._exchange is not None:
            self._exchange.drain()

    def finish(self) -> None:
        """Publish terminal shutdown for every IPC peer."""
        self._require_open("finish")
        if self._exchange is not None:
            self._exchange.finish()

    def close(self) -> None:
        """Release CUDA links and close every control socket."""
        if self._state == "closed":
            if self._cleanup_error is not None:
                raise self._cleanup_error
            return

        failures: list[str] = []
        if self._exchange is not None:
            try:
                self._exchange.close()
            except Exception as exc:
                failures.append(f"exchange: {type(exc).__name__}: {exc}")
        for index, control_socket in enumerate(self._sockets):
            try:
                _shutdown_and_close(control_socket)
            except Exception as exc:
                failures.append(f"socket[{index}]: {type(exc).__name__}: {exc}")
        self._state = "closed"
        if failures:
            self._cleanup_error = CudaIpcCleanupError(failures)
            raise self._cleanup_error

    def __enter__(self) -> CudaIpcSession:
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
        if exc is None and self._state != "closed":
            try:
                self.finish()
            except Exception as error:
                finish_error = error

        close_error: Exception | None = None
        if self._state != "closed":
            try:
                self.close()
            except Exception as error:
                close_error = error

        if exc is not None:
            if close_error is not None:
                _add_note(exc, f"CUDA IPC session cleanup also failed: {close_error}")
            return False
        if finish_error is not None and close_error is not None:
            _add_note(
                finish_error,
                f"CUDA IPC session cleanup also failed: {close_error}",
            )
        if finish_error is not None:
            raise finish_error
        if close_error is not None:
            raise close_error
        return False

    def _require_open(self, action: str) -> None:
        if self._state == "closed":
            raise CudaIpcExchangeError(f"cannot {action} CUDA IPC session after close")


def discover_local_cuda_devices() -> tuple[CudaIpcVisibleDevice, ...]:
    """Enumerate physical GPU UUIDs in this process's CUDA visibility order."""
    if not cuda_is_available():
        raise CudaIpcSupportError(
            "same-host CUDA IPC bootstrap requires available CUDA devices"
        )
    devices: list[CudaIpcVisibleDevice] = []
    for index in range(cuda_device_count()):
        properties = cuda_device_properties(index)
        raw_uuid = getattr(properties, "uuid", None)
        if raw_uuid is None:
            raise CudaIpcSupportError(
                "PyTorch CUDA device properties do not expose a physical GPU UUID"
            )
        devices.append(
            CudaIpcVisibleDevice(
                device_index=index,
                physical_device_id=_normalize_physical_device_id(raw_uuid),
            )
        )
    if not devices:
        raise CudaIpcSupportError("CUDA reported no visible devices")
    return tuple(devices)


def bootstrap_cuda_ipc_local_exchange(
    *,
    device: int | torch.device | None = None,
    visible_devices: Sequence[CudaIpcVisibleDevice] | None = None,
    host_id: str | None = None,
    config: CudaIpcTransportConfig | None = None,
    gather: CudaIpcGather | None = None,
    link_factory: CudaIpcLinkFactory | None = None,
    rank: int | None = None,
    world_size: int | None = None,
) -> CudaIpcSession:
    """Create an authenticated same-host CUDA IPC route for the current rank.

    Every rank must enter this function once. Host names and physical GPU
    UUIDs are gathered collectively. A lower rank connects to a per-peer
    localhost listener owned by the higher rank. Cross-host ranks never enter
    the returned IPC exchange and therefore remain on the executor's NCCL
    path.
    """
    transport_config = CudaIpcTransportConfig() if config is None else config
    if not isinstance(transport_config, CudaIpcTransportConfig):
        raise TypeError("config must be a CudaIpcTransportConfig or None")
    gather_fn = all_gather_json if gather is None else gather
    if not callable(gather_fn):
        raise TypeError("gather must be callable")

    resolved_world_size = (
        int(dist.get_world_size()) if world_size is None else world_size
    )
    if (
        isinstance(resolved_world_size, bool)
        or not isinstance(resolved_world_size, int)
        or resolved_world_size <= 0
    ):
        raise ValueError("world_size must be a positive integer")
    resolved_rank = int(dist.get_rank()) if rank is None else rank
    if (
        isinstance(resolved_rank, bool)
        or not isinstance(resolved_rank, int)
        or resolved_rank < 0
        or resolved_rank >= resolved_world_size
    ):
        raise ValueError("rank must be an integer in [0, world_size)")
    rank = resolved_rank
    world_size = resolved_world_size
    local_visible = (
        discover_local_cuda_devices()
        if visible_devices is None
        else _parse_visible_devices(visible_devices)
    )
    local_index, local_physical_id = _select_local_device(
        local_visible,
        device,
        cuda_discovery_available=visible_devices is None,
    )
    local_host = socket.gethostname() if host_id is None else host_id
    _require_trimmed_string(local_host, "host_id")

    session_nonce = uuid.uuid4().hex if rank == 0 else None
    base_payload: dict[str, Any] = {
        "protocol": BOOTSTRAP_PROTOCOL_VERSION,
        "rank": rank,
        "host_id": local_host,
        "device_index": local_index,
        "physical_device_id": local_physical_id,
        "visible_devices": [
            {
                "device_index": item.device_index,
                "physical_device_id": item.physical_device_id,
            }
            for item in local_visible
        ],
        "session_nonce": session_nonce,
    }
    gathered_base = tuple(gather_fn(base_payload))

    local_error: str | None = None
    records: tuple[_RankRecord, ...] = ()
    plans: tuple[_PeerPlan, ...] = ()
    listeners: dict[int, socket.socket] = {}
    try:
        records, nonce = _parse_rank_records(gathered_base, world_size, rank)
        plans = _plan_local_peers(records, rank)
        listeners = _bind_listeners(
            plans,
            rank,
            setup_timeout_seconds=transport_config.setup_timeout_seconds,
        )
    except Exception as exc:
        local_error = _error_text(exc)
        _close_many(listeners.values())
        listeners.clear()

    announced_ports = {
        peer: int(listener.getsockname()[1]) for peer, listener in listeners.items()
    }
    port_payload: dict[str, Any] = {
        "protocol": BOOTSTRAP_PROTOCOL_VERSION,
        "rank": rank,
        "ports": [[peer, port] for peer, port in sorted(announced_ports.items())],
        "error": local_error,
    }
    gathered_ports = tuple(gather_fn(port_payload))
    port_error = _status_error(gathered_ports, world_size, "port discovery")
    remote_ports: dict[int, int] = {}
    if local_error is None and port_error is None:
        try:
            remote_ports = _parse_port_records(
                gathered_ports,
                records,
                rank,
            )
        except Exception as exc:
            port_error = f"rank={rank}: {_error_text(exc)}"
            remote_ports = {}
    if local_error is not None or port_error is not None:
        _close_many(listeners.values())
        raise CudaIpcBootstrapError(port_error or f"rank={rank}: {local_error}")

    connected: dict[int, socket.socket] = {}
    connection_error: str | None = None
    try:
        connected = _connect_peers(
            plans,
            rank,
            records,
            remote_ports,
            listeners,
            session_nonce=nonce,
            setup_timeout_seconds=transport_config.setup_timeout_seconds,
        )
    except Exception as exc:
        connection_error = _error_text(exc)
        _close_many(connected.values())
        connected.clear()
    finally:
        _close_many(listeners.values())
        listeners.clear()

    connection_payload = _status_payload(
        rank,
        connection_error,
        phase="connection",
    )
    gathered_connections = tuple(gather_fn(connection_payload))
    confirmed_error = _status_error(
        gathered_connections,
        world_size,
        "connection",
    )
    if connection_error is not None or confirmed_error is not None:
        _close_many(connected.values())
        raise CudaIpcBootstrapError(
            confirmed_error or f"rank={rank}: {connection_error}"
        )

    runtime: CudaIpcCudaRuntime | None = None
    send_stream: CUDAStream | None = None
    receive_stream: CUDAStream | None = None
    link_error: str | None = None
    if plans and link_factory is None:
        try:
            runtime = CudaIpcCudaRuntime()
            cuda_device = torch.device("cuda", local_index)
            with cuda_device_context(cuda_device):
                send_stream = cuda_create_stream(cuda_device)
                receive_stream = cuda_create_stream(cuda_device)
        except Exception as exc:
            link_error = _error_text(exc)
            _close_many(connected.values())
            connected.clear()
        else:
            link_error = None
    else:
        link_error = None

    links: dict[int, CudaIpcTensorLink] = {}
    cleanup_failures: list[str] = []
    if link_error is None:
        links, link_error, cleanup_failures = _build_links(
            plans,
            rank,
            records,
            connected,
            config=transport_config,
            link_factory=link_factory,
            runtime=runtime,
            send_stream=send_stream,
            receive_stream=receive_stream,
        )

    if link_error is not None:
        cleanup_failures.extend(_close_links(links))
        cleanup_failures.extend(_close_sockets(connected))
        links.clear()
        connected.clear()

    link_payload = _status_payload(rank, link_error, phase="link construction")
    gathered_links = tuple(gather_fn(link_payload))
    confirmed_error = _status_error(
        gathered_links,
        world_size,
        "link construction",
    )
    if link_error is not None or confirmed_error is not None:
        cleanup_failures.extend(_close_links(links))
        cleanup_failures.extend(_close_sockets(connected))
        raise CudaIpcBootstrapError(
            _combine_bootstrap_details(
                confirmed_error or f"rank={rank}: {link_error}",
                cleanup_failures,
            )
        )

    exchange = (
        CudaIpcLocalExchange(
            links,
            timeout_seconds=transport_config.exchange_timeout_seconds,
            receive_stream=receive_stream,
        )
        if links
        else None
    )
    ordered_sockets = tuple(connected[peer] for peer in sorted(connected))
    return CudaIpcSession(exchange, ordered_sockets)


def _normalize_physical_device_id(raw: Any) -> str:
    raw_bytes = getattr(raw, "bytes", None)
    if isinstance(raw_bytes, (bytes, bytearray)):
        value = bytes(raw_bytes).hex()
    elif isinstance(raw, (bytes, bytearray)):
        value = bytes(raw).hex()
    elif isinstance(raw, int) and not isinstance(raw, bool):
        value = f"{raw:032x}"
    else:
        value = str(raw)
    _require_trimmed_string(value, "physical_device_id")
    return value


def _parse_visible_devices(
    devices: Sequence[CudaIpcVisibleDevice],
) -> tuple[CudaIpcVisibleDevice, ...]:
    if isinstance(devices, (str, bytes, bytearray)):
        raise TypeError("visible_devices must be a sequence of CudaIpcVisibleDevice")
    parsed: list[CudaIpcVisibleDevice] = []
    indices: set[int] = set()
    physical_ids: set[str] = set()
    for item in devices:
        if not isinstance(item, CudaIpcVisibleDevice):
            raise TypeError(
                "visible_devices entries must be CudaIpcVisibleDevice instances"
            )
        if item.device_index in indices:
            raise ValueError(
                f"duplicate visible CUDA device index: {item.device_index}"
            )
        if item.physical_device_id in physical_ids:
            raise ValueError(
                f"duplicate visible physical GPU UUID: {item.physical_device_id}"
            )
        indices.add(item.device_index)
        physical_ids.add(item.physical_device_id)
        parsed.append(item)
    if not parsed:
        raise ValueError("visible_devices must not be empty")
    return tuple(parsed)


def _select_local_device(
    visible: Sequence[CudaIpcVisibleDevice],
    device: int | torch.device | None,
    *,
    cuda_discovery_available: bool,
) -> tuple[int, str]:
    if device is None:
        try:
            index = cuda_current_device()
        except Exception as exc:
            if len(visible) != 1:
                raise CudaIpcSupportError(
                    "device must identify the assigned GPU when the local CUDA "
                    "device cannot be queried"
                ) from exc
            index = visible[0].device_index
    elif isinstance(device, torch.device):
        if device.type != "cuda" or device.index is None:
            raise ValueError("device must be an indexed CUDA device")
        index = int(device.index)
    elif isinstance(device, bool) or not isinstance(device, int):
        raise TypeError("device must be a CUDA index, torch.device, or None")
    else:
        index = device
    if index < 0:
        raise ValueError("CUDA device index must be non-negative")
    for item in visible:
        if item.device_index == index:
            return item.device_index, item.physical_device_id
    if cuda_discovery_available:
        raise CudaIpcSupportError(f"CUDA device {index} is not visible in this process")
    raise CudaIpcSupportError(
        f"CUDA device {index} is absent from the supplied visible_devices mapping"
    )


def _parse_rank_records(
    gathered: Sequence[Any],
    world_size: int,
    local_rank: int,
) -> tuple[tuple[_RankRecord, ...], str]:
    if len(gathered) != world_size:
        raise CudaIpcBootstrapError(
            "rank topology all-gather returned the wrong entry count: "
            f"expected={world_size}, actual={len(gathered)}"
        )
    parsed: list[_RankRecord] = []
    for expected_rank, raw in enumerate(gathered):
        if not isinstance(raw, Mapping):
            raise CudaIpcBootstrapError(
                f"rank topology entry {expected_rank} must be a mapping"
            )
        protocol = raw.get("protocol")
        if (
            isinstance(protocol, bool)
            or not isinstance(protocol, int)
            or protocol != BOOTSTRAP_PROTOCOL_VERSION
        ):
            raise CudaIpcBootstrapError(
                f"rank topology entry {expected_rank} has unsupported protocol "
                f"{protocol!r}"
            )
        rank = raw.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank != expected_rank:
            raise CudaIpcBootstrapError(
                f"rank topology entry {expected_rank} reports mismatched rank {rank!r}"
            )
        host_id = raw.get("host_id")
        physical_id = raw.get("physical_device_id")
        host_id = _require_trimmed_string(
            host_id,
            f"rank[{expected_rank}].host_id",
            error_type=CudaIpcBootstrapError,
        )
        physical_id = _require_trimmed_string(
            physical_id,
            f"rank[{expected_rank}].physical_device_id",
            error_type=CudaIpcBootstrapError,
        )
        index = raw.get("device_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise CudaIpcBootstrapError(
                f"rank[{expected_rank}].device_index must be a non-negative integer"
            )
        visible_raw = raw.get("visible_devices")
        if not isinstance(visible_raw, list) or not visible_raw:
            raise CudaIpcBootstrapError(
                f"rank[{expected_rank}].visible_devices must be a non-empty list"
            )
        visible: list[CudaIpcVisibleDevice] = []
        seen_indices: set[int] = set()
        seen_physical: set[str] = set()
        for entry_index, entry in enumerate(visible_raw):
            if not isinstance(entry, Mapping):
                raise CudaIpcBootstrapError(
                    f"rank[{expected_rank}].visible_devices[{entry_index}] "
                    "must be a mapping"
                )
            entry_device = entry.get("device_index")
            entry_physical = entry.get("physical_device_id")
            if (
                isinstance(entry_device, bool)
                or not isinstance(entry_device, int)
                or entry_device < 0
            ):
                raise CudaIpcBootstrapError(
                    f"rank[{expected_rank}].visible_devices[{entry_index}] "
                    "has an invalid device_index"
                )
            entry_physical = _require_trimmed_string(
                entry_physical,
                f"rank[{expected_rank}].visible_devices[{entry_index}]"
                ".physical_device_id",
                error_type=CudaIpcBootstrapError,
            )
            if entry_device in seen_indices or entry_physical in seen_physical:
                raise CudaIpcBootstrapError(
                    f"rank[{expected_rank}].visible_devices contains a duplicate "
                    "device index or physical GPU UUID"
                )
            seen_indices.add(entry_device)
            seen_physical.add(entry_physical)
            visible.append(
                CudaIpcVisibleDevice(
                    device_index=entry_device,
                    physical_device_id=entry_physical,
                )
            )
        if physical_id not in seen_physical:
            raise CudaIpcBootstrapError(
                f"rank[{expected_rank}] selected physical GPU is absent from its "
                "visible_devices"
            )
        if (
            next(
                item.device_index
                for item in visible
                if item.physical_device_id == physical_id
            )
            != index
        ):
            raise CudaIpcBootstrapError(
                f"rank[{expected_rank}] selected device index does not match its "
                "physical GPU UUID"
            )
        parsed.append(
            _RankRecord(
                rank=expected_rank,
                host_id=host_id,
                device_index=index,
                physical_device_id=physical_id,
                visible_devices=tuple(visible),
            )
        )

    first = gathered[0]
    nonce = first.get("session_nonce") if isinstance(first, Mapping) else None
    if not isinstance(nonce, str) or len(nonce) < 16:
        raise CudaIpcBootstrapError("rank zero did not publish a valid session nonce")
    if local_rank != 0 and gathered[local_rank].get("session_nonce") is not None:
        raise CudaIpcBootstrapError(
            f"rank {local_rank} unexpectedly supplied a session nonce"
        )
    return tuple(parsed), nonce


def _plan_local_peers(
    records: Sequence[_RankRecord],
    local_rank: int,
) -> tuple[_PeerPlan, ...]:
    local = records[local_rank]
    local_indices = {
        item.physical_device_id: item.device_index for item in local.visible_devices
    }
    plans: list[_PeerPlan] = []
    for record in records:
        if record.rank == local_rank or record.host_id != local.host_id:
            continue
        local_index = local_indices.get(record.physical_device_id)
        if local_index is None:
            raise CudaIpcSupportError(
                "same-host peer uses a physical GPU invisible to this rank: "
                f"peer={record.rank}, physical_device_id={record.physical_device_id}"
            )
        plans.append(
            _PeerPlan(
                rank=record.rank,
                host_id=record.host_id,
                physical_device_id=record.physical_device_id,
                local_visible_index=local_index,
            )
        )
    return tuple(plans)


def _bind_listeners(
    plans: Sequence[_PeerPlan],
    local_rank: int,
    *,
    setup_timeout_seconds: float,
) -> dict[int, socket.socket]:
    listeners: dict[int, socket.socket] = {}
    try:
        for plan in plans:
            if local_rank < plan.rank:
                continue
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((_LOOPBACK, 0))
                listener.listen(max(1, len(plans)))
                listener.settimeout(setup_timeout_seconds)
            except Exception:
                listener.close()
                raise
            listeners[plan.rank] = listener
    except Exception:
        _close_many(listeners.values())
        raise
    return listeners


def _parse_port_records(
    gathered: Sequence[Any],
    records: Sequence[_RankRecord],
    local_rank: int,
) -> dict[int, int]:
    world_size = len(records)
    if len(gathered) != world_size:
        raise CudaIpcBootstrapError(
            "port discovery all-gather returned the wrong entry count"
        )
    parsed: dict[int, dict[int, int]] = {}
    for expected_rank, raw in enumerate(gathered):
        if not isinstance(raw, Mapping):
            raise CudaIpcBootstrapError(
                f"port discovery entry {expected_rank} must be a mapping"
            )
        protocol = raw.get("protocol")
        rank = raw.get("rank")
        error = raw.get("error")
        if (
            isinstance(protocol, bool)
            or not isinstance(protocol, int)
            or protocol != BOOTSTRAP_PROTOCOL_VERSION
        ):
            raise CudaIpcBootstrapError(
                f"port discovery entry {expected_rank} has invalid protocol"
            )
        if isinstance(rank, bool) or not isinstance(rank, int) or rank != expected_rank:
            raise CudaIpcBootstrapError(
                f"port discovery entry {expected_rank} reports mismatched rank"
            )
        if error is not None:
            raise CudaIpcBootstrapError(f"rank={expected_rank}: {error}")
        raw_ports = raw.get("ports")
        if not isinstance(raw_ports, list):
            raise CudaIpcBootstrapError(
                f"rank={expected_rank}: port discovery ports must be a list"
            )
        ports: dict[int, int] = {}
        for entry in raw_ports:
            if (
                not isinstance(entry, (list, tuple))
                or len(entry) != 2
                or isinstance(entry[0], bool)
                or not isinstance(entry[0], int)
                or isinstance(entry[1], bool)
                or not isinstance(entry[1], int)
                or not 1 <= entry[1] <= (1 << 16) - 1
                or entry[0] in ports
            ):
                raise CudaIpcBootstrapError(
                    f"rank={expected_rank}: invalid advertised listener port"
                )
            ports[entry[0]] = entry[1]
        expected_listeners = {
            record.rank
            for record in records
            if record.rank != expected_rank
            and record.host_id == records[expected_rank].host_id
            and expected_rank > record.rank
        }
        if set(ports) != expected_listeners:
            raise CudaIpcBootstrapError(
                f"rank={expected_rank}: listener peer set does not match topology: "
                f"expected={sorted(expected_listeners)}, actual={sorted(ports)}"
            )
        parsed[expected_rank] = ports

    local_ports = parsed[local_rank]
    remote: dict[int, int] = {}
    for record in records:
        if record.rank == local_rank or record.host_id != records[local_rank].host_id:
            continue
        if local_rank < record.rank:
            remote[record.rank] = parsed[record.rank][local_rank]
        else:
            port = local_ports.get(record.rank)
            if port is None:
                raise CudaIpcBootstrapError(
                    f"rank={local_rank}: missing local listener for peer {record.rank}"
                )
            remote[record.rank] = port
    return remote


def _connect_peers(
    plans: Sequence[_PeerPlan],
    local_rank: int,
    records: Sequence[_RankRecord],
    remote_ports: Mapping[int, int],
    listeners: Mapping[int, socket.socket],
    *,
    session_nonce: str,
    setup_timeout_seconds: float,
) -> dict[int, socket.socket]:
    if not plans:
        return {}
    local_record = records[local_rank]
    connected: dict[int, socket.socket] = {}
    lock = threading.Lock()

    def connect_one(plan: _PeerPlan) -> tuple[int, socket.socket]:
        if local_rank < plan.rank:
            control_socket = socket.create_connection(
                (_LOOPBACK, remote_ports[plan.rank]),
                timeout=setup_timeout_seconds,
            )
        else:
            listener = listeners[plan.rank]
            control_socket, _address = listener.accept()
        try:
            control_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            control_socket.settimeout(setup_timeout_seconds)
            _perform_handshake(
                control_socket,
                session_nonce=session_nonce,
                local_rank=local_rank,
                local_host_id=local_record.host_id,
                local_physical_device_id=local_record.physical_device_id,
                peer_rank=plan.rank,
                peer_host_id=plan.host_id,
                peer_physical_device_id=plan.physical_device_id,
            )
            control_socket.settimeout(None)
            return plan.rank, control_socket
        except Exception:
            _shutdown_and_close(control_socket)
            raise

    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, len(plans))) as executor:
        future_to_peer = {
            executor.submit(connect_one, plan): plan.rank for plan in plans
        }
        for future in as_completed(future_to_peer):
            peer = future_to_peer[future]
            try:
                rank, control_socket = future.result()
            except Exception as exc:
                errors.append(f"peer={peer}: {_error_text(exc)}")
                continue
            with lock:
                connected[rank] = control_socket
    if errors:
        _close_many(connected.values())
        connected.clear()
        raise CudaIpcBootstrapError(
            f"rank={local_rank} failed to establish CUDA IPC control links: "
            + "; ".join(sorted(errors))
        )
    return connected


def _perform_handshake(
    control_socket: socket.socket,
    *,
    session_nonce: str,
    local_rank: int,
    local_host_id: str,
    local_physical_device_id: str,
    peer_rank: int,
    peer_host_id: str,
    peer_physical_device_id: str,
) -> None:
    local = {
        "magic": _HANDSHAKE_MAGIC,
        "protocol": BOOTSTRAP_PROTOCOL_VERSION,
        "session_nonce": session_nonce,
        "source_rank": local_rank,
        "source_host_id": local_host_id,
        "source_physical_device_id": local_physical_device_id,
        "target_rank": peer_rank,
        "target_host_id": peer_host_id,
        "target_physical_device_id": peer_physical_device_id,
    }
    _send_json_frame(control_socket, local)
    remote = _receive_json_frame(control_socket)
    expected = {
        "magic": _HANDSHAKE_MAGIC,
        "protocol": BOOTSTRAP_PROTOCOL_VERSION,
        "session_nonce": session_nonce,
        "source_rank": peer_rank,
        "source_host_id": peer_host_id,
        "source_physical_device_id": peer_physical_device_id,
        "target_rank": local_rank,
        "target_host_id": local_host_id,
        "target_physical_device_id": local_physical_device_id,
    }
    if not isinstance(remote, dict) or remote != expected:
        raise CudaIpcBootstrapError(
            "CUDA IPC control handshake identity or topology mismatch"
        )


def _send_json_frame(control_socket: socket.socket, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(
        payload,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if not 0 < len(encoded) <= _HANDSHAKE_MAX_BYTES:
        raise CudaIpcBootstrapError(
            f"CUDA IPC handshake has invalid byte length {len(encoded)}"
        )
    control_socket.sendall(_FRAME_LENGTH.pack(len(encoded)) + encoded)


def _receive_json_frame(control_socket: socket.socket) -> Any:
    length_bytes = _receive_exact(control_socket, _FRAME_LENGTH.size)
    (length,) = _FRAME_LENGTH.unpack(length_bytes)
    if not 0 < length <= _HANDSHAKE_MAX_BYTES:
        raise CudaIpcBootstrapError(
            f"CUDA IPC handshake frame has invalid byte length {length}"
        )
    encoded = _receive_exact(control_socket, length)
    try:
        return json.loads(encoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CudaIpcBootstrapError("CUDA IPC handshake is not valid JSON") from exc


def _receive_exact(control_socket: socket.socket, length: int) -> bytes:
    received = bytearray()
    while len(received) < length:
        chunk = control_socket.recv(length - len(received))
        if not chunk:
            raise CudaIpcBootstrapError(
                "CUDA IPC control socket closed during handshake"
            )
        received.extend(chunk)
    return bytes(received)


def _build_links(
    plans: Sequence[_PeerPlan],
    local_rank: int,
    records: Sequence[_RankRecord],
    connected: Mapping[int, socket.socket],
    *,
    config: CudaIpcTransportConfig,
    link_factory: CudaIpcLinkFactory | None,
    runtime: CudaIpcCudaRuntime | None,
    send_stream: CUDAStream | None,
    receive_stream: CUDAStream | None,
) -> tuple[dict[int, CudaIpcTensorLink], str | None, list[str]]:
    if not plans:
        return {}, None, []
    local_record = records[local_rank]
    local_device = CudaIpcDevice(
        participant=f"rank-{local_rank}",
        host_id=local_record.host_id,
        device_index=local_record.device_index,
    )

    def create_one(plan: _PeerPlan) -> tuple[int, CudaIpcTensorLink]:
        peer_device = CudaIpcDevice(
            participant=f"rank-{plan.rank}",
            host_id=plan.host_id,
            device_index=plan.local_visible_index,
        )
        control_socket = connected[plan.rank]
        if link_factory is not None:
            link = link_factory(local_device, peer_device, control_socket)
            return plan.rank, link
        if runtime is None or send_stream is None or receive_stream is None:
            raise CudaIpcBootstrapError("default CUDA IPC runtime was not initialized")
        control_plane = CudaIpcSocketControlPlane(
            {peer_device.participant: control_socket}
        )
        exchange = CudaIpcExchange(
            runtime,
            control_plane,
            local_device,
            peer_device,
            send_stream,
            receive_stream,
            slot_count=config.slot_count,
            slot_bytes=config.slot_bytes,
            timeout_seconds=config.exchange_timeout_seconds,
            poll_interval_seconds=config.poll_interval_seconds,
            piggyback_acknowledgements=config.piggyback_acknowledgements,
        )
        return plan.rank, CudaIpcTensorTransport(
            exchange,
            max_tensor_bytes=config.max_tensor_bytes,
        )

    links: dict[int, CudaIpcTensorLink] = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, len(plans))) as executor:
        future_to_peer = {
            executor.submit(create_one, plan): plan.rank for plan in plans
        }
        for future in as_completed(future_to_peer):
            peer = future_to_peer[future]
            try:
                rank, link = future.result()
            except Exception as exc:
                errors.append(f"peer={peer}: {_error_text(exc)}")
                _close_many(connected.values())
                continue
            links[rank] = link
    if errors:
        cleanup = _close_links(links)
        links.clear()
        return (
            links,
            "CUDA IPC link construction failed: " + "; ".join(sorted(errors)),
            cleanup,
        )
    return links, None, []


def _status_payload(rank: int, error: str | None, *, phase: str) -> dict[str, Any]:
    return {
        "protocol": BOOTSTRAP_PROTOCOL_VERSION,
        "rank": rank,
        "phase": phase,
        "error": error,
    }


def _status_error(
    gathered: Sequence[Any],
    world_size: int,
    phase: str,
) -> str | None:
    if len(gathered) != world_size:
        return (
            f"{phase} all-gather returned the wrong entry count: "
            f"expected={world_size}, actual={len(gathered)}"
        )
    for expected_rank, raw in enumerate(gathered):
        if not isinstance(raw, Mapping):
            return f"{phase} status entry {expected_rank} must be a mapping"
        protocol = raw.get("protocol")
        rank = raw.get("rank")
        error = raw.get("error")
        if (
            isinstance(protocol, bool)
            or not isinstance(protocol, int)
            or protocol != BOOTSTRAP_PROTOCOL_VERSION
        ):
            return f"{phase} status entry {expected_rank} has invalid protocol"
        if isinstance(rank, bool) or not isinstance(rank, int) or rank != expected_rank:
            return f"{phase} status entry {expected_rank} reports mismatched rank"
        if error is not None:
            if not isinstance(error, str) or not error:
                return f"{phase} status entry {expected_rank} has invalid error"
            return f"rank={expected_rank}: {error}"
    return None


def _require_trimmed_string(
    value: object,
    name: str,
    *,
    error_type: type[Exception] = ValueError,
) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise error_type(f"{name} must be a non-empty trimmed string")
    return value


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _close_links(
    links: Mapping[int, CudaIpcTensorLink],
) -> list[str]:
    failures: list[str] = []
    for peer in sorted(links):
        try:
            links[peer].close()
        except Exception as exc:
            failures.append(f"link peer={peer}: {_error_text(exc)}")
    return failures


def _close_sockets(sockets: Mapping[int, socket.socket]) -> list[str]:
    failures: list[str] = []
    for peer in sorted(sockets):
        try:
            _shutdown_and_close(sockets[peer])
        except Exception as exc:
            failures.append(f"socket peer={peer}: {_error_text(exc)}")
    return failures


def _close_many(sockets: Any) -> None:
    for control_socket in tuple(sockets):
        try:
            _shutdown_and_close(control_socket)
        except Exception:
            pass


def _shutdown_and_close(control_socket: socket.socket) -> None:
    try:
        control_socket.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    control_socket.close()


def _combine_bootstrap_details(error: str, cleanup: Sequence[str]) -> str:
    if not cleanup:
        return error
    return error + "; cleanup: " + "; ".join(cleanup)


def _add_note(error: BaseException, note: str) -> None:
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(note)


__all__ = (
    "BOOTSTRAP_PROTOCOL_VERSION",
    "CudaIpcBootstrapError",
    "CudaIpcLinkFactory",
    "CudaIpcSession",
    "CudaIpcTransportConfig",
    "CudaIpcVisibleDevice",
    "bootstrap_cuda_ipc_local_exchange",
    "discover_local_cuda_devices",
)
