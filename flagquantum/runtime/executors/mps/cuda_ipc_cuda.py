"""CUDA runtime adapter for same-host interoperable MPS IPC transport."""

from __future__ import annotations

import ctypes
import importlib
import struct
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from flagquantum.compute.local.pytorch import cuda_device_context
from flagquantum.runtime.executors.mps.cuda_ipc_exchange import (
    CudaIpcDevice,
    CudaIpcRuntimeError,
    CudaIpcSupportError,
    CudaIpcTensorError,
    CudaIpcTensorMetadata,
)

NATIVE_IPC_HANDLE_BYTES = 64

_HANDLE_MAGIC = b"FQIPC\0\0\0"
_HANDLE_VERSION = 1
_HANDLE_MEMORY = 1
_HANDLE_EVENT = 2
_HANDLE_STRUCT = struct.Struct("!8sHBBIQ64s")


def _cuda_ipc_device_context(device_index: int) -> AbstractContextManager[Any]:
    return cuda_device_context(torch.device("cuda", device_index))


def _encode_handle(
    raw: bytes,
    *,
    kind: int,
    device_index: int,
    byte_length: int,
) -> bytes:
    if len(raw) != NATIVE_IPC_HANDLE_BYTES:
        raise CudaIpcRuntimeError(
            "native CUDA IPC handle has an unexpected size: "
            f"expected={NATIVE_IPC_HANDLE_BYTES}, actual={len(raw)}"
        )
    if not 0 <= device_index < 2**32:
        raise CudaIpcRuntimeError(
            f"CUDA device index does not fit the IPC handle: {device_index}"
        )
    if kind == _HANDLE_MEMORY and not 0 < byte_length < 2**64:
        raise CudaIpcRuntimeError(
            f"CUDA IPC allocation size is out of range: {byte_length}"
        )
    if kind == _HANDLE_EVENT and byte_length != 0:
        raise CudaIpcRuntimeError("CUDA IPC event handles cannot carry a byte length")
    return _HANDLE_STRUCT.pack(
        _HANDLE_MAGIC,
        _HANDLE_VERSION,
        kind,
        0,
        device_index,
        byte_length,
        raw,
    )


def _decode_handle(
    encoded: bytes,
    *,
    expected_kind: int,
) -> tuple[int, int, bytes]:
    if not isinstance(encoded, bytes):
        raise CudaIpcRuntimeError("CUDA IPC handle must be bytes")
    if len(encoded) != _HANDLE_STRUCT.size:
        raise CudaIpcRuntimeError(
            "encoded CUDA IPC handle has an unexpected size: "
            f"expected={_HANDLE_STRUCT.size}, actual={len(encoded)}"
        )
    magic, version, kind, reserved, device_index, byte_length, raw = (
        _HANDLE_STRUCT.unpack(encoded)
    )
    if magic != _HANDLE_MAGIC:
        raise CudaIpcRuntimeError("encoded CUDA IPC handle has invalid magic")
    if version != _HANDLE_VERSION:
        raise CudaIpcRuntimeError(f"unsupported CUDA IPC handle version: {version}")
    if kind != expected_kind:
        raise CudaIpcRuntimeError(
            f"unexpected CUDA IPC handle kind: expected={expected_kind}, actual={kind}"
        )
    if reserved != 0:
        raise CudaIpcRuntimeError("encoded CUDA IPC handle has non-zero reserved bits")
    if expected_kind == _HANDLE_MEMORY and byte_length == 0:
        raise CudaIpcRuntimeError("CUDA IPC allocation handle has zero byte length")
    if expected_kind == _HANDLE_EVENT and byte_length != 0:
        raise CudaIpcRuntimeError("CUDA IPC event handle carries a byte length")
    return device_index, byte_length, raw


def _load_cuda_runtime() -> Any:
    try:
        return importlib.import_module("cuda.bindings.runtime")
    except Exception as exc:
        raise CudaIpcSupportError(
            "CUDA IPC requires the optional cuda-python runtime bindings "
            "(cuda.bindings.runtime)"
        ) from exc


def _load_cuda_driver() -> Any:
    try:
        return importlib.import_module("cuda.bindings.driver")
    except Exception as exc:
        raise CudaIpcSupportError(
            "CUDA IPC stream signals require the optional cuda-python driver "
            "bindings (cuda.bindings.driver)"
        ) from exc


@dataclass
class CudaIpcAllocation:
    """One independently allocated receiver-owned IPC ring slot."""

    address: int
    byte_length: int
    device: CudaIpcDevice
    _released: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self.address <= 0:
            raise ValueError("CUDA IPC allocation address must be positive")
        if self.byte_length <= 0:
            raise ValueError("CUDA IPC allocation byte length must be positive")


@dataclass
class CudaIpcImportedMemory:
    """One peer-owned allocation mapped into the local process."""

    address: int
    local_device: CudaIpcDevice
    owner_device_index: int
    byte_length: int
    _released: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self.address <= 0:
            raise ValueError("imported CUDA IPC memory address must be positive")
        if self.owner_device_index < 0:
            raise ValueError("owner device index must be non-negative")
        if self.byte_length <= 0:
            raise ValueError("imported CUDA IPC memory byte length must be positive")


@dataclass
class CudaIpcEvent:
    """One interprocess-capable event created on a local device."""

    native: Any = field(repr=False)
    device: CudaIpcDevice
    _released: bool = field(default=False, repr=False)


@dataclass
class CudaIpcOpenedEvent:
    """One peer-created event opened in the local process."""

    native: Any = field(repr=False)
    local_device: CudaIpcDevice
    owner_device_index: int
    _released: bool = field(default=False, repr=False)


class CudaIpcCudaRuntime:
    """CUDA runtime implementation of the protocol-owned IPC runtime contract.

    Ring slots are allocated with one ``cudaMalloc`` call each. PyTorch's
    caching allocator may place several tensors in one larger exportable
    allocation, which is not a valid independent ring-slot mapping.
    """

    def __init__(
        self,
        *,
        cuda_runtime: Any | None = None,
        cuda_driver: Any | None = None,
        device_context: Callable[[int], AbstractContextManager[Any]] | None = None,
    ) -> None:
        self._runtime = _load_cuda_runtime() if cuda_runtime is None else cuda_runtime
        self._driver_override = cuda_driver
        self._driver: Any | None = cuda_driver
        self._signal_driver: Any | None = None
        self._signal_wait: Callable[..., Any] | None = None
        self._signal_write: Callable[..., Any] | None = None
        self._signal_wait_flag: int | None = None
        self._signal_write_flag: int | None = None
        self._signal_stream_cache: dict[int, tuple[object, Any, int]] = {}
        self._stream_signal_support: dict[int, bool] = {}
        self._device_context = (
            _cuda_ipc_device_context if device_context is None else device_context
        )

    def validate_peer(self, local: CudaIpcDevice, peer: CudaIpcDevice) -> None:
        if local.host_id != peer.host_id:
            raise CudaIpcSupportError(
                "CUDA IPC requires both devices on the same host: "
                f"local={local.host_id}, peer={peer.host_id}"
            )
        if local.participant == peer.participant:
            raise CudaIpcSupportError("CUDA IPC peer must be a distinct participant")
        try:
            with self._on_device(local.device_index, "query CUDA device count"):
                count = int(
                    self._call(
                        "query CUDA device count",
                        self._api("cudaGetDeviceCount")(),
                    )
                )
        except CudaIpcRuntimeError as exc:
            raise CudaIpcSupportError(
                f"CUDA IPC capability query failed for {local.participant}"
            ) from exc
        if local.device_index >= count or peer.device_index >= count:
            raise CudaIpcSupportError(
                "CUDA IPC device index is unavailable: "
                f"local={local.device_index}, peer={peer.device_index}, "
                f"visible_devices={count}"
            )

    def supports_stream_memory_signals(self, device: CudaIpcDevice) -> bool:
        """Report whether this device supports 64-bit stream memory operations."""
        cached = self._stream_signal_support.get(device.device_index)
        if cached is not None:
            return cached
        try:
            driver = self._driver
            if driver is None:
                driver = _load_cuda_driver()
                self._driver = driver
            required = (
                "cuDeviceGet",
                "cuDeviceGetAttribute",
                "cuStreamWaitValue64",
                "cuStreamWriteValue64",
                "CUstream",
            )
            if any(getattr(driver, name, None) is None for name in required):
                supported = False
            else:
                driver_device = self._call(
                    "cuDeviceGet for CUDA IPC stream signal capability",
                    driver.cuDeviceGet(device.device_index),
                )
                attribute = getattr(driver, "CUdevice_attribute", None)
                stream_memory_attribute = int(
                    getattr(
                        attribute,
                        "CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS",
                        122,
                    )
                )
                supported = bool(
                    int(
                        self._call(
                            "cuDeviceGetAttribute for stream memory operations",
                            driver.cuDeviceGetAttribute(
                                stream_memory_attribute,
                                driver_device,
                            ),
                        )
                    )
                )
        except Exception:
            supported = False
        self._stream_signal_support[device.device_index] = supported
        return supported

    def tensor_metadata(self, tensor: Any) -> CudaIpcTensorMetadata:
        device_index, _pointer, byte_length, contiguous = self._tensor_info(
            tensor, "inspect CUDA tensor"
        )
        return CudaIpcTensorMetadata(
            device_index=device_index,
            contiguous=contiguous,
            byte_length=byte_length,
        )

    def allocate(self, device: CudaIpcDevice, byte_length: int) -> CudaIpcAllocation:
        if byte_length <= 0:
            raise CudaIpcRuntimeError(
                f"CUDA IPC allocation byte length must be positive: {byte_length}"
            )
        with self._on_device(device.device_index, "allocate CUDA IPC slot"):
            address = self._call(
                "cudaMalloc an independent CUDA IPC receive slot",
                self._api("cudaMalloc")(byte_length),
            )
        try:
            pointer = int(address)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CudaIpcRuntimeError(
                "cudaMalloc returned a non-integral device pointer"
            ) from exc
        if pointer <= 0:
            raise CudaIpcRuntimeError("cudaMalloc returned a null device pointer")
        return CudaIpcAllocation(
            address=pointer,
            byte_length=byte_length,
            device=device,
        )

    def initialize_stream_signal(self, allocation: CudaIpcAllocation) -> None:
        """Zero one local stream-signal allocation before exporting it."""
        self._require_live_allocation(allocation)
        if allocation.byte_length < 16:
            raise CudaIpcRuntimeError(
                "CUDA IPC stream-signal allocation must be at least 16 bytes"
            )
        with self._on_device(
            allocation.device.device_index,
            "initialize CUDA IPC stream signal",
        ):
            self._call(
                "cudaMemset for CUDA IPC stream signal",
                self._api("cudaMemset")(
                    allocation.address,
                    0,
                    allocation.byte_length,
                ),
            )

    def stream_memory_address(
        self,
        memory: CudaIpcAllocation | CudaIpcImportedMemory,
        signal_index: int,
    ) -> int:
        """Return the mapped device address of ready or free signal slot."""
        if isinstance(memory, CudaIpcAllocation):
            self._require_live_allocation(memory)
            base = memory.address
        elif isinstance(memory, CudaIpcImportedMemory):
            self._require_live_imported_memory(memory)
            base = memory.address
        else:
            raise CudaIpcRuntimeError(
                f"unsupported CUDA IPC stream-signal memory: {type(memory).__name__}"
            )
        if isinstance(signal_index, bool) or signal_index not in (0, 1):
            raise CudaIpcRuntimeError(
                f"CUDA IPC stream-signal index must be 0 or 1: {signal_index}"
            )
        return base + signal_index * 8

    def wait_stream_value64(
        self,
        stream: Any,
        address: int,
        value: int,
    ) -> None:
        """Enqueue a GEQ wait for one 64-bit device-memory signal."""
        if (
            isinstance(address, bool)
            or not isinstance(address, int)
            or not 0 < address < (1 << 64)
            or isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < (1 << 63)
        ):
            raise CudaIpcRuntimeError(
                "CUDA IPC stream wait requires an address in the unsigned "
                "64-bit range and a non-negative signed 64-bit value"
            )
        driver = self._require_signal_driver()
        self._prepare_signal_driver(driver)
        native_stream, stream_device = self._signal_stream(
            stream,
            driver,
            "CUDA IPC stream signal wait",
        )
        wait = self._signal_wait
        flag = self._signal_wait_flag
        if wait is None or flag is None:
            raise CudaIpcRuntimeError(
                "CUDA IPC stream signal wait driver is unavailable"
            )
        with self._on_device(stream_device, "enqueue CUDA IPC stream wait"):
            self._call(
                "cuStreamWaitValue64",
                wait(
                    native_stream,
                    int(address),
                    int(value),
                    flag,
                ),
            )

    def write_stream_value64(
        self,
        stream: Any,
        address: int,
        value: int,
    ) -> None:
        """Enqueue a memory-barriered 64-bit stream signal write."""
        if (
            isinstance(address, bool)
            or not isinstance(address, int)
            or not 0 < address < (1 << 64)
            or isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < (1 << 63)
        ):
            raise CudaIpcRuntimeError(
                "CUDA IPC stream write requires an address in the unsigned "
                "64-bit range and a non-negative signed 64-bit value"
            )
        driver = self._require_signal_driver()
        self._prepare_signal_driver(driver)
        native_stream, stream_device = self._signal_stream(
            stream,
            driver,
            "CUDA IPC stream signal write",
        )
        write = self._signal_write
        flag = self._signal_write_flag
        if write is None or flag is None:
            raise CudaIpcRuntimeError(
                "CUDA IPC stream signal write driver is unavailable"
            )
        with self._on_device(stream_device, "enqueue CUDA IPC stream write"):
            self._call(
                "cuStreamWriteValue64",
                write(
                    native_stream,
                    int(address),
                    int(value),
                    flag,
                ),
            )

    def _require_signal_driver(self) -> Any:
        if self._driver is None:
            self._driver = _load_cuda_driver()
        return self._driver

    def _prepare_signal_driver(self, driver: Any) -> None:
        if self._signal_driver is driver:
            return
        wait = getattr(driver, "cuStreamWaitValue64", None)
        write = getattr(driver, "cuStreamWriteValue64", None)
        stream_type = getattr(driver, "CUstream", None)
        if not callable(wait) or not callable(write) or not callable(stream_type):
            raise CudaIpcSupportError(
                "CUDA driver does not expose stream memory signal operations"
            )
        wait_flags = getattr(driver, "CUstreamWaitValue_flags", None)
        write_flags = getattr(driver, "CUstreamWriteValue_flags", None)
        self._signal_driver = driver
        self._signal_wait = wait
        self._signal_write = write
        self._signal_wait_flag = int(getattr(wait_flags, "CU_STREAM_WAIT_VALUE_GEQ", 0))
        self._signal_write_flag = int(
            getattr(write_flags, "CU_STREAM_WRITE_VALUE_DEFAULT", 0)
        )
        self._signal_stream_cache.clear()

    def _signal_stream(
        self,
        stream: Any,
        driver: Any,
        operation: str,
    ) -> tuple[Any, int]:
        key = id(stream)
        cached = self._signal_stream_cache.get(key)
        if cached is not None and cached[0] is stream:
            return cached[1], cached[2]
        stream_raw, device_index = self._stream_info(stream, operation)
        try:
            native = driver.CUstream(stream_raw)
        except Exception as exc:
            raise CudaIpcRuntimeError(
                f"failed to construct CUstream for {operation}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self._signal_stream_cache[key] = (stream, native, device_index)
        return native, device_index

    def export_allocation(self, allocation: CudaIpcAllocation) -> bytes:
        self._require_live_allocation(allocation)
        with self._on_device(allocation.device.device_index, "export CUDA IPC slot"):
            native = self._call(
                "cudaIpcGetMemHandle",
                self._api("cudaIpcGetMemHandle")(allocation.address),
            )
        raw = self._native_handle_bytes(native, operation="cudaIpcGetMemHandle")
        return _encode_handle(
            raw,
            kind=_HANDLE_MEMORY,
            device_index=allocation.device.device_index,
            byte_length=allocation.byte_length,
        )

    def release_allocation(self, allocation: CudaIpcAllocation) -> None:
        if allocation._released:
            return
        with self._on_device(allocation.device.device_index, "free CUDA IPC slot"):
            self._call(
                "cudaFree an independent CUDA IPC receive slot",
                self._api("cudaFree")(allocation.address),
            )
        allocation._released = True

    def import_allocation(
        self,
        handle: bytes,
        device: CudaIpcDevice,
        *,
        owner_device_index: int | None = None,
    ) -> CudaIpcImportedMemory:
        encoded_owner, byte_length, raw = _decode_handle(
            handle, expected_kind=_HANDLE_MEMORY
        )
        owner = encoded_owner if owner_device_index is None else owner_device_index
        if isinstance(owner, bool) or not isinstance(owner, int) or owner < 0:
            raise CudaIpcRuntimeError(
                "CUDA IPC owner device index must be a non-negative integer"
            )
        with self._on_device(device.device_index, "import CUDA IPC slot"):
            native = self._new_native_handle("cudaIpcMemHandle_t", raw)
            flags = int(self._api_value("cudaIpcMemLazyEnablePeerAccess"))
            address = self._call(
                "cudaIpcOpenMemHandle",
                self._api("cudaIpcOpenMemHandle")(native, flags),
            )
        try:
            pointer = int(address)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CudaIpcRuntimeError(
                "cudaIpcOpenMemHandle returned a non-integral device pointer"
            ) from exc
        if pointer <= 0:
            raise CudaIpcRuntimeError(
                "cudaIpcOpenMemHandle returned a null device pointer"
            )
        return CudaIpcImportedMemory(
            address=pointer,
            local_device=device,
            owner_device_index=owner,
            byte_length=byte_length,
        )

    def release_imported_allocation(self, memory: CudaIpcImportedMemory) -> None:
        if memory._released:
            return
        with self._on_device(
            memory.local_device.device_index, "close imported CUDA IPC slot"
        ):
            self._call(
                "cudaIpcCloseMemHandle",
                self._api("cudaIpcCloseMemHandle")(memory.address),
            )
        memory._released = True

    def create_event(self, device: CudaIpcDevice) -> CudaIpcEvent:
        flags = int(self._api_value("cudaEventInterprocess")) | int(
            self._api_value("cudaEventDisableTiming")
        )
        with self._on_device(device.device_index, "create CUDA IPC event"):
            native = self._call(
                "cudaEventCreateWithFlags",
                self._api("cudaEventCreateWithFlags")(flags),
            )
        return CudaIpcEvent(native=native, device=device)

    def export_event(self, event: CudaIpcEvent) -> bytes:
        self._require_live_event(event)
        with self._on_device(event.device.device_index, "export CUDA IPC event"):
            native = self._call(
                "cudaIpcGetEventHandle",
                self._api("cudaIpcGetEventHandle")(event.native),
            )
        raw = self._native_handle_bytes(native, operation="cudaIpcGetEventHandle")
        return _encode_handle(
            raw,
            kind=_HANDLE_EVENT,
            device_index=event.device.device_index,
            byte_length=0,
        )

    def release_local_event(self, event: CudaIpcEvent) -> None:
        if event._released:
            return
        with self._on_device(event.device.device_index, "destroy CUDA IPC event"):
            self._call(
                "cudaEventDestroy",
                self._api("cudaEventDestroy")(event.native),
            )
        event._released = True

    def open_event(self, handle: bytes, device: CudaIpcDevice) -> CudaIpcOpenedEvent:
        owner_device_index, byte_length, raw = _decode_handle(
            handle, expected_kind=_HANDLE_EVENT
        )
        if byte_length != 0:
            raise CudaIpcRuntimeError("CUDA IPC event handle carries a byte length")
        with self._on_device(device.device_index, "open CUDA IPC event"):
            native = self._new_native_handle("cudaIpcEventHandle_t", raw)
            opened = self._call(
                "cudaIpcOpenEventHandle",
                self._api("cudaIpcOpenEventHandle")(native),
            )
        return CudaIpcOpenedEvent(
            native=opened,
            local_device=device,
            owner_device_index=owner_device_index,
        )

    def release_peer_event(self, event: CudaIpcOpenedEvent) -> None:
        if event._released:
            return
        with self._on_device(
            event.local_device.device_index, "destroy opened CUDA IPC event"
        ):
            self._call(
                "cudaEventDestroy opened CUDA IPC event",
                self._api("cudaEventDestroy")(event.native),
            )
        event._released = True

    def copy_to_peer(
        self,
        source: Any,
        destination: CudaIpcImportedMemory,
        byte_length: int,
        stream: Any,
    ) -> None:
        self._require_live_imported_memory(destination)
        source_device, source_address, source_bytes, contiguous = self._tensor_info(
            source, "inspect CUDA IPC send source"
        )
        if not contiguous:
            raise CudaIpcTensorError("CUDA IPC send source must be contiguous")
        stream_raw, stream_device = self._stream_info(stream, "CUDA IPC send stream")
        if destination.local_device.device_index != source_device:
            raise CudaIpcTensorError(
                "imported peer slot was opened on a different local device: "
                f"slot_device={destination.local_device.device_index}, "
                f"source_device={source_device}"
            )
        if stream_device != source_device:
            raise CudaIpcTensorError(
                "CUDA IPC send stream is on a different device: "
                f"stream_device={stream_device}, source_device={source_device}"
            )
        if byte_length <= 0 or byte_length > source_bytes:
            raise CudaIpcTensorError(
                "CUDA IPC send copy exceeds the source tensor: "
                f"byte_length={byte_length}, source_bytes={source_bytes}"
            )
        if byte_length > destination.byte_length:
            raise CudaIpcTensorError(
                "CUDA IPC send copy exceeds the peer slot: "
                f"byte_length={byte_length}, slot_bytes={destination.byte_length}"
            )
        with self._on_device(source_device, "enqueue CUDA IPC send copy"):
            self._call(
                "cudaMemcpyPeerAsync",
                self._api("cudaMemcpyPeerAsync")(
                    destination.address,
                    destination.owner_device_index,
                    source_address,
                    source_device,
                    byte_length,
                    stream_raw,
                ),
            )

    def copy_from_allocation(
        self,
        source: CudaIpcAllocation,
        destination: Any,
        byte_length: int,
        stream: Any,
    ) -> None:
        self._require_live_allocation(source)
        destination_device, destination_address, destination_bytes, contiguous = (
            self._tensor_info(destination, "inspect CUDA IPC receive destination")
        )
        if not contiguous:
            raise CudaIpcTensorError("CUDA IPC receive destination must be contiguous")
        stream_raw, stream_device = self._stream_info(stream, "CUDA IPC receive stream")
        if source.device.device_index != destination_device:
            raise CudaIpcTensorError(
                "CUDA IPC receive slot is on a different device: "
                f"slot_device={source.device.device_index}, "
                f"destination_device={destination_device}"
            )
        if stream_device != destination_device:
            raise CudaIpcTensorError(
                "CUDA IPC receive stream is on a different device: "
                f"stream_device={stream_device}, "
                f"destination_device={destination_device}"
            )
        if byte_length <= 0 or byte_length > source.byte_length:
            raise CudaIpcTensorError(
                "CUDA IPC receive copy exceeds the slot: "
                f"byte_length={byte_length}, slot_bytes={source.byte_length}"
            )
        if byte_length > destination_bytes:
            raise CudaIpcTensorError(
                "CUDA IPC receive copy exceeds the destination tensor: "
                f"byte_length={byte_length}, "
                f"destination_bytes={destination_bytes}"
            )
        kind = self._api_value("cudaMemcpyKind").cudaMemcpyDeviceToDevice
        with self._on_device(destination_device, "enqueue CUDA IPC receive copy"):
            self._call(
                "cudaMemcpyAsync",
                self._api("cudaMemcpyAsync")(
                    destination_address,
                    source.address,
                    byte_length,
                    kind,
                    stream_raw,
                ),
            )

    def record_local_event(self, event: CudaIpcEvent, stream: Any) -> None:
        self._require_live_event(event)
        stream_raw, stream_device = self._stream_info(
            stream, "CUDA IPC local event stream"
        )
        if stream_device != event.device.device_index:
            raise CudaIpcTensorError(
                "local CUDA IPC event and stream are on different devices: "
                f"event_device={event.device.device_index}, "
                f"stream_device={stream_device}"
            )
        with self._on_device(stream_device, "record CUDA IPC local event"):
            self._call(
                "cudaEventRecord",
                self._api("cudaEventRecord")(event.native, stream_raw),
            )

    def record_peer_event(self, event: CudaIpcOpenedEvent, stream: Any) -> None:
        self._require_live_opened_event(event)
        stream_raw, stream_device = self._stream_info(
            stream, "CUDA IPC peer event record stream"
        )
        if stream_device != event.local_device.device_index:
            raise CudaIpcTensorError(
                "opened CUDA IPC event and recording stream use different devices: "
                f"event_device={event.local_device.device_index}, "
                f"stream_device={stream_device}"
            )
        with self._on_device(stream_device, "record CUDA IPC peer event"):
            self._call(
                "cudaEventRecord for opened CUDA IPC event",
                self._api("cudaEventRecord")(event.native, stream_raw),
            )

    def wait_local_event(self, stream: Any, event: CudaIpcEvent) -> None:
        self._require_live_event(event)
        stream_raw, stream_device = self._stream_info(
            stream, "CUDA IPC local event wait stream"
        )
        if stream_device != event.device.device_index:
            raise CudaIpcTensorError(
                "local CUDA IPC event and wait stream are on different devices: "
                f"event_device={event.device.device_index}, "
                f"stream_device={stream_device}"
            )
        with self._on_device(stream_device, "wait on CUDA IPC local event"):
            self._call(
                "cudaStreamWaitEvent on local CUDA IPC event",
                self._api("cudaStreamWaitEvent")(stream_raw, event.native, 0),
            )

    def wait_peer_event(self, stream: Any, event: CudaIpcOpenedEvent) -> None:
        self._require_live_opened_event(event)
        stream_raw, stream_device = self._stream_info(
            stream, "CUDA IPC peer event wait stream"
        )
        if stream_device != event.local_device.device_index:
            raise CudaIpcTensorError(
                "opened CUDA IPC event and wait stream use different devices: "
                f"event_device={event.local_device.device_index}, "
                f"stream_device={stream_device}"
            )
        with self._on_device(stream_device, "wait on opened CUDA IPC event"):
            self._call(
                "cudaStreamWaitEvent on opened CUDA IPC event",
                self._api("cudaStreamWaitEvent")(stream_raw, event.native, 0),
            )

    def synchronize_local_event(self, event: CudaIpcEvent) -> None:
        self._require_live_event(event)
        with self._on_device(event.device.device_index, "synchronize CUDA IPC event"):
            self._call(
                "cudaEventSynchronize",
                self._api("cudaEventSynchronize")(event.native),
            )

    def synchronize_stream(self, stream: Any) -> None:
        stream_raw, stream_device = self._stream_info(
            stream, "CUDA IPC stream synchronization"
        )
        with self._on_device(stream_device, "synchronize CUDA IPC stream"):
            self._call(
                "cudaStreamSynchronize",
                self._api("cudaStreamSynchronize")(stream_raw),
            )

    @contextmanager
    def _on_device(self, device_index: int, operation: str) -> Iterator[None]:
        try:
            with self._device_context(device_index):
                yield
        except (CudaIpcRuntimeError, CudaIpcTensorError):
            raise
        except Exception as exc:
            raise CudaIpcRuntimeError(
                f"{operation} failed on CUDA device {device_index}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _api(self, name: str) -> Any:
        try:
            return getattr(self._runtime, name)
        except Exception as exc:
            raise CudaIpcRuntimeError(
                f"CUDA runtime binding does not expose {name}"
            ) from exc

    def _api_value(self, name: str) -> Any:
        try:
            return getattr(self._runtime, name)
        except Exception as exc:
            raise CudaIpcRuntimeError(
                f"CUDA runtime binding does not expose {name}"
            ) from exc

    def _call(self, operation: str, result: Any) -> Any:
        if isinstance(result, tuple):
            if not result:
                raise CudaIpcRuntimeError(
                    f"{operation} returned an empty CUDA binding result"
                )
            error = result[0]
            values = result[1:]
        else:
            error = result
            values = ()
        code = self._error_code(error, operation)
        if code != 0:
            detail = self._error_detail(error, code)
            raise CudaIpcRuntimeError(f"{operation} failed: {detail}")
        if not values:
            return None
        if len(values) == 1:
            return values[0]
        raise CudaIpcRuntimeError(
            f"{operation} returned {len(values)} unexpected values"
        )

    def _error_code(self, error: Any, operation: str) -> int:
        try:
            return int(error)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CudaIpcRuntimeError(
                f"{operation} returned a non-integral CUDA error value"
            ) from exc

    def _error_detail(self, error: Any, code: int) -> str:
        for method_name in ("cudaGetErrorName", "cudaGetErrorString"):
            try:
                result = getattr(self._runtime, method_name)(error)
                if not isinstance(result, tuple) or len(result) != 2:
                    continue
                if int(result[0]) != 0:
                    continue
                value = self._decode_cuda_text(result[1])
                if value:
                    return f"{value} ({code})"
            except Exception:
                continue
        return f"CUDA error {code}"

    @staticmethod
    def _decode_cuda_text(value: Any) -> str:
        if isinstance(value, bytes):
            return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")
        if isinstance(value, str):
            return value.split("\0", 1)[0]
        return str(value)

    def _native_handle_bytes(self, native: Any, *, operation: str) -> bytes:
        try:
            raw = ctypes.string_at(native.getPtr(), NATIVE_IPC_HANDLE_BYTES)
        except Exception as exc:
            raise CudaIpcRuntimeError(
                f"{operation} returned an unreadable native IPC handle"
            ) from exc
        if not isinstance(raw, bytes) or len(raw) != NATIVE_IPC_HANDLE_BYTES:
            raise CudaIpcRuntimeError(
                f"{operation} returned an unexpected native handle size"
            )
        return raw

    def _new_native_handle(self, type_name: str, raw: bytes) -> Any:
        try:
            native = self._api(type_name)()
            ctypes.memmove(native.getPtr(), raw, NATIVE_IPC_HANDLE_BYTES)
        except CudaIpcRuntimeError:
            raise
        except Exception as exc:
            raise CudaIpcRuntimeError(
                f"failed to construct {type_name} from an IPC handle"
            ) from exc
        return native

    @staticmethod
    def _tensor_info(tensor: Any, operation: str) -> tuple[int, int, int, bool]:
        try:
            if not bool(tensor.is_cuda):
                raise CudaIpcTensorError(
                    f"{operation} requires a CUDA tensor, received {tensor.device}"
                )
            device = tensor.device
            if getattr(device, "type", None) != "cuda":
                raise CudaIpcTensorError(
                    f"{operation} requires a CUDA tensor, received {device}"
                )
            device_index = getattr(device, "index", None)
            if not isinstance(device_index, int) or device_index < 0:
                raise CudaIpcTensorError(
                    f"{operation} requires a concrete CUDA device index"
                )
            pointer = int(tensor.data_ptr())
            if pointer <= 0:
                raise CudaIpcTensorError(f"{operation} received a null tensor pointer")
            byte_length = int(tensor.numel()) * int(tensor.element_size())
            contiguous = bool(tensor.is_contiguous())
        except CudaIpcTensorError:
            raise
        except Exception as exc:
            raise CudaIpcTensorError(
                f"{operation} failed: {type(exc).__name__}: {exc}"
            ) from exc
        return device_index, pointer, byte_length, contiguous

    @staticmethod
    def _stream_info(stream: Any, operation: str) -> tuple[int, int]:
        try:
            raw = int(stream.cuda_stream)
            device = stream.device
            if getattr(device, "type", None) != "cuda":
                raise CudaIpcTensorError(
                    f"{operation} requires a CUDA stream, received {device}"
                )
            device_index = getattr(device, "index", None)
            if not isinstance(device_index, int) or device_index < 0:
                raise CudaIpcTensorError(
                    f"{operation} requires a concrete CUDA device index"
                )
        except CudaIpcTensorError:
            raise
        except Exception as exc:
            raise CudaIpcTensorError(
                f"{operation} is not a usable torch.cuda.Stream: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        return raw, device_index

    @staticmethod
    def _require_live_allocation(allocation: CudaIpcAllocation) -> None:
        if allocation._released:
            raise CudaIpcRuntimeError("CUDA IPC allocation has already been released")

    @staticmethod
    def _require_live_imported_memory(memory: CudaIpcImportedMemory) -> None:
        if memory._released:
            raise CudaIpcRuntimeError(
                "imported CUDA IPC allocation has already been released"
            )

    @staticmethod
    def _require_live_event(event: CudaIpcEvent) -> None:
        if event._released:
            raise CudaIpcRuntimeError("CUDA IPC event has already been released")

    @staticmethod
    def _require_live_opened_event(event: CudaIpcOpenedEvent) -> None:
        if event._released:
            raise CudaIpcRuntimeError("opened CUDA IPC event has already been released")
