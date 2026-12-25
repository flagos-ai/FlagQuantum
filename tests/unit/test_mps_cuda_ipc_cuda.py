"""Fake-runtime contract tests for the CUDA IPC runtime adapter."""

from __future__ import annotations

# ruff: noqa: N802, N815
import ctypes
import importlib
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from flagquantum.runtime.executors.mps.cuda_ipc_cuda import (
    _HANDLE_EVENT,
    _HANDLE_MAGIC,
    _HANDLE_MEMORY,
    _HANDLE_STRUCT,
    _HANDLE_VERSION,
    NATIVE_IPC_HANDLE_BYTES,
    CudaIpcAllocation,
    CudaIpcCudaRuntime,
    CudaIpcImportedMemory,
    _decode_handle,
    _encode_handle,
)
from flagquantum.runtime.executors.mps.cuda_ipc_exchange import (
    CudaIpcDevice,
    CudaIpcRuntimeError,
    CudaIpcSupportError,
    CudaIpcTensorError,
    CudaIpcTensorMetadata,
)

pytestmark = pytest.mark.unit

_MISSING = object()


@dataclass(frozen=True)
class _FakeDevice:
    type: str
    index: int | None


@dataclass
class _FakeTensor:
    device: _FakeDevice
    pointer: int
    numel_value: int
    element_size_value: int
    contiguous: bool = True
    is_cuda: bool = True

    def data_ptr(self) -> int:
        return self.pointer

    def numel(self) -> int:
        return self.numel_value

    def element_size(self) -> int:
        return self.element_size_value

    def is_contiguous(self) -> bool:
        return self.contiguous


@dataclass(frozen=True)
class _FakeStream:
    cuda_stream: int
    device: _FakeDevice


@dataclass(frozen=True)
class _EventToken:
    identifier: int


@dataclass(frozen=True)
class _OpenedEventToken:
    identifier: int


class _NativeHandle:
    def __init__(self, raw: bytes = b"") -> None:
        if len(raw) > NATIVE_IPC_HANDLE_BYTES:
            raise ValueError("native handle payload is too long")
        padded = raw.ljust(NATIVE_IPC_HANDLE_BYTES, b"\0")
        self._buffer = ctypes.create_string_buffer(padded, NATIVE_IPC_HANDLE_BYTES)

    def getPtr(self) -> int:
        return ctypes.addressof(self._buffer)


def _native_bytes(native: Any) -> bytes:
    return ctypes.string_at(native.getPtr(), NATIVE_IPC_HANDLE_BYTES)


@dataclass(frozen=True)
class _Call:
    name: str
    args: tuple[Any, ...]
    device: int | None


@dataclass
class _FakeCudaRuntime:
    cudaEventInterprocess: int = 8
    cudaEventDisableTiming: int = 2
    cudaIpcMemLazyEnablePeerAccess: int = 1
    cudaMemcpyKind: Any = field(
        default_factory=lambda: SimpleNamespace(cudaMemcpyDeviceToDevice=3)
    )
    device_count: int = 4

    def __post_init__(self) -> None:
        self.current_device: int | None = None
        self.calls: list[_Call] = []
        self.failures: dict[str, int] = {}
        self.raised: dict[str, Exception] = {}
        self.error_names: dict[int, bytes] = {
            2: b"cudaErrorMemoryAllocation",
        }
        self.error_strings: dict[int, bytes] = {
            719: b"unspecified launch failure",
        }
        self._next_allocation = 0x100000
        self._next_mapping = 0x800000
        self._next_event = 100
        self.cudaIpcMemHandle_t = _NativeHandle
        self.cudaIpcEventHandle_t = _NativeHandle

    def _record(self, name: str, *args: Any) -> None:
        self.calls.append(_Call(name=name, args=args, device=self.current_device))

    def _error(self, name: str) -> int:
        exception = self.raised.get(name)
        if exception is not None:
            raise exception
        return self.failures.get(name, 0)

    def named(self, name: str) -> list[_Call]:
        return [call for call in self.calls if call.name == name]

    def cudaGetDeviceCount(self) -> tuple[int, ...]:
        self._record("cudaGetDeviceCount")
        error = self._error("cudaGetDeviceCount")
        if error:
            return (error,)
        return (0, self.device_count)

    def cudaMalloc(self, byte_length: int) -> tuple[int, ...]:
        self._record("cudaMalloc", byte_length)
        error = self._error("cudaMalloc")
        if error:
            return (error,)
        address = self._next_allocation
        self._next_allocation += 0x1000
        return (0, address)

    def cudaMemset(
        self,
        address: int,
        value: int,
        byte_length: int,
    ) -> tuple[int, ...]:
        self._record("cudaMemset", address, value, byte_length)
        error = self._error("cudaMemset")
        return (error,) if error else (0,)

    def cudaFree(self, address: int) -> tuple[int, ...]:
        self._record("cudaFree", address)
        error = self._error("cudaFree")
        return (error,) if error else (0,)

    def cudaIpcGetMemHandle(self, address: int) -> tuple[int, Any]:
        self._record("cudaIpcGetMemHandle", address)
        error = self._error("cudaIpcGetMemHandle")
        if error:
            return (error,)
        raw = struct.pack("!Q", address)
        return (0, self.cudaIpcMemHandle_t(raw))

    def cudaIpcOpenMemHandle(self, native: Any, flags: int) -> tuple[int, ...]:
        self._record("cudaIpcOpenMemHandle", _native_bytes(native), flags)
        error = self._error("cudaIpcOpenMemHandle")
        if error:
            return (error,)
        address = self._next_mapping
        self._next_mapping += 0x1000
        return (0, address)

    def cudaIpcCloseMemHandle(self, address: int) -> tuple[int, ...]:
        self._record("cudaIpcCloseMemHandle", address)
        error = self._error("cudaIpcCloseMemHandle")
        return (error,) if error else (0,)

    def cudaEventCreateWithFlags(self, flags: int) -> tuple[int, Any]:
        self._record("cudaEventCreateWithFlags", flags)
        error = self._error("cudaEventCreateWithFlags")
        if error:
            return (error,)
        token = _EventToken(identifier=self._next_event)
        self._next_event += 1
        return (0, token)

    def cudaIpcGetEventHandle(self, event: Any) -> tuple[int, Any]:
        self._record("cudaIpcGetEventHandle", event)
        error = self._error("cudaIpcGetEventHandle")
        if error:
            return (error,)
        raw = struct.pack("!I", event.identifier)
        return (0, self.cudaIpcEventHandle_t(raw))

    def cudaIpcOpenEventHandle(self, native: Any) -> tuple[int, Any]:
        payload = _native_bytes(native)
        identifier = struct.unpack("!I", payload[:4])[0]
        self._record("cudaIpcOpenEventHandle", payload)
        error = self._error("cudaIpcOpenEventHandle")
        if error:
            return (error,)
        return (0, _OpenedEventToken(identifier=identifier))

    def cudaEventDestroy(self, event: Any) -> tuple[int, ...]:
        self._record("cudaEventDestroy", event)
        error = self._error("cudaEventDestroy")
        return (error,) if error else (0,)

    def cudaMemcpyPeerAsync(
        self,
        destination: int,
        destination_device: int,
        source: int,
        source_device: int,
        byte_length: int,
        stream: int,
    ) -> tuple[int, ...]:
        self._record(
            "cudaMemcpyPeerAsync",
            destination,
            destination_device,
            source,
            source_device,
            byte_length,
            stream,
        )
        error = self._error("cudaMemcpyPeerAsync")
        return (error,) if error else (0,)

    def cudaMemcpyAsync(
        self,
        destination: int,
        source: int,
        byte_length: int,
        kind: Any,
        stream: int,
    ) -> tuple[int, ...]:
        self._record(
            "cudaMemcpyAsync",
            destination,
            source,
            byte_length,
            kind,
            stream,
        )
        error = self._error("cudaMemcpyAsync")
        return (error,) if error else (0,)

    def cudaEventRecord(self, event: Any, stream: int) -> tuple[int, ...]:
        self._record("cudaEventRecord", event, stream)
        error = self._error("cudaEventRecord")
        return (error,) if error else (0,)

    def cudaStreamWaitEvent(
        self, stream: int, event: Any, flags: int
    ) -> tuple[int, ...]:
        self._record("cudaStreamWaitEvent", stream, event, flags)
        error = self._error("cudaStreamWaitEvent")
        return (error,) if error else (0,)

    def cudaEventSynchronize(self, event: Any) -> tuple[int, ...]:
        self._record("cudaEventSynchronize", event)
        error = self._error("cudaEventSynchronize")
        return (error,) if error else (0,)

    def cudaStreamSynchronize(self, stream: int) -> tuple[int, ...]:
        self._record("cudaStreamSynchronize", stream)
        error = self._error("cudaStreamSynchronize")
        return (error,) if error else (0,)

    def cudaGetErrorName(self, error: int) -> tuple[int, ...]:
        name = self.error_names.get(int(error))
        if name is None:
            return (1,)
        return (0, name)

    def cudaGetErrorString(self, error: int) -> tuple[int, ...]:
        text = self.error_strings.get(int(error))
        if text is None:
            return (1,)
        return (0, text)


@dataclass(frozen=True)
class _DriverStream:
    raw: int


@dataclass(frozen=True)
class _DriverCall:
    name: str
    args: tuple[Any, ...]


@dataclass
class _FakeCudaDriver:
    streaming_memory_supported: int = 1
    wait_flag: int = 17
    write_flag: int = 23

    def __post_init__(self) -> None:
        self.calls: list[_DriverCall] = []
        self.stream_conversions = 0
        self.failures: dict[str, int] = {}
        self.CUdevice_attribute = SimpleNamespace(
            CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS=122
        )
        self.CUstreamWaitValue_flags = SimpleNamespace(
            CU_STREAM_WAIT_VALUE_GEQ=self.wait_flag
        )
        self.CUstreamWriteValue_flags = SimpleNamespace(
            CU_STREAM_WRITE_VALUE_DEFAULT=self.write_flag
        )

    def _record(self, name: str, *args: Any) -> tuple[int, ...]:
        self.calls.append(_DriverCall(name=name, args=args))
        error = self.failures.get(name, 0)
        return (error,)

    def CUstream(self, raw: int) -> _DriverStream:
        self.stream_conversions += 1
        return _DriverStream(raw=int(raw))

    def cuDeviceGet(self, device_index: int) -> tuple[int, int]:
        self.calls.append(_DriverCall("cuDeviceGet", (device_index,)))
        error = self.failures.get("cuDeviceGet", 0)
        if error:
            return (error, 0)
        return (0, 0x100 + device_index)

    def cuDeviceGetAttribute(
        self,
        attribute: int,
        device: int,
    ) -> tuple[int, int]:
        self.calls.append(
            _DriverCall(
                "cuDeviceGetAttribute",
                (attribute, device),
            )
        )
        error = self.failures.get("cuDeviceGetAttribute", 0)
        if error:
            return (error, 0)
        return (0, self.streaming_memory_supported)

    def cuStreamWaitValue64(
        self,
        stream: _DriverStream,
        address: int,
        value: int,
        flags: int,
    ) -> tuple[int, ...]:
        return self._record(
            "cuStreamWaitValue64",
            stream,
            address,
            value,
            flags,
        )

    def cuStreamWriteValue64(
        self,
        stream: _DriverStream,
        address: int,
        value: int,
        flags: int,
    ) -> tuple[int, ...]:
        return self._record(
            "cuStreamWriteValue64",
            stream,
            address,
            value,
            flags,
        )


class _DeviceContext:
    def __init__(self, runtime: _FakeCudaRuntime) -> None:
        self.runtime = runtime
        self.entered: list[int] = []

    @contextmanager
    def __call__(self, device_index: int) -> Iterator[None]:
        self.entered.append(device_index)
        previous = self.runtime.current_device
        self.runtime.current_device = device_index
        try:
            yield
        finally:
            self.runtime.current_device = previous


@dataclass
class _Harness:
    adapter: CudaIpcCudaRuntime
    runtime: _FakeCudaRuntime
    context: _DeviceContext

    def calls(self, name: str) -> list[_Call]:
        return self.runtime.named(name)

    def only(self, name: str) -> _Call:
        calls = self.calls(name)
        assert len(calls) == 1
        return calls[0]


@pytest.fixture
def harness() -> _Harness:
    runtime = _FakeCudaRuntime()
    context = _DeviceContext(runtime)
    adapter = CudaIpcCudaRuntime(
        cuda_runtime=runtime,
        device_context=context,
    )
    return _Harness(adapter=adapter, runtime=runtime, context=context)


def _cuda(index: int) -> _FakeDevice:
    return _FakeDevice(type="cuda", index=index)


def _tensor(
    device_index: int | None = 0,
    *,
    byte_length: int = 64,
    pointer: int = 0xA000,
    contiguous: bool = True,
) -> _FakeTensor:
    cuda = device_index is not None
    return _FakeTensor(
        device=_cuda(device_index) if cuda else _FakeDevice("cpu", None),
        pointer=pointer,
        numel_value=byte_length // 4,
        element_size_value=4,
        contiguous=contiguous,
        is_cuda=cuda,
    )


def _stream(device_index: int = 0, raw: int = 0xB000) -> _FakeStream:
    return _FakeStream(cuda_stream=raw, device=_cuda(device_index))


_LOCAL = CudaIpcDevice(participant="left", host_id="host-a", device_index=0)
_PEER = CudaIpcDevice(participant="right", host_id="host-a", device_index=1)


def test_allocate_uses_one_independent_cuda_malloc_per_slot(
    harness: _Harness,
) -> None:
    first = harness.adapter.allocate(_LOCAL, 128)
    second = harness.adapter.allocate(_LOCAL, 128)

    assert first.address != second.address
    assert (first.byte_length, second.byte_length) == (128, 128)
    assert harness.calls("cudaMalloc") == [
        _Call("cudaMalloc", (128,), 0),
        _Call("cudaMalloc", (128,), 0),
    ]
    assert harness.context.entered == [0, 0]
    assert harness.runtime.current_device is None


def test_allocation_handle_round_trip_preserves_owner_and_capacity(
    harness: _Harness,
) -> None:
    slot = harness.adapter.allocate(_LOCAL, 256)
    encoded = harness.adapter.export_allocation(slot)
    owner, byte_length, raw = _decode_handle(
        encoded,
        expected_kind=_HANDLE_MEMORY,
    )

    assert owner == _LOCAL.device_index
    assert byte_length == slot.byte_length
    assert raw == struct.pack("!Q", slot.address).ljust(
        NATIVE_IPC_HANDLE_BYTES,
        b"\0",
    )
    assert harness.only("cudaIpcGetMemHandle") == _Call(
        "cudaIpcGetMemHandle",
        (slot.address,),
        0,
    )


def test_import_maps_encoded_memory_handle_on_local_device(
    harness: _Harness,
) -> None:
    slot = harness.adapter.allocate(_LOCAL, 192)
    encoded = harness.adapter.export_allocation(slot)

    imported = harness.adapter.import_allocation(encoded, _PEER)

    assert isinstance(imported, CudaIpcImportedMemory)
    assert imported.address == 0x800000
    assert imported.local_device == _PEER
    assert imported.owner_device_index == _LOCAL.device_index
    assert imported.byte_length == 192
    raw = struct.pack("!Q", slot.address).ljust(NATIVE_IPC_HANDLE_BYTES, b"\0")
    assert harness.only("cudaIpcOpenMemHandle") == _Call(
        "cudaIpcOpenMemHandle",
        (raw, 1),
        1,
    )


def test_import_uses_peer_device_index_translated_for_this_process(
    harness: _Harness,
) -> None:
    slot = harness.adapter.allocate(_LOCAL, 192)
    encoded = harness.adapter.export_allocation(slot)

    imported = harness.adapter.import_allocation(
        encoded,
        _PEER,
        owner_device_index=7,
    )

    assert imported.local_device == _PEER
    assert imported.owner_device_index == 7
    assert imported.byte_length == 192


def test_allocation_release_is_idempotent_and_blocks_reuse(
    harness: _Harness,
) -> None:
    slot = harness.adapter.allocate(_LOCAL, 64)

    harness.adapter.release_allocation(slot)
    harness.adapter.release_allocation(slot)

    assert harness.calls("cudaFree") == [_Call("cudaFree", (slot.address,), 0)]
    with pytest.raises(CudaIpcRuntimeError, match="already been released"):
        harness.adapter.export_allocation(slot)
    with pytest.raises(CudaIpcRuntimeError, match="already been released"):
        harness.adapter.copy_from_allocation(
            slot,
            _tensor(0),
            64,
            _stream(0),
        )


def test_imported_allocation_release_is_idempotent_and_blocks_reuse(
    harness: _Harness,
) -> None:
    slot = harness.adapter.allocate(_LOCAL, 64)
    imported = harness.adapter.import_allocation(
        harness.adapter.export_allocation(slot),
        _PEER,
    )

    harness.adapter.release_imported_allocation(imported)
    harness.adapter.release_imported_allocation(imported)

    assert harness.calls("cudaIpcCloseMemHandle") == [
        _Call("cudaIpcCloseMemHandle", (0x800000,), 1)
    ]
    with pytest.raises(CudaIpcRuntimeError, match="already been released"):
        harness.adapter.copy_to_peer(
            _tensor(1),
            imported,
            64,
            _stream(1),
        )


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (
            lambda raw: b"BADMAGIC" + raw[8:],
            "invalid magic",
        ),
        (
            lambda raw: raw[:8] + struct.pack("!H", _HANDLE_VERSION + 1) + raw[10:],
            "unsupported CUDA IPC handle version",
        ),
        (
            lambda raw: raw[:11] + b"\x01" + raw[12:],
            "reserved bits",
        ),
        (
            lambda raw: _HANDLE_STRUCT.pack(
                _HANDLE_MAGIC,
                _HANDLE_VERSION,
                _HANDLE_MEMORY,
                0,
                0,
                0,
                b"\0" * NATIVE_IPC_HANDLE_BYTES,
            ),
            "zero byte length",
        ),
        (lambda raw: raw[:-1], "unexpected size"),
    ],
)
def test_malformed_memory_handles_fail_before_calling_cuda(
    harness: _Harness,
    mutate: Any,
    expected: str,
) -> None:
    valid = _encode_handle(
        b"M" * NATIVE_IPC_HANDLE_BYTES,
        kind=_HANDLE_MEMORY,
        device_index=0,
        byte_length=64,
    )

    with pytest.raises(CudaIpcRuntimeError, match=expected):
        harness.adapter.import_allocation(mutate(valid), _PEER)

    assert harness.runtime.calls == []


def test_handle_kind_must_match_operation(harness: _Harness) -> None:
    memory_handle = _encode_handle(
        b"M" * NATIVE_IPC_HANDLE_BYTES,
        kind=_HANDLE_MEMORY,
        device_index=0,
        byte_length=64,
    )
    event_handle = _encode_handle(
        b"E" * NATIVE_IPC_HANDLE_BYTES,
        kind=_HANDLE_EVENT,
        device_index=0,
        byte_length=0,
    )

    with pytest.raises(CudaIpcRuntimeError, match="unexpected CUDA IPC handle kind"):
        harness.adapter.open_event(memory_handle, _PEER)
    with pytest.raises(CudaIpcRuntimeError, match="unexpected CUDA IPC handle kind"):
        harness.adapter.import_allocation(event_handle, _PEER)
    assert harness.runtime.calls == []


def test_encoder_rejects_invalid_native_handle_and_fields(
    harness: _Harness,
) -> None:
    with pytest.raises(CudaIpcRuntimeError, match="unexpected size"):
        _encode_handle(
            b"x",
            kind=_HANDLE_MEMORY,
            device_index=0,
            byte_length=1,
        )
    with pytest.raises(CudaIpcRuntimeError, match="device index"):
        _encode_handle(
            b"x" * NATIVE_IPC_HANDLE_BYTES,
            kind=_HANDLE_MEMORY,
            device_index=-1,
            byte_length=1,
        )
    with pytest.raises(CudaIpcRuntimeError, match="device index"):
        _encode_handle(
            b"x" * NATIVE_IPC_HANDLE_BYTES,
            kind=_HANDLE_MEMORY,
            device_index=2**32,
            byte_length=1,
        )
    with pytest.raises(CudaIpcRuntimeError, match="size is out of range"):
        _encode_handle(
            b"x" * NATIVE_IPC_HANDLE_BYTES,
            kind=_HANDLE_MEMORY,
            device_index=0,
            byte_length=0,
        )
    with pytest.raises(CudaIpcRuntimeError, match="cannot carry a byte length"):
        _encode_handle(
            b"x" * NATIVE_IPC_HANDLE_BYTES,
            kind=_HANDLE_EVENT,
            device_index=0,
            byte_length=1,
        )


def test_validate_peer_queries_visibility_on_local_device(
    harness: _Harness,
) -> None:
    harness.adapter.validate_peer(_LOCAL, _PEER)

    assert harness.only("cudaGetDeviceCount") == _Call(
        "cudaGetDeviceCount",
        (),
        0,
    )
    assert harness.context.entered == [0]


def test_validate_peer_rejects_cross_host_and_duplicate_participant(
    harness: _Harness,
) -> None:
    cross_host = CudaIpcDevice(
        participant="right",
        host_id="host-b",
        device_index=1,
    )
    duplicate_participant = CudaIpcDevice(
        participant="left",
        host_id="host-a",
        device_index=1,
    )

    with pytest.raises(CudaIpcSupportError, match="same host"):
        harness.adapter.validate_peer(_LOCAL, cross_host)
    with pytest.raises(CudaIpcSupportError, match="distinct participant"):
        harness.adapter.validate_peer(_LOCAL, duplicate_participant)
    assert harness.runtime.calls == []


def test_validate_peer_rejects_unavailable_device_index(
    harness: _Harness,
) -> None:
    harness.runtime.device_count = 1

    with pytest.raises(CudaIpcSupportError, match="device index is unavailable"):
        harness.adapter.validate_peer(_LOCAL, _PEER)


def test_validate_peer_converts_capability_query_failure(
    harness: _Harness,
) -> None:
    harness.runtime.failures["cudaGetDeviceCount"] = 999

    with pytest.raises(CudaIpcSupportError, match="capability query failed") as info:
        harness.adapter.validate_peer(_LOCAL, _PEER)

    assert isinstance(info.value.__cause__, CudaIpcRuntimeError)


def test_tensor_metadata_inspects_without_calling_cuda(
    harness: _Harness,
) -> None:
    metadata = harness.adapter.tensor_metadata(_tensor(2, byte_length=160))

    assert metadata == CudaIpcTensorMetadata(
        device_index=2,
        contiguous=True,
        byte_length=160,
    )
    assert harness.runtime.calls == []


def test_event_round_trip_uses_interprocess_disable_timing_flags(
    harness: _Harness,
) -> None:
    event = harness.adapter.create_event(_LOCAL)
    encoded = harness.adapter.export_event(event)
    owner, byte_length, raw = _decode_handle(
        encoded,
        expected_kind=_HANDLE_EVENT,
    )
    opened = harness.adapter.open_event(encoded, _PEER)

    assert owner == 0
    assert byte_length == 0
    assert raw[:4] == struct.pack("!I", event.native.identifier)
    assert opened.owner_device_index == 0
    assert opened.local_device == _PEER
    assert opened.native == _OpenedEventToken(identifier=event.native.identifier)
    assert harness.only("cudaEventCreateWithFlags") == _Call(
        "cudaEventCreateWithFlags",
        (10,),
        0,
    )
    assert harness.only("cudaIpcOpenEventHandle").device == 1


def test_event_release_is_idempotent_for_local_and_opened_events(
    harness: _Harness,
) -> None:
    event = harness.adapter.create_event(_LOCAL)
    opened = harness.adapter.open_event(
        harness.adapter.export_event(event),
        _PEER,
    )

    harness.adapter.release_local_event(event)
    harness.adapter.release_local_event(event)
    harness.adapter.release_peer_event(opened)
    harness.adapter.release_peer_event(opened)

    assert harness.calls("cudaEventDestroy") == [
        _Call("cudaEventDestroy", (event.native,), 0),
        _Call("cudaEventDestroy", (opened.native,), 1),
    ]
    with pytest.raises(CudaIpcRuntimeError, match="already been released"):
        harness.adapter.export_event(event)
    with pytest.raises(CudaIpcRuntimeError, match="already been released"):
        harness.adapter.record_peer_event(opened, _stream(1))


def test_copy_to_peer_forwards_exact_peer_copy_and_device_order(
    harness: _Harness,
) -> None:
    source = _tensor(0, byte_length=256, pointer=0xA100)
    imported = CudaIpcImportedMemory(
        address=0x900000,
        local_device=_LOCAL,
        owner_device_index=1,
        byte_length=256,
    )
    stream = _stream(0, raw=0xB100)

    harness.adapter.copy_to_peer(source, imported, 192, stream)

    assert harness.only("cudaMemcpyPeerAsync") == _Call(
        "cudaMemcpyPeerAsync",
        (0x900000, 1, 0xA100, 0, 192, 0xB100),
        0,
    )
    assert harness.context.entered == [0]


def test_copy_from_allocation_uses_device_to_device_local_copy(
    harness: _Harness,
) -> None:
    slot = CudaIpcAllocation(
        address=0x400000,
        byte_length=256,
        device=_PEER,
    )
    destination = _tensor(1, byte_length=256, pointer=0xA200)
    stream = _stream(1, raw=0xB200)

    harness.adapter.copy_from_allocation(slot, destination, 192, stream)

    assert harness.only("cudaMemcpyAsync") == _Call(
        "cudaMemcpyAsync",
        (0xA200, 0x400000, 192, 3, 0xB200),
        1,
    )
    assert harness.context.entered == [1]


def test_local_and_opened_event_operations_use_declaring_device(
    harness: _Harness,
) -> None:
    local_event = harness.adapter.create_event(_LOCAL)
    opened_event = harness.adapter.open_event(
        harness.adapter.export_event(local_event),
        _PEER,
    )
    local_stream = _stream(0, raw=0xB300)
    peer_stream = _stream(1, raw=0xB400)

    harness.adapter.record_local_event(local_event, local_stream)
    harness.adapter.wait_local_event(local_stream, local_event)
    harness.adapter.synchronize_local_event(local_event)
    harness.adapter.record_peer_event(opened_event, peer_stream)
    harness.adapter.wait_peer_event(peer_stream, opened_event)
    harness.adapter.synchronize_stream(peer_stream)

    assert harness.calls("cudaEventRecord") == [
        _Call("cudaEventRecord", (local_event.native, 0xB300), 0),
        _Call("cudaEventRecord", (opened_event.native, 0xB400), 1),
    ]
    assert harness.calls("cudaStreamWaitEvent") == [
        _Call(
            "cudaStreamWaitEvent",
            (0xB300, local_event.native, 0),
            0,
        ),
        _Call(
            "cudaStreamWaitEvent",
            (0xB400, opened_event.native, 0),
            1,
        ),
    ]
    assert harness.calls("cudaEventSynchronize") == [
        _Call("cudaEventSynchronize", (local_event.native,), 0)
    ]
    assert harness.calls("cudaStreamSynchronize") == [
        _Call("cudaStreamSynchronize", (0xB400,), 1)
    ]


def test_event_operations_reject_mismatched_devices(
    harness: _Harness,
) -> None:
    local_event = harness.adapter.create_event(_LOCAL)
    opened_event = harness.adapter.open_event(
        harness.adapter.export_event(local_event),
        _PEER,
    )

    with pytest.raises(CudaIpcTensorError, match="different devices"):
        harness.adapter.record_local_event(local_event, _stream(1))
    with pytest.raises(CudaIpcTensorError, match="different devices"):
        harness.adapter.record_peer_event(opened_event, _stream(0))
    with pytest.raises(CudaIpcTensorError, match="different devices"):
        harness.adapter.wait_local_event(_stream(1), local_event)
    with pytest.raises(CudaIpcTensorError, match="different devices"):
        harness.adapter.wait_peer_event(_stream(0), opened_event)

    assert harness.calls("cudaEventRecord") == []
    assert harness.calls("cudaStreamWaitEvent") == []


def test_copy_to_peer_rejects_invalid_sources_streams_and_extents(
    harness: _Harness,
) -> None:
    imported = CudaIpcImportedMemory(
        address=0x900000,
        local_device=_LOCAL,
        owner_device_index=1,
        byte_length=128,
    )
    valid = _tensor(0)

    invalid_sources = [
        (_tensor(0, contiguous=False), "must be contiguous"),
        (_tensor(None), "requires a CUDA tensor"),
        (_tensor(0, pointer=0), "null tensor pointer"),
        (_tensor(1), "different local device"),
    ]
    for source, expected in invalid_sources:
        with pytest.raises(CudaIpcTensorError, match=expected):
            harness.adapter.copy_to_peer(source, imported, 64, _stream(0))

    with pytest.raises(CudaIpcTensorError, match="stream is on a different"):
        harness.adapter.copy_to_peer(valid, imported, 64, _stream(1))
    with pytest.raises(CudaIpcTensorError, match="exceeds the source tensor"):
        harness.adapter.copy_to_peer(valid, imported, 0, _stream(0))
    with pytest.raises(CudaIpcTensorError, match="exceeds the source tensor"):
        harness.adapter.copy_to_peer(valid, imported, 65, _stream(0))

    smaller = CudaIpcImportedMemory(
        address=0x900000,
        local_device=_LOCAL,
        owner_device_index=1,
        byte_length=32,
    )
    with pytest.raises(CudaIpcTensorError, match="exceeds the peer slot"):
        harness.adapter.copy_to_peer(valid, smaller, 64, _stream(0))
    assert harness.calls("cudaMemcpyPeerAsync") == []


def test_copy_from_allocation_rejects_invalid_destinations_and_extents(
    harness: _Harness,
) -> None:
    slot = CudaIpcAllocation(
        address=0x400000,
        byte_length=128,
        device=_PEER,
    )
    valid = _tensor(1)

    invalid_destinations = [
        (_tensor(1, contiguous=False), "must be contiguous"),
        (_tensor(None), "requires a CUDA tensor"),
        (_tensor(1, pointer=0), "null tensor pointer"),
        (_tensor(0), "slot is on a different device"),
    ]
    for destination, expected in invalid_destinations:
        with pytest.raises(CudaIpcTensorError, match=expected):
            harness.adapter.copy_from_allocation(
                slot,
                destination,
                64,
                _stream(1),
            )

    with pytest.raises(CudaIpcTensorError, match="stream is on a different"):
        harness.adapter.copy_from_allocation(slot, valid, 64, _stream(0))
    with pytest.raises(CudaIpcTensorError, match="exceeds the slot"):
        harness.adapter.copy_from_allocation(slot, valid, 0, _stream(1))
    with pytest.raises(CudaIpcTensorError, match="exceeds the slot"):
        harness.adapter.copy_from_allocation(slot, valid, 129, _stream(1))

    small_destination = _tensor(1, byte_length=32)
    with pytest.raises(CudaIpcTensorError, match="exceeds the destination"):
        harness.adapter.copy_from_allocation(
            slot,
            small_destination,
            64,
            _stream(1),
        )
    assert harness.calls("cudaMemcpyAsync") == []


def test_cuda_failure_uses_error_name_and_restores_device_context(
    harness: _Harness,
) -> None:
    harness.runtime.failures["cudaMalloc"] = 2

    with pytest.raises(
        CudaIpcRuntimeError,
        match=r"cudaMalloc.*cudaErrorMemoryAllocation \(2\)",
    ):
        harness.adapter.allocate(_LOCAL, 64)

    assert harness.runtime.current_device is None
    assert harness.context.entered == [0]


def test_cuda_failure_falls_back_to_error_string(
    harness: _Harness,
) -> None:
    slot = CudaIpcAllocation(
        address=0x400000,
        byte_length=64,
        device=_LOCAL,
    )
    harness.runtime.failures["cudaMemcpyAsync"] = 719

    with pytest.raises(
        CudaIpcRuntimeError,
        match=r"unspecified launch failure \(719\)",
    ):
        harness.adapter.copy_from_allocation(
            slot,
            _tensor(0),
            64,
            _stream(0),
        )


def test_bare_integer_cuda_error_is_converted(harness: _Harness) -> None:
    def fail_malloc(byte_length: int) -> int:
        del byte_length
        return 2

    harness.runtime.cudaMalloc = fail_malloc

    with pytest.raises(
        CudaIpcRuntimeError,
        match=r"cudaMalloc.*cudaErrorMemoryAllocation \(2\)",
    ):
        harness.adapter.allocate(_LOCAL, 64)


def test_runtime_exception_is_converted_and_retry_remains_possible(
    harness: _Harness,
) -> None:
    slot = harness.adapter.allocate(_LOCAL, 64)
    harness.runtime.raised["cudaFree"] = OSError("driver channel lost")

    with pytest.raises(
        CudaIpcRuntimeError,
        match="driver channel lost",
    ) as info:
        harness.adapter.release_allocation(slot)

    assert isinstance(info.value.__cause__, OSError)
    assert not slot._released
    assert harness.runtime.current_device is None

    del harness.runtime.raised["cudaFree"]
    harness.adapter.release_allocation(slot)
    assert slot._released
    assert len(harness.calls("cudaFree")) == 2


def test_missing_optional_cuda_bindings_report_unsupported_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_import(name: str) -> Any:
        raise ImportError(f"{name} is unavailable")

    monkeypatch.setattr(importlib, "import_module", fail_import)

    with pytest.raises(CudaIpcSupportError, match="cuda.bindings.runtime"):
        CudaIpcCudaRuntime()


def _signal_adapter(
    harness: _Harness,
    driver: _FakeCudaDriver,
) -> CudaIpcCudaRuntime:
    return CudaIpcCudaRuntime(
        cuda_runtime=harness.runtime,
        cuda_driver=driver,
        device_context=harness.context,
    )


def test_stream_signal_capability_probe_is_cached_per_device(
    harness: _Harness,
) -> None:
    driver = _FakeCudaDriver()
    adapter = _signal_adapter(harness, driver)

    assert adapter.supports_stream_memory_signals(_LOCAL)
    assert adapter.supports_stream_memory_signals(_LOCAL)

    assert driver.calls == [
        _DriverCall("cuDeviceGet", (0,)),
        _DriverCall("cuDeviceGetAttribute", (122, 0x100)),
    ]


def test_stream_signal_capability_rejects_unsupported_device(
    harness: _Harness,
) -> None:
    driver = _FakeCudaDriver(streaming_memory_supported=0)
    adapter = _signal_adapter(harness, driver)

    assert not adapter.supports_stream_memory_signals(_LOCAL)
    assert not adapter.supports_stream_memory_signals(_LOCAL)
    assert len(driver.calls) == 2


def test_stream_signal_capability_rejects_missing_driver_symbol(
    harness: _Harness,
) -> None:
    driver = _FakeCudaDriver()
    driver.cuStreamWaitValue64 = None  # type: ignore[method-assign]
    adapter = _signal_adapter(harness, driver)

    assert not adapter.supports_stream_memory_signals(_LOCAL)
    assert driver.calls == []


def test_stream_signal_capability_handles_missing_driver_bindings(
    harness: _Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_load() -> Any:
        raise CudaIpcSupportError("cuda.bindings.driver is unavailable")

    monkeypatch.setattr(
        "flagquantum.runtime.executors.mps.cuda_ipc_cuda._load_cuda_driver",
        fail_load,
    )
    adapter = CudaIpcCudaRuntime(
        cuda_runtime=harness.runtime,
        device_context=harness.context,
    )

    assert not adapter.supports_stream_memory_signals(_LOCAL)
    with pytest.raises(CudaIpcSupportError, match="cuda.bindings.driver"):
        adapter.wait_stream_value64(_stream(), 0x1000, 1)


def test_initialize_stream_signal_zeros_the_allocation_on_its_device(
    harness: _Harness,
) -> None:
    slot = harness.adapter.allocate(_LOCAL, 128)

    harness.adapter.initialize_stream_signal(slot)

    assert harness.calls("cudaMemset") == [
        _Call("cudaMemset", (slot.address, 0, 128), 0)
    ]
    assert harness.context.entered == [0, 0]

    short = CudaIpcAllocation(
        address=0x200000,
        byte_length=8,
        device=_LOCAL,
    )
    with pytest.raises(CudaIpcRuntimeError, match="at least 16 bytes"):
        harness.adapter.initialize_stream_signal(short)

    harness.adapter.release_allocation(slot)
    with pytest.raises(CudaIpcRuntimeError, match="already been released"):
        harness.adapter.initialize_stream_signal(slot)


def test_stream_memory_address_maps_ready_and_free_words_for_both_owners(
    harness: _Harness,
) -> None:
    local = CudaIpcAllocation(
        address=0x400000,
        byte_length=32,
        device=_LOCAL,
    )
    imported = CudaIpcImportedMemory(
        address=0x900000,
        local_device=_LOCAL,
        owner_device_index=1,
        byte_length=32,
    )

    assert harness.adapter.stream_memory_address(local, 0) == 0x400000
    assert harness.adapter.stream_memory_address(local, 1) == 0x400008
    assert harness.adapter.stream_memory_address(imported, 0) == 0x900000
    assert harness.adapter.stream_memory_address(imported, 1) == 0x900008

    for invalid in (-1, 2, True):
        with pytest.raises(CudaIpcRuntimeError, match="index must be 0 or 1"):
            harness.adapter.stream_memory_address(local, invalid)

    local._released = True
    imported._released = True
    with pytest.raises(CudaIpcRuntimeError, match="already been released"):
        harness.adapter.stream_memory_address(local, 0)
    with pytest.raises(CudaIpcRuntimeError, match="already been released"):
        harness.adapter.stream_memory_address(imported, 0)


def test_stream_value64_wait_and_write_use_driver_flags_and_device_context(
    harness: _Harness,
) -> None:
    driver = _FakeCudaDriver()
    adapter = _signal_adapter(harness, driver)
    stream = _stream(0, raw=0xB100)

    adapter.wait_stream_value64(stream, 0x123456789ABCDEF0, 7)
    adapter.write_stream_value64(stream, 0x123456789ABCDEF0, 9)

    assert driver.calls == [
        _DriverCall(
            "cuStreamWaitValue64",
            (_DriverStream(0xB100), 0x123456789ABCDEF0, 7, 17),
        ),
        _DriverCall(
            "cuStreamWriteValue64",
            (_DriverStream(0xB100), 0x123456789ABCDEF0, 9, 23),
        ),
    ]
    assert harness.context.entered == [0, 0]
    assert harness.runtime.current_device is None
    assert driver.stream_conversions == 1


def test_stream_value64_reuses_stream_metadata_and_driver_wrapper(
    harness: _Harness,
) -> None:
    driver = _FakeCudaDriver()
    adapter = _signal_adapter(harness, driver)

    class CountingStream:
        def __init__(self) -> None:
            self._raw = 0xC300
            self.device = _FakeDevice("cuda", 0)
            self.cuda_stream_reads = 0

        @property
        def cuda_stream(self) -> int:
            self.cuda_stream_reads += 1
            return self._raw

    stream = CountingStream()
    for value in range(1, 5):
        adapter.wait_stream_value64(stream, 0x1234, value)
        adapter.write_stream_value64(stream, 0x1234, value)

    assert stream.cuda_stream_reads == 1
    assert driver.stream_conversions == 1
    assert len(driver.calls) == 8
    assert {call.args[0] for call in driver.calls} == {_DriverStream(0xC300)}


@pytest.mark.parametrize(
    ("address", "value"),
    [
        (0, 0),
        (-1, 0),
        (1 << 64, 0),
        (True, 0),
        (0x1000, -1),
        (0x1000, 1 << 63),
        (0x1000, True),
    ],
)
def test_stream_value64_operations_reject_out_of_range_arguments(
    harness: _Harness,
    address: Any,
    value: Any,
) -> None:
    driver = _FakeCudaDriver()
    adapter = _signal_adapter(harness, driver)

    with pytest.raises(CudaIpcRuntimeError, match="unsigned 64-bit"):
        adapter.wait_stream_value64(_stream(), address, value)
    with pytest.raises(CudaIpcRuntimeError, match="unsigned 64-bit"):
        adapter.write_stream_value64(_stream(), address, value)

    assert driver.calls == []
    assert harness.runtime.calls == []
