"""Built-in PyTorch CPU and CUDA compute runtimes."""

from __future__ import annotations

import ctypes
import os
import sys
from _thread import LockType
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter
from typing import Any, Protocol, cast

import torch

from .contracts import (
    MemorySnapshot,
    PlatformDevice,
    PlatformIdentity,
)


def _sysconf_bytes(page_count_name: str) -> int | None:
    """Return one POSIX page count in bytes when the host exposes it."""

    try:
        pages = int(os.sysconf(page_count_name))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, TypeError, ValueError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return pages * page_size


def _darwin_available_memory_bytes() -> int | None:
    """Read reclaimable host pages through the stable Mach host API."""

    if sys.platform != "darwin":
        return None

    natural = ctypes.c_uint32
    counter = ctypes.c_uint64

    class _VMStatistics64(ctypes.Structure):
        _fields_ = [
            ("free_count", natural),
            ("active_count", natural),
            ("inactive_count", natural),
            ("wire_count", natural),
            ("zero_fill_count", counter),
            ("reactivations", counter),
            ("pageins", counter),
            ("pageouts", counter),
            ("faults", counter),
            ("cow_faults", counter),
            ("lookups", counter),
            ("hits", counter),
            ("purges", counter),
            ("purgeable_count", natural),
            ("speculative_count", natural),
            ("decompressions", counter),
            ("compressions", counter),
            ("swapins", counter),
            ("swapouts", counter),
            ("compressor_page_count", natural),
            ("throttled_count", natural),
            ("external_page_count", natural),
            ("internal_page_count", natural),
            ("total_uncompressed_pages_in_compressor", counter),
        ]

    try:
        system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        system.mach_host_self.restype = natural
        host = system.mach_host_self()
        page_size = natural()
        if system.host_page_size(host, ctypes.byref(page_size)) != 0:
            return None
        statistics = _VMStatistics64()
        count = natural(ctypes.sizeof(statistics) // ctypes.sizeof(ctypes.c_int))
        status = system.host_statistics64(
            host,
            4,  # HOST_VM_INFO64
            ctypes.cast(ctypes.byref(statistics), ctypes.POINTER(ctypes.c_int)),
            ctypes.byref(count),
        )
    except (AttributeError, OSError):
        return None
    if status != 0 or page_size.value <= 0:
        return None
    # Inactive pages are reclaimable without swapping. Speculative pages are
    # already included in free_count by the Mach contract.
    pages = int(statistics.free_count) + int(statistics.inactive_count)
    return pages * int(page_size.value)


def _file_integer(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        value = int(raw)
    except (OSError, ValueError):
        return None
    return value if value >= 0 else None


def _cgroup_memory_snapshot(root: Path = Path("/sys/fs/cgroup")) -> MemorySnapshot:
    """Return the active Linux container limit without assuming cgroup v1 or v2."""

    limit_path = root / "memory.max"
    usage_path = root / "memory.current"
    if not limit_path.exists():
        limit_path = root / "memory" / "memory.limit_in_bytes"
        usage_path = root / "memory" / "memory.usage_in_bytes"
    limit = _file_integer(limit_path)
    usage = _file_integer(usage_path)
    if limit is None or limit == 0:
        return MemorySnapshot()
    available = None if usage is None else max(0, limit - usage)
    return MemorySnapshot(free_bytes=available, total_bytes=limit)


def _minimum_known(*values: int | None) -> int | None:
    known = tuple(value for value in values if value is not None)
    return min(known) if known else None


def _host_memory_snapshot() -> MemorySnapshot:
    """Return dependency-free physical-memory facts for CPU planning."""

    total = _sysconf_bytes("SC_PHYS_PAGES")
    available = _sysconf_bytes("SC_AVPHYS_PAGES")
    if available is None:
        available = _darwin_available_memory_bytes()
    if sys.platform.startswith("linux"):
        cgroup = _cgroup_memory_snapshot()
        total = _minimum_known(total, cgroup.total_bytes)
        available = _minimum_known(available, cgroup.free_bytes)
    return MemorySnapshot(free_bytes=available, total_bytes=total)


class _CUDAStreamFactory(Protocol):
    """Typed constructor boundary for PyTorch's CUDA stream class."""

    def __call__(self, *, device: torch.device, priority: int) -> torch.cuda.Stream: ...


class _CPUEvent:
    """Minimal host event used only by the portable CPU platform."""

    def __init__(self) -> None:
        self._recorded_at: float | None = None

    def record(self) -> None:
        self._recorded_at = perf_counter()

    def synchronize(self) -> None:
        return None

    def elapsed_time(self, end_event: "_CPUEvent") -> float:
        if self._recorded_at is None or end_event._recorded_at is None:
            raise RuntimeError("both CPU events must be recorded before timing")
        return (end_event._recorded_at - self._recorded_at) * 1000.0


class CPUPlatformRuntime:
    name = "pytorch_cpu"
    device_type = "cpu"
    optional_dependency: str | None = None

    def installed(self) -> bool:
        return True

    def activated(self) -> bool:
        return True

    def activate(self) -> None:
        return None

    def is_available(self) -> bool:
        return True

    def devices(self) -> tuple[PlatformDevice, ...]:
        return (
            PlatformDevice(
                device_type="cpu",
                index=None,
                name="CPU",
                provider=self.name,
            ),
        )

    def discover(self) -> tuple[PlatformDevice, ...]:
        return self.devices()

    def synchronize(self, device: torch.device) -> None:
        if device.type != "cpu":
            raise ValueError(f"CPU platform cannot synchronize {device}")

    def memory_snapshot(self, device: torch.device) -> MemorySnapshot:
        if device.type != "cpu":
            raise ValueError(f"CPU platform cannot inspect {device}")
        return _host_memory_snapshot()

    def stream(self, device: torch.device, priority: int = 0) -> object:
        if device.type != "cpu":
            raise ValueError(f"CPU platform cannot create a stream for {device}")
        return nullcontext()

    def event(self, device: torch.device) -> _CPUEvent:
        if device.type != "cpu":
            raise ValueError(f"CPU platform cannot create an event for {device}")
        return _CPUEvent()

    def rng_state(self, device: torch.device) -> torch.Tensor:
        if device.type != "cpu":
            raise ValueError(f"CPU platform cannot read RNG state for {device}")
        return torch.random.get_rng_state()

    def restore_rng_state(self, device: torch.device, state: torch.Tensor) -> None:
        if device.type != "cpu":
            raise ValueError(f"CPU platform cannot restore RNG state for {device}")
        torch.random.set_rng_state(state)

    def profiler_metadata(self, device: torch.device) -> dict[str, object]:
        if device.type != "cpu":
            raise ValueError(f"CPU platform cannot profile {device}")
        return {"platform": self.name, "device": str(device), "device_type": "cpu"}

    def identity(self) -> PlatformIdentity:
        return PlatformIdentity(
            provider=self.name,
            device_type=self.device_type,
            torch_version=str(torch.__version__),
        )


class CUDAPlatformRuntime:
    name = "pytorch_cuda"
    device_type = "cuda"
    optional_dependency: str | None = None

    def installed(self) -> bool:
        return hasattr(torch, "cuda")

    def activated(self) -> bool:
        return self.installed()

    def activate(self) -> None:
        return None

    def is_available(self) -> bool:
        return bool(self.installed() and torch.cuda.is_available())

    def has_device_index(self, index: int) -> bool:
        """Validate a logical index without enumerating names or querying memory."""
        return 0 <= index < torch.cuda.device_count()

    def devices(self) -> tuple[PlatformDevice, ...]:
        if not self.is_available():
            return ()
        devices: list[PlatformDevice] = []
        for index in range(torch.cuda.device_count()):
            memory = None
            try:
                memory = int(torch.cuda.get_device_properties(index).total_memory)
            except (AssertionError, RuntimeError):
                pass
            devices.append(
                PlatformDevice(
                    device_type="cuda",
                    index=index,
                    name=str(torch.cuda.get_device_name(index)),
                    provider=self.name,
                    memory_bytes=memory,
                )
            )
        return tuple(devices)

    def discover(self) -> tuple[PlatformDevice, ...]:
        return self.devices()

    def synchronize(self, device: torch.device) -> None:
        if device.type != "cuda":
            raise ValueError(f"CUDA platform cannot synchronize {device}")
        torch.cuda.synchronize(device)

    def memory_snapshot(self, device: torch.device) -> MemorySnapshot:
        if device.type != "cuda":
            raise ValueError(f"CUDA platform cannot inspect {device}")
        free = total = None
        try:
            free, total = (int(value) for value in torch.cuda.mem_get_info(device))
        except (AssertionError, RuntimeError):
            pass
        return MemorySnapshot(
            allocated_bytes=int(torch.cuda.memory_allocated(device)),
            reserved_bytes=int(torch.cuda.memory_reserved(device)),
            free_bytes=free,
            total_bytes=total,
        )

    def stream(self, device: torch.device, priority: int = 0) -> torch.cuda.Stream:
        if device.type != "cuda":
            raise ValueError(f"CUDA platform cannot create a stream for {device}")
        create_stream: _CUDAStreamFactory = torch.cuda.Stream
        return create_stream(device=device, priority=priority)

    def event(self, device: torch.device) -> torch.cuda.Event:
        if device.type != "cuda":
            raise ValueError(f"CUDA platform cannot create an event for {device}")
        with torch.cuda.device(device):
            create_event: Callable[[], torch.cuda.Event] = torch.cuda.Event
            return create_event()

    def rng_state(self, device: torch.device) -> torch.Tensor:
        if device.type != "cuda":
            raise ValueError(f"CUDA platform cannot read RNG state for {device}")
        return torch.cuda.get_rng_state(device)

    def restore_rng_state(self, device: torch.device, state: torch.Tensor) -> None:
        if device.type != "cuda":
            raise ValueError(f"CUDA platform cannot restore RNG state for {device}")
        torch.cuda.set_rng_state(state, device)

    def profiler_metadata(self, device: torch.device) -> dict[str, object]:
        if device.type != "cuda":
            raise ValueError(f"CUDA platform cannot profile {device}")
        identity = self.identity().to_dict()
        identity.update({"device": str(device), "device_index": device.index})
        return identity

    def identity(self) -> PlatformIdentity:
        return PlatformIdentity(
            provider=self.name,
            device_type=self.device_type,
            torch_version=str(torch.__version__),
            provider_version=getattr(torch.version, "cuda", None),
            vendor="nvidia",
        )


__all__ = ("CPUPlatformRuntime", "CUDAPlatformRuntime")


_CUDA_GRAPH_PAGEABLE_COPY = (
    "Cannot copy between CPU and CUDA tensors during CUDA graph capture "
    "unless the CPU tensor is pinned."
)


def cuda_device_count() -> int:
    """Return the visible CUDA device count through the platform adapter."""
    count_devices: Callable[[], int] = torch.cuda.device_count
    return count_devices()


def cuda_is_available() -> bool:
    """Return whether PyTorch reports an available CUDA runtime."""
    check: Callable[[], bool] = torch.cuda.is_available
    return bool(check())


def cuda_has_compile_kernel() -> bool:
    """Return whether PyTorch exposes its NVRTC kernel compiler."""
    return hasattr(torch.cuda, "_compile_kernel")


def cuda_compile_kernel(source: str, name: str) -> Any:
    """Compile a CUDA source string through PyTorch's NVRTC compiler."""
    return torch.cuda._compile_kernel(source, name)


def cuda_device_properties(device: torch.device | int) -> Any:
    """Return PyTorch device properties for a visible CUDA device."""
    properties: Any = torch.cuda.get_device_properties(device)
    return properties


def cuda_current_device() -> int:
    raw = getattr(torch._C, "_cuda_getDevice", None)
    if raw is not None:
        try:
            return int(raw())
        except (AttributeError, RuntimeError, TypeError):
            pass
    return int(torch.cuda.current_device())


def cuda_set_device(device: torch.device | int) -> None:
    torch.cuda.set_device(device)


@contextmanager
def cuda_device(device: torch.device | int) -> Iterator[None]:
    with torch.cuda.device(device):
        yield


def cuda_synchronize(device: torch.device | int) -> None:
    torch.cuda.synchronize(device)


def cuda_device_capability(device: torch.device | int) -> tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(device)
    return int(major), int(minor)


def _can_prepare_cuda(index: int) -> bool:
    return (
        not torch.cuda.memory_reserved(index)
        and not torch.cuda.is_current_stream_capturing()
    )


def start_cuda_context(device: str) -> Thread | None:
    """Overlap first context creation with planning on an explicit CUDA route."""
    try:
        target = torch.device(device)
        if target.type != "cuda":
            return None
        initialized: Callable[[], bool] = torch.cuda.is_initialized
        cold = not initialized()
        if cold:
            # The caller's implicit device cannot be inferred by another thread.
            if target.index is None or torch.version.cuda is None:
                return None
            current = target.index
        else:
            current = torch.cuda.current_device()
            if target.index not in (None, current) or not _can_prepare_cuda(current):
                return None
    except (ValueError, RuntimeError, AssertionError):
        return None

    def prepare() -> None:
        try:
            if cold and (
                not torch.cuda.is_available()
                or torch.cuda.current_device() != current
                or not _can_prepare_cuda(current)
            ):
                return
            torch.empty(1, dtype=torch.uint8, device=torch.device("cuda", current))
        except (RuntimeError, AssertionError):
            # The normal execution path owns device and memory diagnostics.
            return

    worker = Thread(target=prepare, name="FlagQuantum-CUDA")
    try:
        worker.start()
    except RuntimeError:
        return None
    return worker


def current_cuda_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def cuda_free_bytes(device: torch.device) -> int:
    """Query free driver memory without counting allocator reservations."""
    return int(torch.cuda.mem_get_info(device)[0])


def cuda_can_isolate_warmup() -> bool:
    """Private CUDA pools require the native caching allocator."""
    return (
        hasattr(torch.cuda, "MemPool")
        and hasattr(torch.cuda, "use_mem_pool")
        and torch.cuda.memory.get_allocator_backend() == "native"
    )


def cuda_warmup_pool(device: torch.device) -> AbstractContextManager[None]:
    """Release warmup scratch before capture without flushing unrelated caches."""
    return torch.cuda.use_mem_pool(torch.cuda.MemPool(), device=device)


CUDAEvent = torch.cuda.Event
CUDAStream = torch.cuda.Stream


class _EventFactory(Protocol):
    def __call__(self, *, enable_timing: bool = False) -> CUDAEvent: ...


def cuda_create_stream(device: torch.device, *, priority: int = 0) -> CUDAStream:
    """Create one CUDA stream through the platform adapter."""
    create_stream: _CUDAStreamFactory = torch.cuda.Stream
    return create_stream(device=device, priority=priority)


def cuda_timing_event() -> CUDAEvent:
    create_event: _EventFactory = torch.cuda.Event
    return create_event(enable_timing=True)


def record_cuda_event(event: CUDAEvent, stream: CUDAStream) -> None:
    record: Callable[[CUDAStream], None] = event.record
    record(stream)


@contextmanager
def cuda_graph_device(device: torch.device, message: str) -> Iterator[None]:
    """Select the graph device and reject nested CUDA capture."""
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(message)
        yield


@contextmanager
def cuda_warmup_stream(stream: CUDAStream) -> Iterator[None]:
    stream.wait_stream(torch.cuda.current_stream(stream.device))
    with torch.cuda.stream(stream):
        yield


def cuda_current_stream(device: torch.device | None = None) -> torch.cuda.Stream:
    if device is None:
        return torch.cuda.current_stream()
    return torch.cuda.current_stream(device)


def cuda_stream_is_capturing(device: torch.device) -> bool:
    index = device.index
    raw = getattr(torch._C, "_cuda_isCurrentStreamCapturing", None)
    if index is not None and raw is not None and cuda_current_device() == index:
        try:
            return bool(raw())
        except (AttributeError, RuntimeError, TypeError):
            pass
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def cuda_device_context(device: torch.device) -> AbstractContextManager[None]:
    """Select the PyTorch device for a direct accelerator operation."""
    make_context: Callable[[torch.device], AbstractContextManager[None]] = (
        torch.cuda.device
    )
    return make_context(device)


def cuda_stream_context(stream: Any) -> AbstractContextManager[None]:
    """Select a PyTorch CUDA stream for a scoped launch sequence."""
    make_context: Callable[[Any], AbstractContextManager[None]] = torch.cuda.stream
    return make_context(stream)


def cuda_graph_context(graph: Any, stream: Any) -> AbstractContextManager[None]:
    """Capture operations into a CUDA graph on the selected stream."""
    make_context: Callable[..., AbstractContextManager[None]] = torch.cuda.graph
    return make_context(graph, stream=stream)


def create_cuda_graph() -> Any:
    """Construct one reusable CUDA graph through the platform adapter."""
    create_graph: Callable[[], Any] = torch.cuda.CUDAGraph
    return create_graph()


def cuda_stream_handle(stream: Any) -> int:
    """Return the raw stream handle expected by native decoder kernels."""
    return int(stream.cuda_stream)


def cuda_current_stream_handle(device: torch.device) -> int:
    """Return the current stream handle expected by native decoder kernels."""
    index = device.index if device.index is not None else cuda_current_device()
    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if raw is not None:
        try:
            return int(raw(index))
        except (AttributeError, RuntimeError, TypeError):
            pass
    return cuda_stream_handle(cuda_current_stream(device))


def cuda_replay_stream_state(device: torch.device) -> tuple[int, bool, int]:
    """Return one consistent device/capture/handle snapshot for graph replay."""
    current = cuda_current_device()
    index = device.index if device.index is not None else current
    if current != index:
        # The caller has already rejected a mismatched device. Avoid querying
        # capture state or a stream handle that it will not consume.
        return current, False, 0
    raw_capturing = getattr(torch._C, "_cuda_isCurrentStreamCapturing", None)
    capturing = False
    if raw_capturing is not None:
        try:
            capturing = bool(raw_capturing())
        except (AttributeError, RuntimeError, TypeError):
            capturing = bool(torch.cuda.is_current_stream_capturing())
    else:
        capturing = bool(torch.cuda.is_current_stream_capturing())
    if capturing:
        return current, True, 0
    raw_handle = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if raw_handle is not None:
        try:
            return current, False, int(raw_handle(index))
        except (AttributeError, RuntimeError, TypeError):
            pass
    return current, False, cuda_stream_handle(cuda_current_stream(device))


_cuda_stream_write_failed = False


@lru_cache(maxsize=1)
def _cuda_stream_write_value64() -> Callable[..., int] | None:
    """Load the CUDA 13 stream-memory-op ABI, with the legacy symbol fallback."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    for name in ("cuStreamWriteValue64_v2", "cuStreamWriteValue64"):
        try:
            writer = getattr(driver, name)
        except AttributeError:
            continue
        writer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint,
        ]
        writer.restype = ctypes.c_int
        return cast(Callable[..., int], writer)
    return None


def cuda_write_pointer_async(
    slot: torch.Tensor, value: int, stream_handle: int
) -> bool:
    """Write one aligned pointer slot on a stream, or return False to fall back."""
    global _cuda_stream_write_failed
    if (
        _cuda_stream_write_failed
        or not slot.is_cuda
        or slot.dtype != torch.int64
        or slot.numel() != 1
        or not slot.is_contiguous()
    ):
        return False
    pointer = slot.data_ptr()
    if pointer & 7 or slot.device.index != cuda_current_device():
        return False
    target = int(value)
    if target < 0 or target >= 1 << 64:
        return False
    writer = _cuda_stream_write_value64()
    if writer is None:
        return False
    result = int(
        writer(
            ctypes.c_void_p(int(stream_handle)),
            ctypes.c_uint64(pointer),
            ctypes.c_uint64(target),
            0,
        )
    )
    if result != 0:
        # A valid slot on the active device cannot recover from an unsupported
        # stream operation, so keep later calls on the PyTorch fallback.
        _cuda_stream_write_failed = True
        return False
    return True


def cuda_event_query(event: Any) -> bool:
    """Return whether a CUDA event has completed."""
    query: Callable[[], bool] = event.query
    return query()


def cuda_event_record(event: Any, stream: Any) -> None:
    """Record a CUDA event on a stream."""
    record: Callable[[Any], None] = event.record
    record(stream)


@dataclass
class CUDAGraphReplay:
    graph: torch.cuda.CUDAGraph
    stream: torch.cuda.Stream
    output: torch.Tensor
    _origin: torch.cuda.Stream | None = field(default=None, repr=False, compare=False)
    _lock: LockType = field(default_factory=Lock, init=False, repr=False, compare=False)
    _pending_private: bool = field(default=False, init=False, repr=False, compare=False)
    _completion: torch.cuda.Event | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def replay(
        self,
        *,
        upload: tuple[torch.Tensor, torch.Tensor] | None = None,
        contiguous: bool = False,
    ) -> torch.Tensor:
        """Serialize input writes, launch and clone without exposing graph storage."""
        caller = torch.cuda.current_stream(self.output.device)
        with self._lock:
            if (
                upload is not None
                and self._origin is not None
                and caller == self._origin
                and torch.cuda.current_device() == self.output.device.index
            ):
                if self._completion is None:
                    create_event: _EventFactory = torch.cuda.Event
                    self._completion = create_event()
                if self._pending_private:
                    caller.wait_stream(self.stream)
                    self._pending_private = False
                if upload[1].is_cuda:
                    upload[1].record_stream(caller)
                try:
                    return self._launch(upload, contiguous)
                finally:
                    # Order reuse of the capture pool and any later private
                    # launch after the clone, including on an exceptional exit.
                    record_cuda_event(self._completion, caller)
                    self.stream.wait_event(self._completion)

            self._pending_private = True
            if upload is not None and upload[1].is_cuda:
                self.stream.wait_stream(caller)
                upload[1].record_stream(self.stream)
            if torch.cuda.current_device() == self.output.device.index:
                torch.cuda.set_stream(self.stream)
                try:
                    result = self._launch(upload, contiguous)
                finally:
                    torch.cuda.set_stream(caller)
            else:
                with torch.cuda.stream(self.stream):
                    result = self._launch(upload, contiguous)
            caller.wait_stream(self.stream)
            result.record_stream(caller)
            return result

    def _launch(
        self,
        upload: tuple[torch.Tensor, torch.Tensor] | None,
        contiguous: bool = False,
    ) -> torch.Tensor:
        if upload is not None:
            destination, source = upload
            destination.copy_(source, non_blocking=True)
        self.graph.replay()
        if contiguous:
            return self.output.clone(memory_format=torch.contiguous_format)
        return self.output.clone()


@contextmanager
def _capture_warmed_graph(graph: torch.cuda.CUDAGraph) -> Iterator[None]:
    """Use the current private stream without flushing unrelated allocator caches."""
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        yield
    finally:
        graph.capture_end()


def capture_cuda_graph(
    device: torch.device,
    inputs: Iterable[torch.Tensor],
    execute: Callable[[], torch.Tensor],
    *,
    warmed: bool = False,
) -> CUDAGraphReplay | None:
    """Capture execution or return None after a verified recoverable refusal."""
    with torch.cuda.device(device):
        create_stream: _CUDAStreamFactory = torch.cuda.Stream
        stream = create_stream(device=device, priority=0)
        origin = cuda_current_stream(device)
        stream.wait_stream(origin)
        for tensor in inputs:
            tensor.record_stream(stream)
        graph = torch.cuda.CUDAGraph()
        failure = None
        output = None
        # Restore the caller stream even if capture_end raises.
        with torch.cuda.stream(stream):
            try:
                context = (
                    _capture_warmed_graph(graph)
                    if warmed
                    else torch.cuda.graph(
                        graph, stream=stream, capture_error_mode="thread_local"
                    )
                )
                with context:
                    try:
                        output = execute()
                    except RuntimeError as error:
                        failure = error
            except RuntimeError as cleanup_error:
                if failure is not None:
                    raise failure from cleanup_error
                raise
            if failure is not None:
                if not str(failure).startswith(_CUDA_GRAPH_PAGEABLE_COPY):
                    raise failure
                try:
                    still_capturing = torch.cuda.is_current_stream_capturing()
                    if not still_capturing:
                        stream.synchronize()
                except RuntimeError as health_error:
                    raise failure from health_error
                if still_capturing:
                    raise failure
                failure.__traceback__ = None
                return None
    assert output is not None
    return CUDAGraphReplay(graph, stream, output, _origin=origin if warmed else None)
