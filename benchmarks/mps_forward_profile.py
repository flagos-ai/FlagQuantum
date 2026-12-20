#!/usr/bin/env python3
"""Profile FlagQuantum MPS pure-forward stages and session-level variance.

This diagnostic complements ``mps_forward_cuquantum.py``. It keeps the same
gate construction and timing boundaries, then adds:

* CUDA-event stage timing around planning, vacuum initialization, gate
  construction, one-site application, two-site contraction, factorization, and
  canonicalization;
* factorization method/driver/shape counts;
* a ``torch.profiler`` CPU/CUDA pass for host launch and synchronization
  hotspots;
* CUDA allocator peaks and lightweight NVML/CPU telemetry;
* an independent-process variance mode for session-level outliers.

The output is local non-release diagnostic evidence. It does not establish
distributed scalability or training performance.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

_BENCHMARK_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCHMARK_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_BENCHMARK_DIR))
from mps_forward_cuquantum import (  # noqa: E402
    _build_gate_specs,
    _build_prebuilt_circuit,
    _build_symbolic_circuit,
    _materialize_gate_matrices,
)

PROFILE_SCHEMA = "flagquantum.benchmark.mps_forward_profile.v1"
VARIANCE_SCHEMA = "flagquantum.benchmark.mps_forward_variance.v1"
DEFAULT_BACKEND_SEQUENCE = ("fq-eager", "fq-triton", "fq-eager")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(float(value) for value in values)
    mean = statistics.fmean(ordered)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p90": _percentile(ordered, 0.9),
        "max": ordered[-1],
        "mean": mean,
        "stdev": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
    }


def _relative_range(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    low = min(values)
    high = max(values)
    mean = statistics.fmean(values)
    if mean == 0.0:
        return None
    return (high - low) / mean


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _GpuMonitor:
    """Low-overhead NVML sampling through libnvidia-ml."""

    def __init__(self, device_index: int, interval_seconds: float = 0.025) -> None:
        self.device_index = int(device_index)
        self.interval_seconds = float(interval_seconds)
        self.available = False
        self.error: str | None = None
        self._lib: Any = None
        self._handle: Any = None
        self._samples: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            lib.nvmlInit_v2.argtypes = []
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetClockInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_uint),
            ]
            lib.nvmlDeviceGetClockInfo.restype = ctypes.c_int
            lib.nvmlDeviceGetTemperature.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_uint),
            ]
            lib.nvmlDeviceGetTemperature.restype = ctypes.c_int
            lib.nvmlDeviceGetPowerUsage.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint),
            ]
            lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
            lib.nvmlDeviceGetUtilizationRates.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_NvmlUtilization),
            ]
            lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
            lib.nvmlDeviceGetMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_NvmlMemory),
            ]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
            if int(lib.nvmlInit_v2()) != 0:
                raise RuntimeError("nvmlInit_v2 failed")
            handle = ctypes.c_void_p()
            if (
                int(
                    lib.nvmlDeviceGetHandleByIndex_v2(
                        self.device_index, ctypes.byref(handle)
                    )
                )
                != 0
            ):
                raise RuntimeError("nvmlDeviceGetHandleByIndex_v2 failed")
            self._lib = lib
            self._handle = handle
            self.available = True
        except Exception as exc:  # pragma: no cover - hardware dependent
            self.error = f"{type(exc).__name__}: {exc}"

    def _uint_query(
        self, function: str, *arguments: Any
    ) -> float | None:
        if not self.available:
            return None
        value = ctypes.c_uint()
        try:
            status = int(
                getattr(self._lib, function)(
                    self._handle, *arguments, ctypes.byref(value)
                )
            )
        except Exception:
            return None
        return float(value.value) if status == 0 else None

    def snapshot(self) -> dict[str, Any]:
        result: dict[str, Any] = {"timestamp": time.perf_counter()}
        if not self.available:
            return result
        sm_clock = ctypes.c_uint()
        graphics_clock = ctypes.c_uint()
        temperature = ctypes.c_uint()
        power_mw = ctypes.c_uint()
        utilization = _NvmlUtilization()
        memory = _NvmlMemory()
        if int(
            self._lib.nvmlDeviceGetClockInfo(
                self._handle, 1, ctypes.byref(sm_clock)
            )
        ) == 0:
            result["clock_sm_mhz"] = float(sm_clock.value)
        if int(
            self._lib.nvmlDeviceGetClockInfo(
                self._handle, 0, ctypes.byref(graphics_clock)
            )
        ) == 0:
            result["clock_graphics_mhz"] = float(graphics_clock.value)
        if int(
            self._lib.nvmlDeviceGetTemperature(
                self._handle, 0, ctypes.byref(temperature)
            )
        ) == 0:
            result["temperature_c"] = float(temperature.value)
        if int(
            self._lib.nvmlDeviceGetPowerUsage(
                self._handle, ctypes.byref(power_mw)
            )
        ) == 0:
            result["power_w"] = float(power_mw.value) / 1000.0
        if int(
            self._lib.nvmlDeviceGetUtilizationRates(
                self._handle, ctypes.byref(utilization)
            )
        ) == 0:
            result["gpu_utilization_pct"] = float(utilization.gpu)
            result["memory_utilization_pct"] = float(utilization.memory)
        if int(
            self._lib.nvmlDeviceGetMemoryInfo(
                self._handle, ctypes.byref(memory)
            )
        ) == 0:
            result["memory_used_mib"] = float(memory.used) / (1024.0**2)
            result["memory_total_mib"] = float(memory.total) / (1024.0**2)
        return result

    def _run(self) -> None:
        while not self._stop.is_set():
            sample = self.snapshot()
            with self._lock:
                self._samples.append(sample)
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("GPU monitor is already running")
        self._samples = [self.snapshot()]
        if self.available:
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._run, name="mps-profile-nvml", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        self._samples.append(self.snapshot())
        if self.available:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass

    def interval_summary(
        self, started: float, finished: float
    ) -> dict[str, Any]:
        with self._lock:
            points = [
                sample
                for sample in self._samples
                if started <= float(sample["timestamp"]) <= finished
            ]
        result: dict[str, Any] = {"sample_count": len(points)}
        fields = (
            "clock_sm_mhz",
            "clock_graphics_mhz",
            "temperature_c",
            "power_w",
            "gpu_utilization_pct",
            "memory_utilization_pct",
            "memory_used_mib",
        )
        for field in fields:
            values = [
                float(point[field])
                for point in points
                if field in point
            ]
            if values:
                result[field] = _summary(values)
        return result

    def overall_summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
        result: dict[str, Any] = {
            "available": self.available,
            "error": self.error,
            "sample_count": len(samples),
        }
        fields = (
            "clock_sm_mhz",
            "clock_graphics_mhz",
            "temperature_c",
            "power_w",
            "gpu_utilization_pct",
            "memory_utilization_pct",
            "memory_used_mib",
        )
        for field in fields:
            values = [
                float(sample[field])
                for sample in samples
                if field in sample
            ]
            if values:
                result[field] = _summary(values)
        return result


def _read_cgroup_cpu_stats() -> dict[str, int]:
    for path_text in (
        "/sys/fs/cgroup/cpu.stat",
        "/sys/fs/cgroup/cpu/cpu.stat",
    ):
        path = Path(path_text)
        if not path.exists():
            continue
        result: dict[str, int] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[1].isdigit():
                result[fields[0]] = int(fields[1])
        if result:
            return result
    return {}


def _cpu_frequencies_mhz() -> list[float]:
    path = Path("/proc/cpuinfo")
    if not path.exists():
        return []
    values: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("cpu MHz") and ":" in line:
            try:
                values.append(float(line.split(":", 1)[1].strip()))
            except ValueError:
                continue
    return values


def _host_snapshot() -> dict[str, Any]:
    frequencies = _cpu_frequencies_mhz()
    affinity = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None
    )
    return {
        "loadavg": list(os.getloadavg()),
        "affinity_cpu_count": affinity,
        "cpu_mhz": _summary(frequencies),
        "cgroup_cpu_stat": _read_cgroup_cpu_stats(),
    }


def _counter_delta(
    before: Mapping[str, int], after: Mapping[str, int]
) -> dict[str, int]:
    keys = set(before).intersection(after)
    return {
        key: int(after[key] - before[key])
        for key in sorted(keys)
        if int(after[key] - before[key]) != 0
    }


def _gpu_identity(device_index: int) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device_index)
    uuid = getattr(properties, "uuid", None)
    return {
        "name": str(properties.name),
        "uuid": None if uuid is None else str(uuid),
        "total_memory_mib": float(properties.total_memory) / (1024.0**2),
    }


def _environment(device_index: int) -> dict[str, Any]:
    import flagquantum

    package_root = Path(flagquantum.__file__).resolve().parent
    source_files = (
        "simulation/mps/entrypoints.py",
        "simulation/mps/local.py",
        "simulation/mps/state.py",
        "simulation/mps/models.py",
        "simulation/mps/factorization.py",
        "simulation/mps/canonical.py",
    )
    source_hashes = {}
    for relative_path in source_files:
        path = package_root / relative_path
        source_hashes[relative_path] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if path.exists()
            else None
        )

    def package_version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": package_version("triton"),
        "cuquantum": package_version("cuquantum-python-cu13")
        or package_version("cuquantum-python"),
        "flagquantum": str(Path(flagquantum.__file__).resolve()),
        "flagquantum_source_sha256": source_hashes,
        "gpu": _gpu_identity(device_index),
        "cpu_count": os.cpu_count(),
        "affinity_cpu_count": (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "FQ_TRITON_MPS_ONE_SITE",
                "FQ_TRITON_MPS_TWO_SITE",
                "FQ_MPS_SPATIAL_BUCKET",
            )
        },
    }


def _set_backend(backend: str) -> None:
    if backend == "fq-eager":
        value = "0"
    elif backend == "fq-triton":
        value = "1"
    else:
        raise ValueError(f"unsupported FlagQuantum backend {backend!r}")
    os.environ["FQ_TRITON_MPS_ONE_SITE"] = value
    os.environ["FQ_TRITON_MPS_TWO_SITE"] = value


@dataclass(frozen=True)
class _Inputs:
    gates: tuple[Any, ...]
    circuit: Any
    matrices: tuple[torch.Tensor, ...] | None


def _build_inputs(
    *,
    family: str,
    n_qubits: int,
    depth: int,
    gate_construction: str,
    device: torch.device,
) -> _Inputs:
    gates = tuple(_build_gate_specs(n_qubits, depth, family=family))
    if gate_construction == "prebuilt":
        matrices = tuple(_materialize_gate_matrices(gates, device=device))
        circuit = _build_prebuilt_circuit(
            n_qubits, gates, matrices, device=device
        )
    elif gate_construction == "public":
        matrices = None
        circuit = _build_symbolic_circuit(n_qubits, gates, device=device)
    else:
        raise ValueError(
            f"unsupported gate construction {gate_construction!r}"
        )
    return _Inputs(gates=gates, circuit=circuit, matrices=matrices)


def _allocator_snapshot(device_index: int) -> dict[str, int]:
    stats = torch.cuda.memory_stats(device_index)
    keys = (
        "allocation.all.allocated",
        "allocation.all.freed",
        "segment.all.allocated",
        "segment.all.freed",
        "num_alloc_retries",
        "num_ooms",
    )
    return {
        key: int(stats.get(key, 0))
        for key in keys
    }


def _state_metadata(state: Any) -> dict[str, Any]:
    return {
        "bond_dims": [int(value) for value in state.bond_dims],
        "bond_dim_max": int(state.max_bond),
        "eager_two_site_regions": int(state.eager_two_site_regions),
        "parameter_count": int(state.parameter_count),
        "spatial_two_site_bucket_count": int(
            state.spatial_two_site_bucket_count
        ),
        "spatial_two_site_bucketed_gate_count": int(
            state.spatial_two_site_bucketed_gate_count
        ),
        "triton_one_site_regions": int(state.triton_one_site_regions),
        "triton_two_site_regions": int(state.triton_two_site_regions),
        "truncation_error_count": len(state.truncation_errors),
        "fixed_rank_qr_regions": int(state.fixed_rank_qr_regions),
    }


def _execute_once(
    circuit: Any,
    *,
    n_qubits: int,
    max_bond: int,
    device: torch.device,
    device_index: int,
) -> Any:
    import flagquantum.simulation.mps as fqmps

    with torch.no_grad():
        state = fqmps.run_mps(
            circuit,
            device=device,
            dtype=torch.complex64,
            max_bond=max_bond,
            cutoff=0.0,
        )
        torch.cuda.synchronize(device_index)
    return state


def _measure_sample(
    circuit: Any,
    *,
    n_qubits: int,
    max_bond: int,
    device: torch.device,
    device_index: int,
    gpu_monitor: _GpuMonitor,
) -> dict[str, Any]:
    torch.cuda.synchronize(device_index)
    torch.cuda.reset_peak_memory_stats(device_index)
    allocator_before = _allocator_snapshot(device_index)
    started = time.perf_counter()
    cpu_started = time.process_time()
    state = _execute_once(
        circuit,
        n_qubits=n_qubits,
        max_bond=max_bond,
        device=device,
        device_index=device_index,
    )
    finished = time.perf_counter()
    cpu_seconds = time.process_time() - cpu_started
    allocator_after = _allocator_snapshot(device_index)
    peak_allocated = int(torch.cuda.max_memory_allocated(device_index))
    peak_reserved = int(torch.cuda.max_memory_reserved(device_index))
    allocated = int(torch.cuda.memory_allocated(device_index))
    reserved = int(torch.cuda.memory_reserved(device_index))
    metadata = _state_metadata(state)
    cleanup_started = time.perf_counter_ns()
    del state
    cleanup_seconds = (time.perf_counter_ns() - cleanup_started) / 1e9
    elapsed = finished - started
    return {
        "allocator_delta": _counter_delta(
            allocator_before, allocator_after
        ),
        "cleanup_host_seconds": cleanup_seconds,
        "gpu": gpu_monitor.interval_summary(started, finished),
        "metadata": metadata,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "allocated_after_run_bytes": allocated,
        "reserved_after_run_bytes": reserved,
        "process_cpu_seconds": cpu_seconds,
        "process_cpu_fraction": (
            cpu_seconds / elapsed if elapsed > 0.0 else None
        ),
        "seconds": elapsed,
    }


def _measure_cold(
    circuit: Any,
    *,
    n_qubits: int,
    max_bond: int,
    device: torch.device,
    device_index: int,
    gpu_monitor: _GpuMonitor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import flagquantum.simulation.mps.models as models_module

    raw_compile = models_module.CompiledMPSProgram.__dict__["compile"]
    bound_compile = raw_compile.__get__(
        None, models_module.CompiledMPSProgram
    )
    compile_state = {"calls": 0, "seconds": 0.0}

    def wrapped_compile(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter_ns()
        try:
            return bound_compile(*args, **kwargs)
        finally:
            compile_state["calls"] += 1
            compile_state["seconds"] += (
                time.perf_counter_ns() - started
            ) / 1e9

    models_module.CompiledMPSProgram.compile = staticmethod(
        wrapped_compile
    )
    try:
        sample = _measure_sample(
            circuit,
            n_qubits=n_qubits,
            max_bond=max_bond,
            device=device,
            device_index=device_index,
            gpu_monitor=gpu_monitor,
        )
    finally:
        models_module.CompiledMPSProgram.compile = raw_compile
    return sample, dict(compile_state)


@dataclass
class _HookRecord:
    category: str
    host_ns: int
    start_event: Any | None
    end_event: Any | None
    record_id: int
    parent_id: int | None


class _ProfileHooks:
    """Temporary wrappers that add CUDA events or profiler annotations."""

    def __init__(self, mode: str) -> None:
        if mode not in {"events", "annotations"}:
            raise ValueError(mode)
        self.mode = mode
        self.records: list[_HookRecord] = []
        self.shape_stats: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.driver_counts: Counter[tuple[str, tuple[int, ...]]] = Counter()
        self._last_driver: str | None = None
        self._restorers: list[Callable[[], None]] = []
        self._record_stack: list[int] = []
        self._next_record_id = 0

    def _wrap(
        self,
        original: Callable[..., Any],
        category: str,
        *,
        gpu: bool = True,
        after: Callable[[tuple[Any, ...], Mapping[str, Any], Any], None]
        | None = None,
    ) -> Callable[..., Any]:
        mode = self.mode
        records = self.records

        if mode == "events":

            def wrapped_events(
                *args: Any, **kwargs: Any
            ) -> Any:
                record_id = self._next_record_id
                self._next_record_id += 1
                parent_id = (
                    self._record_stack[-1]
                    if self._record_stack
                    else None
                )
                self._record_stack.append(record_id)
                start_event = (
                    torch.cuda.Event(enable_timing=True) if gpu else None
                )
                end_event = (
                    torch.cuda.Event(enable_timing=True) if gpu else None
                )
                if start_event is not None:
                    start_event.record()
                started = time.perf_counter_ns()
                try:
                    result = original(*args, **kwargs)
                    if after is not None:
                        after(args, kwargs, result)
                    return result
                finally:
                    self._record_stack.pop()
                    host_ns = time.perf_counter_ns() - started
                    if end_event is not None:
                        end_event.record()
                    records.append(
                        _HookRecord(
                            category=category,
                            host_ns=host_ns,
                            start_event=start_event,
                            end_event=end_event,
                            record_id=record_id,
                            parent_id=parent_id,
                        )
                    )

            return wrapped_events

        from torch.profiler import record_function

        def wrapped_annotations(
            *args: Any, **kwargs: Any
        ) -> Any:
            record_id = self._next_record_id
            self._next_record_id += 1
            parent_id = (
                self._record_stack[-1]
                if self._record_stack
                else None
            )
            self._record_stack.append(record_id)
            started = time.perf_counter_ns()
            try:
                with record_function(
                    f"flagquantum::profile::{category}"
                ):
                    result = original(*args, **kwargs)
                    if after is not None:
                        after(args, kwargs, result)
                    return result
            finally:
                self._record_stack.pop()
                records.append(
                    _HookRecord(
                        category=category,
                        host_ns=time.perf_counter_ns() - started,
                        start_event=None,
                        end_event=None,
                        record_id=record_id,
                        parent_id=parent_id,
                    )
                )

        return wrapped_annotations

    def _replace_module(
        self,
        module: Any,
        attribute: str,
        wrapped: Callable[..., Any],
    ) -> None:
        original = getattr(module, attribute)
        setattr(module, attribute, wrapped)
        self._restorers.append(
            lambda: setattr(module, attribute, original)
        )

    def _replace_method(
        self,
        cls: type[Any],
        attribute: str,
        wrapped: Callable[..., Any],
    ) -> None:
        original = cls.__dict__[attribute]
        setattr(cls, attribute, wrapped)
        self._restorers.append(
            lambda: setattr(cls, attribute, original)
        )

    def _replace_classmethod(
        self,
        cls: type[Any],
        attribute: str,
        wrapped: Callable[..., Any],
    ) -> None:
        original = cls.__dict__[attribute]
        bound = original.__get__(None, cls)
        setattr(cls, attribute, staticmethod(wrapped(bound)))
        self._restorers.append(
            lambda: setattr(cls, attribute, original)
        )

    def _record_single_shape(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        result: Any,
    ) -> None:
        matrix = args[0] if args else kwargs["matrix"]
        info = result[2]
        method = str(info["method"])
        driver = (
            self._last_driver
            if method == "svd" and self._last_driver is not None
            else "torch_qr"
        )
        key = (
            "single",
            method,
            driver,
            int(matrix.shape[-2]),
            int(matrix.shape[-1]),
            int(matrix.shape[0]),
        )
        row = self.shape_stats.setdefault(
            key,
            {
                "calls": 0,
                "ranks": Counter(),
                "original_ranks": Counter(),
            },
        )
        row["calls"] += 1
        row["ranks"][int(info["rank"])] += 1
        row["original_ranks"][int(info["original_rank"])] += 1

    def _record_bucket_shape(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        result: Any,
    ) -> None:
        matrices = args[0] if args else kwargs["matrices"]
        methods = {str(item[2]["method"]) for item in result}
        method = "+".join(sorted(methods))
        driver = (
            self._last_driver
            if "svd" in methods and self._last_driver is not None
            else "torch_qr"
        )
        key = (
            "bucket",
            method,
            driver,
            int(matrices.shape[-2]),
            int(matrices.shape[-1]),
            int(matrices.shape[1]),
        )
        row = self.shape_stats.setdefault(
            key,
            {
                "calls": 0,
                "ranks": Counter(),
                "original_ranks": Counter(),
            },
        )
        row["calls"] += 1
        for item in result:
            row["ranks"][int(item[2]["rank"])] += 1
            row["original_ranks"][int(item[2]["original_rank"])] += 1

    def install(self) -> None:
        import flagquantum.simulation.mps.entrypoints as entrypoints_module
        import flagquantum.simulation.mps.factorization as factorization_module
        import flagquantum.simulation.mps.local as local_module
        import flagquantum.simulation.mps.models as models_module
        import flagquantum.simulation.mps.state as state_module

        original_cuda_factorization = (
            factorization_module._cuda_factorization
        )

        def wrapped_cuda_factorization(
            matrix: torch.Tensor,
            *,
            driver: str | None,
            rank_limit: int | None = None,
        ) -> Any:
            resolved = driver
            if (
                matrix.is_cuda
                and driver == "auto"
            ):
                resolved = (
                    factorization_module._auto_cuda_factorization_driver(
                        matrix
                    )
                )
            self._last_driver = str(resolved)
            self.driver_counts[
                (
                    str(resolved),
                    tuple(int(value) for value in matrix.shape),
                )
            ] += 1
            return original_cuda_factorization(
                matrix,
                driver=driver,
                rank_limit=rank_limit,
            )

        factorization_module._cuda_factorization = (
            wrapped_cuda_factorization
        )
        self._restorers.append(
            lambda: setattr(
                factorization_module,
                "_cuda_factorization",
                original_cuda_factorization,
            )
        )

        self._replace_module(
            entrypoints_module,
            "run_local_mps",
            self._wrap(
                entrypoints_module.run_local_mps, "run_local_mps"
            ),
        )
        self._replace_module(
            local_module,
            "gate_matrix",
            self._wrap(local_module.gate_matrix, "gate_construction"),
        )
        self._replace_module(
            state_module,
            "_apply_mps_one_site",
            self._wrap(
                state_module._apply_mps_one_site,
                "one_site_contraction",
            ),
        )
        self._replace_module(
            state_module,
            "_split_pair_matrix",
            self._wrap(
                state_module._split_pair_matrix,
                "factorization_single",
                after=self._record_single_shape,
            ),
        )
        self._replace_module(
            state_module,
            "_split_pair_matrix_bucket",
            self._wrap(
                state_module._split_pair_matrix_bucket,
                "factorization_bucket",
                after=self._record_bucket_shape,
            ),
        )
        self._replace_module(
            state_module,
            "_move_orthogonality_center",
            self._wrap(
                state_module._move_orthogonality_center,
                "canonicalization",
            ),
        )
        self._replace_classmethod(
            state_module.MPSState,
            "zero",
            lambda original: self._wrap(original, "vacuum_init"),
        )
        self._replace_classmethod(
            models_module.CompiledMPSProgram,
            "compile",
            lambda original: self._wrap(
                original, "planning_compile", gpu=False
            ),
        )
        for method_name, category in (
            ("apply_one", "apply_one"),
            ("apply_parametric_one", "apply_parametric_one"),
            ("apply_two", "apply_two"),
            ("apply_two_bucket", "apply_two_bucket"),
            ("apply_two_remote", "apply_two_remote"),
        ):
            raw_method = state_module.MPSState.__dict__[method_name]
            self._replace_method(
                state_module.MPSState,
                method_name,
                self._wrap(raw_method, category),
            )

    def restore(self) -> None:
        for restore in reversed(self._restorers):
            restore()
        self._restorers.clear()

    def event_stage_summary(
        self,
        device_index: int,
        outer_start_event: Any | None = None,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        torch.cuda.synchronize(device_index)
        grouped: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "gpu_ms_values": [],
                "exclusive_ms_values": [],
                "host_ms_values": [],
                "calls": 0,
            }
        )
        interval_rows: list[dict[str, Any]] = []
        for record in self.records:
            group = grouped[record.category]
            group["calls"] += 1
            group["host_ms_values"].append(record.host_ns / 1e6)
            if (
                record.start_event is not None
                and record.end_event is not None
            ):
                end_ms = float(
                    record.start_event.elapsed_time(record.end_event)
                )
                if outer_start_event is not None:
                    start_ms = float(
                        outer_start_event.elapsed_time(
                            record.start_event
                        )
                    )
                else:
                    start_ms = 0.0
                start_ms = max(0.0, start_ms)
                end_ms = max(start_ms, start_ms + end_ms)
                interval_rows.append(
                    {
                        "category": record.category,
                        "end_ms": end_ms,
                        "parent_id": record.parent_id,
                        "record_id": record.record_id,
                        "start_ms": start_ms,
                    }
                )

        intervals_by_parent: dict[int | None, list[dict[str, Any]]] = (
            defaultdict(list)
        )
        for row in interval_rows:
            intervals_by_parent[row["parent_id"]].append(row)
        for row in interval_rows:
            children = intervals_by_parent.get(row["record_id"], [])
            child_intervals = sorted(
                (max(row["start_ms"], child["start_ms"]),
                 min(row["end_ms"], child["end_ms"]))
                for child in children
            )
            merged_children: list[tuple[float, float]] = []
            for child_start, child_end in child_intervals:
                if child_end <= child_start:
                    continue
                if (
                    merged_children
                    and child_start <= merged_children[-1][1] + 1e-9
                ):
                    merged_children[-1] = (
                        merged_children[-1][0],
                        max(merged_children[-1][1], child_end),
                    )
                else:
                    merged_children.append((child_start, child_end))
            covered_children_ms = sum(
                child_end - child_start
                for child_start, child_end in merged_children
            )
            duration_ms = row["end_ms"] - row["start_ms"]
            exclusive_ms = max(0.0, duration_ms - covered_children_ms)
            group = grouped[row["category"]]
            group["gpu_ms_values"].append(duration_ms)
            group["exclusive_ms_values"].append(exclusive_ms)

        result: dict[str, Any] = {}
        exclusive_by_category: dict[str, float] = {}
        for category, group in sorted(grouped.items()):
            gpu_values = group.pop("gpu_ms_values")
            exclusive_values = group.pop("exclusive_ms_values")
            host_values = group.pop("host_ms_values")
            exclusive_by_category[category] = float(
                sum(exclusive_values)
            )
            result[category] = {
                "calls": int(group["calls"]),
                "exclusive_gpu_ms_per_call": _summary(
                    exclusive_values
                ),
                "exclusive_gpu_ms_total": float(
                    sum(exclusive_values)
                ),
                "gpu_ms_total": float(sum(gpu_values)),
                "gpu_ms_per_call": _summary(gpu_values),
                "host_ms_per_call": _summary(host_values),
                "host_ms_total": float(sum(host_values)),
            }
        return result, exclusive_by_category

    def shape_report(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        for key, value in self.shape_stats.items():
            kind, method, driver, rows_dim, cols_dim, batch = key
            rows.append(
                {
                    "batch": int(batch),
                    "calls": int(value["calls"]),
                    "cols": int(cols_dim),
                    "driver": driver,
                    "kind": kind,
                    "method": method,
                    "original_ranks": {
                        str(rank): int(count)
                        for rank, count in sorted(
                            value["original_ranks"].items()
                        )
                    },
                    "ranks": {
                        str(rank): int(count)
                        for rank, count in sorted(
                            value["ranks"].items()
                        )
                    },
                    "rows": int(rows_dim),
                }
            )
        rows.sort(
            key=lambda row: (
                -row["calls"],
                row["kind"],
                row["rows"],
                row["cols"],
                row["batch"],
            )
        )
        drivers = [
            {
                "calls": int(count),
                "driver": driver,
                "shape": list(shape),
            }
            for (driver, shape), count in self.driver_counts.items()
        ]
        drivers.sort(key=lambda row: (-row["calls"], row["driver"]))
        return rows, drivers


def _event_row(event: Any) -> dict[str, Any]:
    def read(*names: str) -> float:
        for name in names:
            value = getattr(event, name, None)
            if value is not None:
                return float(value)
        return 0.0

    return {
        "name": event.key,
        "count": int(getattr(event, "count", 0)),
        "self_cpu_us": read("self_cpu_time_total"),
        "cpu_us": read("cpu_time_total"),
        "self_device_us": read(
            "self_device_time_total", "self_cuda_time_total"
        ),
        "device_us": read("device_time_total", "cuda_time_total"),
    }


def _profiler_payload(
    profiler_result: Any,
    *,
    elapsed_seconds: float,
    metadata: dict[str, Any],
    top: int,
) -> dict[str, Any]:
    raw_events = [
        _event_row(event) for event in profiler_result.key_averages()
    ]
    merged: dict[str, dict[str, Any]] = {}
    for row in raw_events:
        existing = merged.get(row["name"])
        if existing is None:
            merged[row["name"]] = dict(row)
            continue
        for field in (
            "count",
            "cpu_us",
            "device_us",
            "self_cpu_us",
            "self_device_us",
        ):
            existing[field] = max(existing[field], row[field])
    events = list(merged.values())
    top_device = sorted(
        events, key=lambda row: row["self_device_us"], reverse=True
    )[:top]
    top_cpu = sorted(
        events, key=lambda row: row["self_cpu_us"], reverse=True
    )[:top]
    annotations = [
        row
        for row in events
        if row["name"].startswith("flagquantum::")
    ]
    annotations.sort(
        key=lambda row: row["self_device_us"] + row["self_cpu_us"],
        reverse=True,
    )
    host_api_names = {
        "cudaLaunchKernel",
        "cuLaunchKernel",
        "cudaStreamSynchronize",
        "cudaDeviceSynchronize",
        "cudaMemcpyAsync",
        "cudaEventRecord",
    }
    host_api = {
        row["name"]: row
        for row in events
        if row["name"] in host_api_names
    }
    return {
        "elapsed_seconds": elapsed_seconds,
        "host_api": host_api,
        "kernel_event_count": int(
            sum(
                row["count"]
                for row in events
                if row["self_device_us"] > 0.0
                and row["count"] > 0
            )
        ),
        "metadata": metadata,
        "phase_annotations": annotations,
        "top_self_cpu": top_cpu,
        "top_self_device": top_device,
    }


def _stage_breakdown(
    inclusive: Mapping[str, Any],
    exclusive_by_category: Mapping[str, float],
    *,
    total_gpu_ms: float,
) -> dict[str, Any]:
    def inclusive_total(name: str) -> float:
        return float(inclusive.get(name, {}).get("gpu_ms_total", 0.0))

    def exclusive_total(name: str) -> float:
        return float(exclusive_by_category.get(name, 0.0))

    exclusive = {
        "canonicalization": exclusive_total("canonicalization"),
        "factorization": exclusive_total("factorization_single")
        + exclusive_total("factorization_bucket"),
        "gate_construction": exclusive_total("gate_construction"),
        "one_site_application": exclusive_total("apply_one")
        + exclusive_total("apply_parametric_one")
        + exclusive_total("one_site_contraction"),
        "runtime_dispatch_and_loop_gaps": exclusive_total(
            "run_local_mps"
        ),
        "two_site_bucket_contraction_and_setup": exclusive_total(
            "apply_two_bucket"
        ),
        "two_site_contraction_and_setup": exclusive_total("apply_two")
        + exclusive_total("apply_two_remote"),
        "vacuum_init": exclusive_total("vacuum_init"),
    }
    accounted = sum(exclusive.values())
    result = {
        "accounted_gpu_ms": accounted,
        "accounted_gpu_fraction": (
            accounted / total_gpu_ms if total_gpu_ms > 0.0 else None
        ),
        "exclusive_gpu_ms": exclusive,
        "exclusive_gpu_fraction": {
            key: value / total_gpu_ms if total_gpu_ms > 0.0 else None
            for key, value in exclusive.items()
        },
        "unattributed_gpu_ms": max(0.0, total_gpu_ms - accounted),
        "unattributed_gpu_fraction": (
            max(0.0, total_gpu_ms - accounted) / total_gpu_ms
            if total_gpu_ms > 0.0
            else None
        ),
    }
    for detail in (
        "one_site_contraction",
        "run_local_mps",
    ):
        if detail in inclusive:
            result[f"{detail}_inclusive_gpu_ms"] = inclusive_total(
                detail
            )
    return result


def _run_stage_profile(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MPS forward profiling")
    device_index = int(
        torch.cuda.current_device()
        if args.device == "cuda"
        else torch.device(args.device).index
    )
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    _set_backend(args.backend)

    environment = _environment(device_index)
    inputs = _build_inputs(
        family=args.family,
        n_qubits=args.n_qubits,
        depth=args.depth,
        gate_construction=args.gate_construction,
        device=device,
    )
    host_before = _host_snapshot()
    gpu_monitor = _GpuMonitor(device_index)
    gpu_monitor.start()
    try:
        cold_sample, cold_planning = _measure_cold(
            inputs.circuit,
            n_qubits=args.n_qubits,
            max_bond=args.max_bond,
            device=device,
            device_index=device_index,
            gpu_monitor=gpu_monitor,
        )
        for _ in range(args.warmup):
            state = _execute_once(
                inputs.circuit,
                n_qubits=args.n_qubits,
                max_bond=args.max_bond,
                device=device,
                device_index=device_index,
            )
            del state

        samples = [
            _measure_sample(
                inputs.circuit,
                n_qubits=args.n_qubits,
                max_bond=args.max_bond,
                device=device,
                device_index=device_index,
                gpu_monitor=gpu_monitor,
            )
            for _ in range(args.repeats)
        ]

        hooks = _ProfileHooks("events")
        hooks.install()
        torch.cuda.synchronize(device_index)
        torch.cuda.reset_peak_memory_stats(device_index)
        outer_start = torch.cuda.Event(enable_timing=True)
        outer_end = torch.cuda.Event(enable_timing=True)
        allocator_before = _allocator_snapshot(device_index)
        outer_start.record()
        stage_wall_started = time.perf_counter()
        try:
            with torch.no_grad():
                import flagquantum.simulation.mps as fqmps

                stage_state = fqmps.run_mps(
                    inputs.circuit,
                    device=device,
                    dtype=torch.complex64,
                    max_bond=args.max_bond,
                    cutoff=0.0,
                )
            outer_end.record()
            torch.cuda.synchronize(device_index)
            stage_wall_seconds = (
                time.perf_counter() - stage_wall_started
            )
            inclusive, exclusive_by_category = (
                hooks.event_stage_summary(
                    device_index,
                    outer_start_event=outer_start,
                )
            )
            metadata = _state_metadata(stage_state)
            allocator_after = _allocator_snapshot(device_index)
            peak_allocated = int(
                torch.cuda.max_memory_allocated(device_index)
            )
            peak_reserved = int(
                torch.cuda.max_memory_reserved(device_index)
            )
            del stage_state
        finally:
            hooks.restore()
        total_gpu_ms = float(
            outer_start.elapsed_time(outer_end)
        )
        stage_payload = {
            "gpu_stream_ms_total": total_gpu_ms,
            "host_wall_seconds": stage_wall_seconds,
            "inclusive_stages": inclusive,
            "metadata": metadata,
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
            "allocator_delta": _counter_delta(
                allocator_before, allocator_after
            ),
            "breakdown": _stage_breakdown(
                inclusive,
                exclusive_by_category,
                total_gpu_ms=total_gpu_ms,
            ),
        }
        shape_rows, driver_rows = hooks.shape_report()
        stage_payload["factorization_shapes"] = shape_rows
        stage_payload["cuda_factorization_drivers"] = driver_rows

        annotations = _ProfileHooks("annotations")
        annotations.install()
        torch.cuda.synchronize(device_index)
        try:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            ) as profiler:
                profiler_started = time.perf_counter()
                with torch.no_grad():
                    import flagquantum.simulation.mps as fqmps

                    profiled_state = fqmps.run_mps(
                        inputs.circuit,
                        device=device,
                        dtype=torch.complex64,
                        max_bond=args.max_bond,
                        cutoff=0.0,
                    )
                    torch.cuda.synchronize(device_index)
                profiler_elapsed = (
                    time.perf_counter() - profiler_started
                )
                profiler_metadata = _state_metadata(profiled_state)
                del profiled_state
            profiler_payload = _profiler_payload(
                profiler,
                elapsed_seconds=profiler_elapsed,
                metadata=profiler_metadata,
                top=args.top,
            )
        finally:
            annotations.restore()
    finally:
        gpu_monitor.stop()
    host_after = _host_snapshot()
    timing_seconds = [sample["seconds"] for sample in samples]
    return {
        "schema": PROFILE_SCHEMA,
        "benchmark": "mps_forward_profile",
        "evidence_class": "local_non_release",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "training_claim_allowed": False,
        "command": sys.argv,
        "environment": environment,
        "configuration": {
            "backend": args.backend,
            "cutoff": 0.0,
            "depth": args.depth,
            "device": str(device),
            "dtype": "complex64",
            "family": args.family,
            "gate_construction": args.gate_construction,
            "gate_count": len(inputs.gates),
            "max_bond": args.max_bond,
            "n_qubits": args.n_qubits,
            "repeats": args.repeats,
            "spatial_bucket": True,
            "warmup": args.warmup,
        },
        "cold": {
            "program_compile": cold_planning,
            "sample": cold_sample,
        },
        "host_telemetry": {
            "before": host_before,
            "after": host_after,
            "cgroup_cpu_delta": _counter_delta(
                host_before["cgroup_cpu_stat"],
                host_after["cgroup_cpu_stat"],
            ),
        },
        "gpu_telemetry": gpu_monitor.overall_summary(),
        "uninstrumented": {
            "timing_seconds": _summary(timing_seconds),
            "samples": samples,
        },
        "stage_profile": stage_payload,
        "torch_profiler": profiler_payload,
        "notes": {
            "output_materialization": (
                "run_mps returns an on-device MPSState; no dense output "
                "materialization occurs inside the timed boundary"
            ),
            "instrumentation": (
                "CUDA-event stage spans are measured in a separate pass and "
                "therefore include event-recording overhead; compare their "
                "shares with the uninstrumented and profiler sections"
            ),
        },
    }


def _variance_inputs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "backend_sequence": [
            value.strip()
            for value in args.backend_sequence.split(",")
            if value.strip()
        ],
        "depth": int(args.depth),
        "device": str(args.device),
        "family": str(args.family),
        "gate_construction": str(args.gate_construction),
        "max_bond": int(args.max_bond),
        "n_qubits": int(args.n_qubits),
        "repeats": int(args.repeats),
        "warmup": int(args.warmup),
    }


def _run_variance_worker(
    config: Mapping[str, Any], session_index: int
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MPS forward variance")
    device_text = str(config["device"])
    device_index = int(
        torch.cuda.current_device()
        if device_text == "cuda"
        else torch.device(device_text).index
    )
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    environment = _environment(device_index)
    inputs = _build_inputs(
        family=str(config["family"]),
        n_qubits=int(config["n_qubits"]),
        depth=int(config["depth"]),
        gate_construction=str(config["gate_construction"]),
        device=device,
    )
    host_before = _host_snapshot()
    gpu_monitor = _GpuMonitor(device_index)
    gpu_monitor.start()
    segments: list[dict[str, Any]] = []
    try:
        backend_occurrence: Counter[str] = Counter()
        for backend_value in config["backend_sequence"]:
            backend = str(backend_value)
            _set_backend(backend)
            backend_occurrence[backend] += 1
            for _ in range(int(config["warmup"])):
                state = _execute_once(
                    inputs.circuit,
                    n_qubits=int(config["n_qubits"]),
                    max_bond=int(config["max_bond"]),
                    device=device,
                    device_index=device_index,
                )
                del state
            samples = [
                _measure_sample(
                    inputs.circuit,
                    n_qubits=int(config["n_qubits"]),
                    max_bond=int(config["max_bond"]),
                    device=device,
                    device_index=device_index,
                    gpu_monitor=gpu_monitor,
                )
                for _ in range(int(config["repeats"]))
            ]
            segments.append(
                {
                    "backend": backend,
                    "backend_segment_index": int(
                        backend_occurrence[backend]
                    ),
                    "timing_seconds": _summary(
                        [sample["seconds"] for sample in samples]
                    ),
                    "samples": samples,
                }
            )
    finally:
        gpu_monitor.stop()
    host_after = _host_snapshot()
    return {
        "schema": VARIANCE_SCHEMA,
        "benchmark": "mps_forward_variance",
        "evidence_class": "local_non_release",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "training_claim_allowed": False,
        "session_index": int(session_index),
        "environment": environment,
        "configuration": dict(config),
        "host_telemetry": {
            "before": host_before,
            "after": host_after,
            "cgroup_cpu_delta": _counter_delta(
                host_before["cgroup_cpu_stat"],
                host_after["cgroup_cpu_stat"],
            ),
        },
        "gpu_telemetry": gpu_monitor.overall_summary(),
        "segments": segments,
    }


def _combine_variance_sessions(
    config: Mapping[str, Any], sessions: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    segment_count = len(config["backend_sequence"])
    segment_summaries: list[dict[str, Any]] = []
    for segment_index in range(segment_count):
        segments = [
            session["segments"][segment_index]
            for session in sessions
        ]
        medians = [
            float(segment["timing_seconds"]["median"])
            for segment in segments
        ]
        all_samples = [
            float(sample["seconds"])
            for segment in segments
            for sample in segment["samples"]
        ]
        sm_clocks = [
            float(
                segment["samples"][0]["gpu"]
                .get("clock_sm_mhz", {})
                .get("median", 0.0)
            )
            for segment in segments
        ]
        segment_summaries.append(
            {
                "session_medians_seconds": medians,
                "session_median_relative_range": _relative_range(medians),
                "session_median_max_over_min": (
                    max(medians) / min(medians)
                    if min(medians) > 0.0
                    else None
                ),
                "within_session_median_stdev_seconds": _summary(
                    [
                        float(
                            segment["timing_seconds"]["stdev"]
                        )
                        for segment in segments
                    ]
                ),
                "segment_index": segment_index,
                "backend": segments[0]["backend"],
                "gpu_clock_sm_mhz_median": _summary(sm_clocks),
                "sample_timing_seconds": _summary(all_samples),
            }
        )
    return {
        "schema": VARIANCE_SCHEMA,
        "benchmark": "mps_forward_variance",
        "evidence_class": "local_non_release",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "training_claim_allowed": False,
        "configuration": dict(config),
        "independent_processes": len(sessions),
        "segment_summaries": segment_summaries,
        "sessions": list(sessions),
    }


def _run_variance(
    args: argparse.Namespace, output: Path
) -> dict[str, Any]:
    config = _variance_inputs_from_args(args)
    sessions: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="fq-mps-variance-") as td:
        root = Path(td)
        for index in range(args.independent_processes):
            print(
                f"[variance] session {index + 1}/"
                f"{args.independent_processes}",
                file=sys.stderr,
                flush=True,
            )
            session_path = root / f"session-{index}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "variance-worker",
                "--family",
                config["family"],
                "--n-qubits",
                str(config["n_qubits"]),
                "--depth",
                str(config["depth"]),
                "--max-bond",
                str(config["max_bond"]),
                "--gate-construction",
                config["gate_construction"],
                "--backend-sequence",
                ",".join(config["backend_sequence"]),
                "--device",
                config["device"],
                "--warmup",
                str(config["warmup"]),
                "--repeats",
                str(config["repeats"]),
                "--session-index",
                str(index),
                "--output",
                str(session_path),
            ]
            subprocess.run(
                command,
                check=True,
                env=os.environ.copy(),
            )
            sessions.append(
                json.loads(session_path.read_text(encoding="utf-8"))
            )
    combined = _combine_variance_sessions(config, sessions)
    combined["command"] = sys.argv
    _write_json(output, combined)
    return combined


def _add_workload_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--family", choices=("mixed", "tfim"), default="mixed"
    )
    parser.add_argument("--n-qubits", type=int, default=16)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--max-bond", type=int, default=64)
    parser.add_argument(
        "--gate-construction",
        choices=("public", "prebuilt"),
        default="public",
    )
    parser.add_argument("--device", default="cuda:0")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)

    profile = subparsers.add_parser(
        "profile", help="profile one MPS forward configuration"
    )
    _add_workload_arguments(profile)
    profile.add_argument(
        "--backend",
        choices=("fq-eager", "fq-triton"),
        default="fq-eager",
    )
    profile.add_argument("--warmup", type=int, default=3)
    profile.add_argument("--repeats", type=int, default=10)
    profile.add_argument("--top", type=int, default=40)
    profile.add_argument("--output", type=Path, required=True)

    variance = subparsers.add_parser(
        "variance",
        help=(
            "measure session-level variance across independent "
            "Python processes"
        ),
    )
    _add_workload_arguments(variance)
    variance.add_argument(
        "--backend-sequence",
        default=",".join(DEFAULT_BACKEND_SEQUENCE),
    )
    variance.add_argument("--warmup", type=int, default=3)
    variance.add_argument("--repeats", type=int, default=15)
    variance.add_argument("--independent-processes", type=int, default=6)
    variance.add_argument("--output", type=Path, required=True)

    worker = subparsers.add_parser("variance-worker")
    _add_workload_arguments(worker)
    worker.add_argument(
        "--backend-sequence",
        default=",".join(DEFAULT_BACKEND_SEQUENCE),
    )
    worker.add_argument("--warmup", type=int, default=3)
    worker.add_argument("--repeats", type=int, default=15)
    worker.add_argument("--session-index", type=int, required=True)
    worker.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.action == "profile":
        payload = _run_stage_profile(args)
        _write_json(args.output, payload)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "stage_gpu_ms": payload["stage_profile"][
                        "gpu_stream_ms_total"
                    ],
                    "uninstrumented_median_seconds": payload[
                        "uninstrumented"
                    ]["timing_seconds"]["median"],
                },
                sort_keys=True,
            )
        )
        return
    if args.action == "variance":
        payload = _run_variance(args, args.output)
        print(json.dumps(payload["segment_summaries"], indent=2, sort_keys=True))
        return
    if args.action == "variance-worker":
        config = _variance_inputs_from_args(args)
        payload = _run_variance_worker(config, args.session_index)
        _write_json(args.output, payload)
        return
    raise AssertionError(args.action)


if __name__ == "__main__":
    main()
