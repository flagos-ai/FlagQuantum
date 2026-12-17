"""Optional offline SM80 binary for the shared three-wire CUDA tile."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from typing import Any

ARTIFACT_NAME = "runtime_tile_sm80_w3"
KERNEL_NAME = "_apply_runtime_amplitude_tile"
BLOCK = 64
THREADS = 128
TRITON_VERSION = "3.7.1"
_module_lock = Lock()


@lru_cache(maxsize=4)
def _artifact_present(directory: Path) -> bool:
    return (directory / f"{ARTIFACT_NAME}.json").is_file()


def _identity(source_key: str) -> dict[str, str | int]:
    return {
        "abi": 1,
        "target": "sm80",
        "block": BLOCK,
        "threads": THREADS,
        "width": 3,
        "kernel": KERNEL_NAME,
        "triton": TRITON_VERSION,
        "source_key": source_key,
    }


@lru_cache(maxsize=4)
def _read_binary(directory: Path, source_key: str) -> bytes | None:
    try:
        manifest = json.loads((directory / f"{ARTIFACT_NAME}.json").read_text())
        binary = (directory / f"{ARTIFACT_NAME}.cubin").read_bytes()
    except (OSError, ValueError):
        return None
    if manifest != {
        **_identity(source_key),
        "sha256": hashlib.sha256(binary).hexdigest(),
    }:
        return None
    return binary


@lru_cache(maxsize=1)
def _driver() -> Any:
    driver = ct.CDLL("libcuda.so.1")
    ptr = ct.c_void_p
    driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ptr)]
    driver.cuModuleLoadData.argtypes = [ct.POINTER(ptr), ct.c_char_p]
    driver.cuModuleGetFunction.argtypes = [ct.POINTER(ptr), ptr, ct.c_char_p]
    driver.cuModuleUnload.argtypes = [ptr]
    driver.cuLaunchKernel.argtypes = [
        ptr,
        *([ct.c_uint] * 7),
        ptr,
        ct.POINTER(ptr),
        ptr,
    ]
    return driver


@lru_cache(maxsize=None)
def _load_function(
    context: int, binary: bytes
) -> tuple[ct.c_void_p, ct.c_void_p] | None:
    # The primary CUDA context owns the loaded module for the life of the process.
    driver = _driver()
    module, function = ct.c_void_p(), ct.c_void_p()
    if driver.cuModuleLoadData(ct.byref(module), binary):
        return None
    if driver.cuModuleGetFunction(ct.byref(function), module, KERNEL_NAME.encode()):
        driver.cuModuleUnload(module)
        return None
    return module, function


def runtime_tile_aot_function(device: torch.device, width: int) -> ct.c_void_p | None:
    if device.type != "cuda" or width != 3:
        return None
    override = os.environ.get("FQ_TRITON_AOT_DIRECTORY")
    directory = Path(override) if override else Path(__file__).with_name("_cuda_aot")
    if not _artifact_present(directory):
        return None
    from triton import __version__, knobs

    from .amplitude_tile import _apply_runtime_amplitude_tile

    if (
        __version__ != TRITON_VERSION
        or knobs.runtime.debug
        or knobs.compilation.always_compile
        or knobs.compilation.instrumentation_mode
        or knobs.runtime.launch_enter_hook.calls
        or knobs.runtime.launch_exit_hook.calls
        or knobs.runtime.add_stages_inspection_hook is not None
        or knobs.runtime.jit_cache_hook is not None
        or knobs.runtime.jit_post_compile_hook is not None
        or _apply_runtime_amplitude_tile.pre_run_hooks
        or torch.cuda.get_device_name(device) != "NVIDIA A100-SXM4-40GB"
        or torch.cuda.get_device_capability(device) != (8, 0)
    ):
        return None
    binary = _read_binary(directory, _apply_runtime_amplitude_tile.cache_key)
    if binary is None:
        return None
    try:
        with torch.cuda.device(device):
            context = ct.c_void_p()
            if _driver().cuCtxGetCurrent(ct.byref(context)):
                return None
            if context.value is None:
                torch.empty(1, dtype=torch.uint8, device=device)
                _driver().cuCtxGetCurrent(ct.byref(context))
            if context.value is None:
                return None
            with _module_lock:
                module = _load_function(context.value, binary)
    except (AttributeError, OSError):
        return None
    return module[1] if module is not None else None


def launch_runtime_tile_aot(
    function: ct.c_void_p,
    state: torch.Tensor,
    matrix: torch.Tensor,
    gates: torch.Tensor,
    output: torch.Tensor,
    bits: tuple[int, ...],
    length: int,
    grid: int,
) -> None:
    tensors = state, matrix, gates, output
    arguments = (
        *(ct.c_uint64(tensor.data_ptr()) for tensor in tensors),
        *(ct.c_int32(value) for value in (*bits, length)),
        ct.c_uint64(0),
        ct.c_uint64(0),
    )
    params = (ct.c_void_p * len(arguments))(
        *(ct.addressof(argument) for argument in arguments)
    )
    with torch.cuda.device(state.device):
        stream = torch.cuda.current_stream(state.device)
        status = _driver().cuLaunchKernel(
            function, grid, 1, 1, THREADS, 1, 1, 0, stream.cuda_stream, params, None
        )
        if status:
            raise RuntimeError(
                f"offline Triton CUDA tile launch failed with status {status}"
            )
        for tensor in tensors:
            tensor.record_stream(stream)
