"""Select and load compatible kernels for the active CUDA context."""

from __future__ import annotations

import ctypes as ct
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

from .aot.catalog import (
    _ARTIFACTS,
    TRITON_VERSION,
    ArtifactKind,
    WideArtifactKind,
)
from .aot.launch import (
    _driver,
    launch_dense_tile_aot,
    launch_indexed_product_aot,
    launch_inplace_tile_aot,
    launch_product_expansion_aot,
    launch_runtime_tile_aot,
    launch_small_matrix_aot,
    launch_wide_matrix_aot,
    pack_factor_bits,
    pack_quad_bits,
)
from .aot.validation import (
    _artifact_directory,
    _artifact_name,
    _artifact_present,
    _read_binary,
    _small_matrix_source_digest,
    _source_binary,
)

_module_lock = Lock()

# Debug, instrumentation, and custom cache settings for the pinned Triton release.
_TRITON_JIT_ENV = (
    "TRITON_ALWAYS_COMPILE",
    "TRITON_CACHE_MANAGER",
    "TRITON_DEBUG",
    "TRITON_DISABLE_LINE_INFO",
    "TRITON_ENABLE_ASAN",
    "TRITON_FRONT_END_DEBUGGING",
    "TRITON_INSTRUMENTATION_MODE",
    "TRITON_INTERPRET",
    "TRITON_KERNEL_DUMP",
    "TRITON_KERNEL_OVERRIDE",
    "TRITON_OVERRIDE_ARCH",
    "TRITON_REMOTE_CACHE_BACKEND",
    "LLVM_EXTRACT_DI_LOCAL_VARIABLES",
    "LLVM_IR_ENABLE_DUMP",
    "MLIR_ENABLE_DUMP",
    "USE_IR_LOC",
)


_JIT_KEYS = frozenset(key.encode("ascii") for key in _TRITON_JIT_ENV)


def _jit_requested() -> bool:
    # CPython on POSIX shares one live bytes dictionary between both views.
    # Check it in place, avoiding 16 encodings and KeyErrors per admission.
    data: object = getattr(os.environ, "_data", None)
    if (
        sys.implementation.name == "cpython"
        and getattr(getattr(os, "environb", None), "_data", None) is data
        and type(data) is dict
    ):
        return not data.keys().isdisjoint(_JIT_KEYS)
    return any(key in os.environ for key in _TRITON_JIT_ENV)


@lru_cache(maxsize=4)
def _is_direct_triton_installation(origin: str) -> bool:
    from importlib import metadata

    from flagquantum.simulation.kernels.provenance import triton_compiler_provenance

    if triton_compiler_provenance() != ("triton", TRITON_VERSION, "direct", "resolved"):
        return False
    try:
        installed = Path(
            str(metadata.distribution("triton").locate_file("triton/__init__.py"))
        )
        selected = Path(origin)
        return installed == selected or installed.resolve() == selected.resolve()
    except (OSError, metadata.PackageNotFoundError):
        return False


def _can_skip_triton_import() -> bool:
    # Once Triton is loaded, check its live hook and knob objects instead.
    if "triton" in sys.modules:
        return False
    # The extracted tritonq package cannot verify FlagQuantum wheel provenance.
    if not __package__ or not __package__.startswith("flagquantum."):
        return False
    from flagquantum.simulation.kernels.provenance import triton_module_spec

    spec = triton_module_spec()
    return bool(spec and spec.origin and _is_direct_triton_installation(spec.origin))


@lru_cache(maxsize=None)
def _load_function(
    context: int, binary: bytes, symbol: str
) -> tuple[ct.c_void_p, ct.c_void_p] | None:
    # The primary CUDA context owns the loaded module for the life of the process.
    driver = _driver()
    module, function = ct.c_void_p(), ct.c_void_p()
    if driver.cuModuleLoadData(ct.byref(module), binary):
        return None
    if driver.cuModuleGetFunction(ct.byref(function), module, symbol.encode()):
        driver.cuModuleUnload(module)
        return None
    return module, function


def _device_arch(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    properties = torch.get_device_module(device).get_device_properties(device)
    capability = (properties.major, properties.minor)
    if capability == (8, 0) and properties.name == "NVIDIA A100-SXM4-40GB":
        return 80
    if capability == (9, 0) and properties.name in {
        "NVIDIA H800",
        "NVIDIA H100 80GB HBM3",
    }:
        return 90
    return None


def _triton_allows_aot() -> bool:
    from triton import __version__, knobs

    return (
        __version__ == TRITON_VERSION
        and not knobs.runtime.debug
        and not knobs.runtime.interpret
        and not knobs.runtime.override_arch
        and not knobs.compilation.always_compile
        and not knobs.compilation.instrumentation_mode
        and not knobs.compilation.override
        and not knobs.compilation.dump_ir
        and not knobs.compilation.enable_asan
        and not knobs.compilation.front_end_debugging
        and not knobs.runtime.launch_enter_hook.calls
        and not knobs.runtime.launch_exit_hook.calls
        and not knobs.runtime.kernel_load_start_hook.calls
        and not knobs.runtime.kernel_load_end_hook.calls
        and knobs.runtime.add_stages_inspection_hook is None
        and knobs.runtime.jit_cache_hook is None
        and knobs.runtime.jit_post_compile_hook is None
    )


@lru_cache(maxsize=8)
def _small_matrix_artifacts(
    directory: Path, widths: tuple[int, ...], arch: int, fallback_key: str | None = None
) -> tuple[tuple[bytes, str], ...] | None:
    """Return None for absent files and an empty tuple when verification needs JIT."""
    kinds: tuple[ArtifactKind, ...] = tuple(
        "matrix1" if width == 1 else "matrix2" for width in widths
    )
    if not all(
        _artifact_present(directory, _artifact_name(kind, arch)) for kind in kinds
    ):
        return None
    digest = _small_matrix_source_digest()
    binaries = []
    for kind in kinds:
        binary = (
            None
            if digest is None
            else _read_binary(directory, digest, kind=kind, source_file=True, arch=arch)
        )
        if binary is None and fallback_key is not None:
            binary = _read_binary(directory, fallback_key, kind=kind, arch=arch)
        if binary is None:
            return ()
        binaries.append((binary, _ARTIFACTS[kind][1]))
    return tuple(binaries)


def _matrix_hooks_allow_aot() -> bool:
    if not _triton_allows_aot():
        return False
    from .program import _apply_matrix
    from .tiles.small import _apply_small_matrix

    return not (_apply_matrix.pre_run_hooks or _apply_small_matrix.pre_run_hooks)


@contextmanager
def _active_context(device: torch.device, *, initialize: bool) -> Iterator[int | None]:
    """Keep the selected CUDA context current for the entire module operation."""
    with torch.get_device_module(device).device(device):
        driver = _driver()
        context = ct.c_void_p()
        status = driver.cuCtxGetCurrent(ct.byref(context))
        if not status and context.value is None and initialize:
            torch.empty(1, dtype=torch.uint8, device=device)
            status = driver.cuCtxGetCurrent(ct.byref(context))
        yield None if status else context.value


def matrix_context(device: torch.device) -> int | None:
    """Identify the owning context without loading modules or allocating memory."""
    try:
        with _active_context(device, initialize=False) as context:
            return context
    except (AttributeError, OSError):
        return None


def matrix_replay_allowed(device: torch.device, context: int) -> bool:
    """The graph owns the launches. Device and artifact path are in its key."""
    return (
        not _jit_requested()
        and matrix_context(device) == context
        and (_can_skip_triton_import() or _matrix_hooks_allow_aot())
    )


@lru_cache(maxsize=8)
def _has_matrix_artifact(directory: Path, width: int) -> bool:
    """Skip CUDA discovery when neither supported target has this matrix."""
    kind: ArtifactKind = "matrix1" if width == 1 else "matrix2"
    return any(
        _artifact_present(directory, _artifact_name(kind, arch)) for arch in (80, 90)
    )


def small_matrix_aot_functions(
    device: torch.device, widths: tuple[int, ...]
) -> dict[int, ct.c_void_p] | None:
    """Cache verified binaries but check launch permissions and context every time."""
    if (
        device.type != "cuda"
        or not widths
        or any(width not in (1, 2) for width in widths)
    ):
        return None
    directory = _artifact_directory(os.environ.get("FQ_TRITON_AOT_DIRECTORY"))
    if not _has_matrix_artifact(directory, widths[0]):
        return None
    arch = _device_arch(device)
    if arch is None or _jit_requested():
        return None
    binaries = _small_matrix_artifacts(directory, widths, arch)
    if binaries is None:
        return None
    if not (binaries and _can_skip_triton_import()):
        if not _matrix_hooks_allow_aot():
            return None
        if not binaries:
            from .tiles.small import _apply_small_matrix

            binaries = _small_matrix_artifacts(
                directory, widths, arch, _apply_small_matrix.cache_key
            )
            if not binaries:
                return None
    functions = _load_on_device(device, binaries)
    if functions is None:
        return None
    return dict(zip(widths, functions, strict=True))


def runtime_tile_aot_function(
    device: torch.device, width: int, *, kind: ArtifactKind = "runtime"
) -> ct.c_void_p | None:
    _, symbol, _, artifact_width = _ARTIFACTS[kind]
    if device.type != "cuda" or width != artifact_width:
        return None
    if width < 3:
        small = small_matrix_aot_functions(device, (width,))
        return None if small is None else small[width]

    arch = _device_arch(device)
    if arch is None:
        return None
    directory = _artifact_directory(os.environ.get("FQ_TRITON_AOT_DIRECTORY"))
    if (
        not _artifact_present(directory, _artifact_name(kind, arch))
        or not _triton_allows_aot()
    ):
        return None

    from .tiles.amplitude import (
        _apply_precomposed_matrix3,
        _apply_runtime_amplitude_tile,
        _apply_strided_matrix3,
    )

    if kind in {"inplace", "inplace-strided"}:
        from .tiles.inplace import _apply_inplace_matrix3

        # A pre-run hook on the original matrix kernel also rules out replacing it.
        original = (
            _apply_strided_matrix3
            if kind == "inplace-strided"
            else _apply_precomposed_matrix3
        )
        if original.pre_run_hooks:
            return None
        kernel = _apply_inplace_matrix3
    else:
        kernel = {
            "runtime": _apply_runtime_amplitude_tile,
            "dense": _apply_precomposed_matrix3,
            "strided": _apply_strided_matrix3,
        }[kind]
    if _apply_runtime_amplitude_tile.pre_run_hooks or kernel.pre_run_hooks:
        return None
    binary = _read_binary(directory, kernel.cache_key, kind=kind, arch=arch)
    if binary is None:
        return None
    functions = _load_on_device(device, ((binary, symbol),))
    return None if functions is None else functions[0]


def _load_on_device(
    device: torch.device, binaries: tuple[tuple[bytes, str], ...]
) -> tuple[ct.c_void_p, ...] | None:
    try:
        with _active_context(device, initialize=True) as context:
            if context is None:
                return None
            functions = []
            with _module_lock:
                for binary, symbol in binaries:
                    module = _load_function(context, binary, symbol)
                    if module is None:
                        return None
                    functions.append(module[1])
    except (AttributeError, OSError):
        return None
    return tuple(functions)


def wide_matrix_aot_functions(
    device: torch.device, kinds: tuple[WideArtifactKind, ...]
) -> dict[WideArtifactKind, ct.c_void_p] | None:
    arch = _device_arch(device)
    if arch is None:
        return None
    directory = _artifact_directory(os.environ.get("FQ_TRITON_AOT_DIRECTORY"))
    if (
        device.type != "cuda"
        or not kinds
        or not all(
            _artifact_present(directory, _artifact_name(kind, arch)) for kind in kinds
        )
        or _jit_requested()
    ):
        return None

    verified = tuple(_source_binary(directory, kind, arch) for kind in kinds)
    if all(binary is not None for binary in verified) and _can_skip_triton_import():
        binaries = tuple(
            (binary, _ARTIFACTS[kind][1])
            for kind, binary in zip(kinds, verified, strict=True)
            if binary is not None
        )
        functions = _load_on_device(device, binaries)
        return None if functions is None else dict(zip(kinds, functions, strict=True))
    if not _triton_allows_aot():
        return None

    from .factors.bridge import _apply_factor_bridge
    from .factors.pair import _apply_factor_pair
    from .factors.paths import (
        _apply_factor_mixed,
        _apply_factor_ring,
        _apply_factor_star,
    )
    from .factors.quad import _apply_factor_quad
    from .factors.tile import _apply_factor_chain
    from .factors.triple import _apply_factor_triple
    from .program import _apply_matrix, _apply_wide_small_matrix
    from .tiles.grouped import apply_grouped_matrix
    from .tiles.layers import _parity_phases, _phase_rotation, _staggered_factors
    from .tiles.small import _apply_small_matrix

    if _apply_matrix.pre_run_hooks:
        return None
    kernels = {
        "phase-rotation": _phase_rotation,
        "parity-phases": _parity_phases,
        "staggered": _staggered_factors,
        "factor-pair": _apply_factor_pair,
        "factor-triple": _apply_factor_triple,
        "factor-quad": _apply_factor_quad,
        "factor-bridge": _apply_factor_bridge,
        "factor-chain": _apply_factor_chain,
        "factor-star": _apply_factor_star,
        "factor-mixed": _apply_factor_mixed,
        "factor-ring": _apply_factor_ring,
        "grouped-matrix": apply_grouped_matrix,
        "wide-matrix1": _apply_wide_small_matrix,
        "wide-matrix2": _apply_wide_small_matrix,
        "matrix1": _apply_small_matrix,
        "matrix2": _apply_small_matrix,
    }
    resolved = []
    for kind, binary in zip(kinds, verified, strict=True):
        kernel = kernels[kind]
        if kernel.pre_run_hooks:
            return None
        if binary is None and kind not in ("matrix1", "matrix2"):
            binary = _read_binary(directory, kernel.cache_key, kind=kind, arch=arch)
        if binary is None:
            return None
        resolved.append((binary, _ARTIFACTS[kind][1]))
    functions = _load_on_device(device, tuple(resolved))
    return None if functions is None else dict(zip(kinds, functions, strict=True))


def indexed_product_aot_function(
    device: torch.device, *, wide: bool = False
) -> int | None:
    return _product_aot_function(
        device, "wide-product-prefix" if wide else "product-prefix"
    )


def product_expansion_aot_function(device: torch.device) -> int | None:
    return _product_aot_function(device, "product-expansion")


def _product_aot_function(
    device: torch.device,
    kind: Literal["product-prefix", "wide-product-prefix", "product-expansion"],
) -> int | None:
    _, symbol, _, _ = _ARTIFACTS[kind]
    arch = _device_arch(device)
    if arch is None:
        return None
    directory = _artifact_directory(os.environ.get("FQ_TRITON_AOT_DIRECTORY"))
    if (
        device.type != "cuda"
        or not _artifact_present(directory, _artifact_name(kind, arch))
        or _jit_requested()
    ):
        return None

    binary = _source_binary(directory, kind, arch)
    if binary is not None and _can_skip_triton_import():
        functions = _load_on_device(device, ((binary, symbol),))
        return None if functions is None else functions[0].value
    if not _triton_allows_aot():
        return None

    from .tiles.product_prefix import (
        _expand_indexed_state,
        _materialize_indexed_product,
        _materialize_wide_indexed_product,
    )

    kernel = {
        "product-prefix": _materialize_indexed_product,
        "wide-product-prefix": _materialize_wide_indexed_product,
        "product-expansion": _expand_indexed_state,
    }[kind]
    if kernel.pre_run_hooks:
        return None
    if binary is None:
        binary = _read_binary(directory, kernel.cache_key, kind=kind, arch=arch)
    if binary is None:
        return None
    functions = _load_on_device(device, ((binary, symbol),))
    return None if functions is None else functions[0].value


__all__ = [
    "launch_dense_tile_aot",
    "launch_indexed_product_aot",
    "launch_inplace_tile_aot",
    "launch_product_expansion_aot",
    "launch_runtime_tile_aot",
    "launch_small_matrix_aot",
    "launch_wide_matrix_aot",
    "pack_factor_bits",
    "pack_quad_bits",
    "runtime_tile_aot_function",
    "indexed_product_aot_function",
    "product_expansion_aot_function",
    "matrix_context",
    "matrix_replay_allowed",
    "small_matrix_aot_functions",
    "wide_matrix_aot_functions",
]
