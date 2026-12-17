"""Load and launch optional offline Triton statevector kernels."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal, get_args

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

ARTIFACT_NAME = "runtime_tile_sm80_w3"
KERNEL_NAME = "_apply_runtime_amplitude_tile"
DENSE_ARTIFACT_NAME = "dense_tile_sm80_w3"
DENSE_KERNEL_NAME = "_apply_precomposed_matrix3"
STRIDED_ARTIFACT_NAME = "strided_tile_sm80_w3"
STRIDED_KERNEL_NAME = "_apply_strided_matrix3"
BLOCK = 64
THREADS = 128
PRODUCT_BLOCK = 256
EXPANSION_BLOCK = 512
WIDE_MATRIX_BLOCK = 128
FACTOR_TRIPLE_BLOCK = 16
FACTOR_TRIPLE_SHARED = 8192
FACTOR_QUAD_BLOCK = 8
_FACTOR_SHARED = {
    "staggered": 8192,
    "factor-triple": FACTOR_TRIPLE_SHARED,
    "factor-quad": 8192,
    "factor-bridge": 8192,
    "factor-chain": 8192,
    "factor-star": 8192,
    "factor-mixed": 8192,
    "factor-ring": 8192,
}
TRITON_VERSION = "3.7.1"
_module_lock = Lock()
ArtifactKind = Literal[
    "shard-bridge1",
    "shard-bridge2",
    "shard-bridge4",
    "shard-bridge5",
    "shard-bridge6",
    "shard-bridge8",
    "shard-bridge9",
    "shard-bridge10",
    "shard-bridge32",
    "shard-bridge33",
    "shard-bridge34",
    "shard-bridge40",
    "shard-bridge41",
    "shard-bridge42",
    "shard-bridge44",
    "shard-bridge45",
    "shard-bridge46",
    "shard-tile2",
    "shard-tile3",
    "shard-tile4",
    "shard-tile5",
    "shard-tile6",
    "shard-tile7",
    "shard-tile8",
    "shard-single",
    "shard-transpose",
    "shard-receive-cx",
    "shard-joint2",
    "shard-joint3",
    "shard-sector-pack2",
    "shard-sector-pack3",
    "shard-sector-unpack2",
    "shard-sector-unpack3",
    "shard-cx",
    "shard-network",
    "shard-parity",
    "shard-involution",
    "shard-word",
    "shard-rotate2",
    "shard-rotate4",
    "shard-gather2",
    "shard-gather4",
    "runtime",
    "dense",
    "strided",
    "inplace",
    "inplace-strided",
    "matrix1",
    "matrix2",
    "product-prefix",
    "wide-product-prefix",
    "product-expansion",
    "phase-rotation",
    "parity-phases",
    "staggered",
    "factor-pair",
    "factor-triple",
    "factor-quad",
    "factor-bridge",
    "factor-chain",
    "factor-star",
    "factor-mixed",
    "factor-ring",
    "grouped-matrix",
    "wide-matrix1",
    "wide-matrix2",
]
WideArtifactKind = Literal[
    "phase-rotation",
    "parity-phases",
    "staggered",
    "factor-pair",
    "factor-triple",
    "factor-quad",
    "factor-bridge",
    "factor-chain",
    "factor-star",
    "factor-mixed",
    "factor-ring",
    "grouped-matrix",
    "wide-matrix1",
    "wide-matrix2",
    "matrix1",
    "matrix2",
]
_HOPPER_ONLY = frozenset({"factor-star", "factor-mixed", "factor-ring"})


def wide_artifact_kinds(arch: int) -> tuple[WideArtifactKind, ...]:
    """Return the wide kernels packaged for a supported CUDA architecture."""
    return tuple(
        kind
        for kind in get_args(WideArtifactKind)
        if arch == 90 or kind not in _HOPPER_ONLY
    )


_ARTIFACTS: dict[ArtifactKind, tuple[str, str, int, int]] = {
    "runtime": (ARTIFACT_NAME, KERNEL_NAME, THREADS, 3),
    "dense": (DENSE_ARTIFACT_NAME, DENSE_KERNEL_NAME, THREADS, 3),
    "strided": (STRIDED_ARTIFACT_NAME, STRIDED_KERNEL_NAME, 64, 3),
    "inplace": ("inplace_tile_sm80_w3", "_apply_inplace_matrix3", THREADS, 3),
    "inplace-strided": ("inplace_strided_sm80_w3", "_apply_inplace_matrix3", 64, 3),
    "matrix1": ("matrix_sm80_w1", "_apply_small_matrix", 64, 1),
    "matrix2": ("matrix_sm80_w2", "_apply_small_matrix", 64, 2),
    "product-prefix": (
        "product_prefix_sm80",
        "_materialize_indexed_product",
        THREADS,
        0,
    ),
    "wide-product-prefix": (
        "wide_product_prefix_sm80",
        "_materialize_wide_indexed_product",
        THREADS,
        0,
    ),
    "product-expansion": (
        "product_expansion_sm80",
        "_expand_indexed_state",
        THREADS,
        0,
    ),
    "phase-rotation": ("phase_rotation_sm80", "_phase_rotation", THREADS, 1),
    "parity-phases": ("parity_phases_sm80", "_parity_phases", THREADS, 2),
    "staggered": ("staggered_sm80", "_staggered_factors", THREADS, 8),
    "factor-pair": ("factor_pair_sm80", "_apply_factor_pair", THREADS, 4),
    "factor-triple": ("factor_triple_sm80", "_apply_factor_triple", THREADS, 6),
    "factor-quad": ("factor_quad_sm80", "_apply_factor_quad", THREADS, 8),
    "factor-bridge": ("factor_bridge_sm80", "_apply_factor_bridge", THREADS, 8),
    "factor-chain": ("factor_chain_sm80", "_apply_factor_chain", THREADS, 8),
    "factor-star": ("factor_star_sm80", "_apply_factor_star", THREADS, 8),
    "factor-mixed": ("factor_mixed_sm80", "_apply_factor_mixed", THREADS, 8),
    "factor-ring": ("factor_ring_sm80", "_apply_factor_ring", THREADS, 8),
    "grouped-matrix": ("grouped_matrix_sm80", "apply_grouped_matrix", THREADS, 2),
    "wide-matrix1": ("wide_matrix_sm80_w1", "_apply_wide_small_matrix", THREADS, 1),
    "wide-matrix2": ("wide_matrix_sm80_w2", "_apply_wide_small_matrix", THREADS, 2),
}
# Symbol, logical width, block size, dynamic shared bytes, pointer and scalar counts.
# One missing parent per connected path. A disconnected second
# path can also omit its connector and either or both outer slots.
BRIDGE_MASKS = (1, 2, 4, 5, 6, 8, 9, 10, 32, 33, 34, 40, 41, 42, 44, 45, 46)

SHARD_ABI: dict[str, tuple[str, int, int, int, int, int]] = {
    **{
        f"shard-tile{w}": (
            "_tile",
            w,
            64 if w == 2 else 1 << max(3, 10 - w),
            shared,
            1 + (w + 1) // 2,
            4,
        )
        for w, shared in enumerate((1024, 0, 4096, 4096, 4096, 4096, 8192), 2)
    },
    "shard-single": ("_single", 1, 256, 0, 2, 2),
    "shard-cx": ("_cx", 2, 256, 0, 1, 3),
    "shard-transpose": ("_transpose", 1, 256, 0, 3, 3),
    "shard-receive-cx": ("_receive_cx", 2, 256, 0, 3, 3),
    "shard-joint2": ("_joint2", 2, 128, 0, 5, 2),
    "shard-joint3": ("_joint3", 3, 128, 0, 6, 2),
    "shard-sector-pack2": ("_move_sectors", 2, 256, 0, 2, 5),
    "shard-sector-pack3": ("_move_sectors", 3, 256, 0, 2, 5),
    "shard-sector-unpack2": ("_move_sectors", 2, 256, 2048, 2, 5),
    "shard-sector-unpack3": ("_move_sectors", 3, 256, 2048, 2, 5),
    "shard-parity": ("_parity", 0, 256, 0, 1, 2),
    "shard-involution": ("_involution", 0, 256, 2048, 3, 1),
    "shard-network": ("_network", 0, 256, 2048, 4, 1),
    **{
        # With the second path empty, Triton removes both lane swaps.
        f"shard-bridge{mask}": (
            "_apply_factor_bridge",
            8,
            8,
            0 if mask & 44 == 44 else 8192,
            8,
            4,
        )
        for mask in BRIDGE_MASKS
    },
    "shard-word": ("_dense_word", 4, 64, 10240, 2, 2),
    **{
        f"shard-{op}{w}": ("_rotations", w, 128, 0, 8, 9)
        for w in (2, 4)
        for op in ("rotate", "gather")
    },
}
for _kind, (_symbol, _width, _block, _shared, _, _) in SHARD_ABI.items():
    _ARTIFACTS[_kind] = (_kind.replace("-", "_") + "_sm80", _symbol, THREADS, _width)
    _FACTOR_SHARED[_kind] = _shared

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
    data = getattr(os.environ, "_data", None)
    if (
        sys.implementation.name == "cpython"
        and type(data) is dict
        and data is getattr(getattr(os, "environb", None), "_data", None)
    ):
        return not data.keys().isdisjoint(_JIT_KEYS)
    return any(key in os.environ for key in _TRITON_JIT_ENV)


@lru_cache(maxsize=2)
def _bundled_index(directory: Path) -> dict[str, object] | None:
    """Use the wheel index only for packaged artifacts. Older wheels have sidecars."""
    if directory != _artifact_directory(None):
        return None
    try:
        entries = json.loads((directory / "index-v1.json").read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}
    return entries if isinstance(entries, dict) else {}


@lru_cache(maxsize=8)
def _artifact_present(directory: Path, name: str) -> bool:
    index = _bundled_index(directory)
    if index is not None:
        return name in index
    return (directory / f"{name}.json").is_file()


def _artifact_name(kind: ArtifactKind, arch: int) -> str:
    return _ARTIFACTS[kind][0].replace("sm80", f"sm{arch}")


def _identity(
    source_key: str,
    *,
    kind: ArtifactKind = "runtime",
    source_file: bool = False,
    arch: int = 80,
) -> dict[str, str | int]:
    _, kernel, threads, width = _ARTIFACTS[kind]
    return {
        "abi": 1,
        "target": f"sm{arch}",
        "block": SHARD_ABI[kind][2]
        if kind in SHARD_ABI
        else {
            "product-prefix": PRODUCT_BLOCK,
            "wide-product-prefix": PRODUCT_BLOCK,
            "product-expansion": EXPANSION_BLOCK,
            "phase-rotation": 256,
            "parity-phases": 256,
            "staggered": FACTOR_QUAD_BLOCK,
            "factor-pair": WIDE_MATRIX_BLOCK,
            "factor-triple": FACTOR_TRIPLE_BLOCK,
            "factor-quad": FACTOR_QUAD_BLOCK,
            "factor-bridge": FACTOR_QUAD_BLOCK,
            "factor-chain": FACTOR_QUAD_BLOCK,
            "factor-star": FACTOR_QUAD_BLOCK,
            "factor-mixed": FACTOR_QUAD_BLOCK,
            "factor-ring": FACTOR_QUAD_BLOCK,
            "grouped-matrix": WIDE_MATRIX_BLOCK,
            "wide-matrix1": WIDE_MATRIX_BLOCK,
            "wide-matrix2": WIDE_MATRIX_BLOCK,
        }.get(kind, BLOCK),
        "threads": threads,
        "width": width,
        "kernel": kernel,
        "triton": TRITON_VERSION,
        **({"shared_bytes": _FACTOR_SHARED[kind]} if kind in _FACTOR_SHARED else {}),
        ("source_sha256" if source_file else "source_key"): source_key,
    }


@lru_cache(maxsize=48)
def _read_binary(
    directory: Path,
    source_key: str,
    *,
    kind: ArtifactKind = "runtime",
    source_file: bool = False,
    arch: int = 80,
) -> bytes | None:
    name = _artifact_name(kind, arch)
    try:
        index = _bundled_index(directory)
        manifest = (
            index.get(name)
            if index is not None
            else json.loads((directory / f"{name}.json").read_text())
        )
        if not isinstance(manifest, dict):
            return None
        binary = (directory / f"{name}.cubin").read_bytes()
    except (OSError, ValueError):
        return None
    if manifest != {
        **_identity(source_key, arch=arch, kind=kind, source_file=source_file),
        "sha256": hashlib.sha256(binary).hexdigest(),
    }:
        return None
    return binary


@lru_cache(maxsize=1)
def _small_matrix_source_digest() -> str | None:
    try:
        return hashlib.sha256(
            Path(__file__).with_name("small_matrix.py").read_bytes()
        ).hexdigest()
    except OSError:
        return None


# Include local JIT helpers as well as the entry points. A missing file
# disables the fast path, and older cache-key manifests still use Triton.
_SOURCE_FILES = {
    **{
        k: (
            ("shard_jit", "factor_quad", "program", "inplace_matrix")
            if k.startswith("shard-tile")
            else (
                "shard_precompiled",
                "gate_jit",
                "shard_jit",
                "factor_quad",
                "program",
                "inplace_matrix",
            )
        )
        for k in SHARD_ABI
    },
    **{
        f"shard-bridge{mask}": ("factor_bridge", "factor_quad", "inplace_matrix")
        for mask in BRIDGE_MASKS
    },
    "shard-parity": ("shard_involution",),
    "shard-involution": ("shard_involution",),
    "shard-receive-cx": ("shard_receive", "program", "inplace_matrix"),
    "shard-joint2": ("shard_joint_receive", "program", "inplace_matrix"),
    "shard-joint3": ("shard_joint_receive", "program", "inplace_matrix"),
    "shard-sector-pack2": ("shard_sectors",),
    "shard-sector-pack3": ("shard_sectors",),
    "shard-sector-unpack2": ("shard_sectors",),
    "shard-sector-unpack3": ("shard_sectors",),
    "product-prefix": ("product_prefix",),
    "wide-product-prefix": ("product_prefix",),
    "product-expansion": ("product_prefix",),
    "wide-matrix1": ("program",),
    "wide-matrix2": ("program",),
    "factor-pair": ("factor_pair", "inplace_matrix"),
    "factor-triple": ("factor_triple", "inplace_matrix"),
    "factor-quad": ("factor_quad", "inplace_matrix"),
    "factor-bridge": ("factor_bridge", "factor_quad", "inplace_matrix"),
    "factor-chain": ("factor_tile", "factor_quad", "inplace_matrix"),
    "factor-star": ("factor_paths", "factor_tile", "factor_quad", "inplace_matrix"),
    "factor-mixed": ("factor_paths", "factor_tile", "factor_quad", "inplace_matrix"),
    "factor-ring": ("factor_paths", "factor_tile", "factor_quad", "inplace_matrix"),
    "grouped-matrix": ("grouped_matrix", "inplace_matrix"),
    "phase-rotation": ("layers", "factor_quad", "inplace_matrix"),
    "parity-phases": ("layers", "factor_quad", "inplace_matrix"),
    "staggered": ("layers", "factor_quad", "inplace_matrix"),
}


@lru_cache(maxsize=32)
def _source_digest(kind: ArtifactKind) -> str | None:
    if kind in ("matrix1", "matrix2"):
        return _small_matrix_source_digest()
    files = _SOURCE_FILES.get(kind)
    if not files:
        return None
    digest = hashlib.sha256()
    try:
        for name in files:
            digest.update(name.encode("ascii"))
            digest.update(
                hashlib.sha256(
                    Path(__file__).with_name(name + ".py").read_bytes()
                ).digest()
            )
    except OSError:
        return None
    return digest.hexdigest()


def _source_binary(directory: Path, kind: ArtifactKind, arch: int) -> bytes | None:
    digest = _source_digest(kind)
    if digest is None:
        return None
    return _read_binary(directory, digest, kind=kind, source_file=True, arch=arch)


@lru_cache(maxsize=4)
def _is_direct_triton_installation(origin: str) -> bool:
    from importlib import metadata

    from flagquantum.simulation.kernels.provenance import triton_compiler_provenance

    if triton_compiler_provenance() != ("triton", TRITON_VERSION, "direct", "resolved"):
        return False
    try:
        installed = Path(
            metadata.distribution("triton").locate_file("triton/__init__.py")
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


@lru_cache(maxsize=8)
def _artifact_directory(override: str | None) -> Path:
    return Path(override) if override else Path(__file__).with_name("_cuda_aot")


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
    from .small_matrix import _apply_small_matrix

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
            from .small_matrix import _apply_small_matrix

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
        functions = small_matrix_aot_functions(device, (width,))
        return None if functions is None else functions[width]

    arch = _device_arch(device)
    if arch is None:
        return None
    directory = _artifact_directory(os.environ.get("FQ_TRITON_AOT_DIRECTORY"))
    if (
        not _artifact_present(directory, _artifact_name(kind, arch))
        or not _triton_allows_aot()
    ):
        return None

    from .amplitude_tile import (
        _apply_precomposed_matrix3,
        _apply_runtime_amplitude_tile,
        _apply_strided_matrix3,
    )

    if kind in {"inplace", "inplace-strided"}:
        from .inplace_matrix import _apply_inplace_matrix3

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

    from .factor_bridge import _apply_factor_bridge
    from .factor_pair import _apply_factor_pair
    from .factor_paths import (
        _apply_factor_mixed,
        _apply_factor_ring,
        _apply_factor_star,
    )
    from .factor_quad import _apply_factor_quad
    from .factor_tile import _apply_factor_chain
    from .factor_triple import _apply_factor_triple
    from .grouped_matrix import apply_grouped_matrix
    from .layers import _parity_phases, _phase_rotation, _staggered_factors
    from .program import _apply_matrix, _apply_wide_small_matrix
    from .small_matrix import _apply_small_matrix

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


def pack_quad_bits(bits: tuple[int, ...]) -> tuple[int, ...]:
    ordered = tuple(sorted(bits))
    return tuple(
        sum(bit << (5 * index) for index, bit in enumerate(block))
        for block in (bits[:4], bits[4:], ordered[:4], ordered[4:])
    )


def pack_factor_bits(bits: tuple[int, ...]) -> tuple[int, int]:
    """Pack six five-bit positions into each of two runtime scalars."""
    factor_bits = sum(bit << (5 * index) for index, bit in enumerate(bits))
    ordered_bits = sum(bit << (5 * index) for index, bit in enumerate(sorted(bits)))
    return factor_bits, ordered_bits


def _path_operands(
    kind: WideArtifactKind,
    matrices: tuple[torch.Tensor, ...],
    bits: tuple[int, ...],
    size: int,
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
    """Map two ordered four-qubit groups to the canonical tile axes."""
    width = 4 if kind == "factor-ring" else 3
    if (
        len(bits) != 4 * width
        or len(matrices) != 2 * width
        or len(set(bits)) != 8
        or min(bits) < 0
        or max(bits) >= size.bit_length() - 1
        or size % (256 * FACTOR_QUAD_BLOCK)
    ):
        raise ValueError("Invalid eight-wire tile layout")
    operands = list(matrices)
    paths = []
    for start in (0, width):
        pairs = [bits[2 * i : 2 * i + 2] for i in range(start, start + width)]
        first, middle, last = pairs[:3]
        b, c = middle if middle[0] in first else middle[::-1]
        if b not in first:
            raise ValueError("Disconnected path")
        a = first[1 - first.index(b)]
        if kind == "factor-star" or (kind == "factor-mixed" and start == 0):
            d = last[1] if last[0] == b else last[0]
            path = (b, a, c, d)
            edges = ((b, a), (b, c), (b, d))
        else:
            d = last[1] if last[0] == c else last[0]
            path = (a, b, c, d)
            edges = ((a, b), (b, c), (c, d))
            if width == 4:
                edges += ((d, a),)
        paths.append(path)
        for i, (pair, edge) in enumerate(zip(pairs, edges, strict=True), start):
            if pair == edge:
                continue
            if pair != edge[::-1]:
                raise ValueError("Unexpected edge in four-wire tile")
            operands[i] = _reverse_pair(matrices[i])
    return tuple(operands), paths[1] + paths[0]


def _reverse_pair(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).contiguous().view(4, 4)


def _bridge_operands(
    matrices: tuple[torch.Tensor, ...], bits: tuple[int, ...], size: int
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
    """Place the connecting gates on the middle two bits of each nibble."""
    if (
        len(bits) != 12
        or len(matrices) != 6
        or len(set(bits[:8])) != 8
        or min(bits) < 0
        or max(bits) >= size.bit_length() - 1
        or size % (256 * FACTOR_QUAD_BLOCK)
    ):
        raise ValueError("Invalid eight-wire bridge layout")
    order = list(bits[:8])
    operands = list(matrices)
    for i, wire in enumerate(bits[8:]):
        start = 2 * i
        if wire not in bits[start : start + 2]:
            raise ValueError("Bridge gate must connect the two preceding pairs")
        if order[start + 1 - i % 2] != wire:
            order[start], order[start + 1] = order[start + 1], order[start]
            operands[i] = _reverse_pair(matrices[i])
    return tuple(operands), tuple(order)


def launch_wide_matrix_aot(
    function: ct.c_void_p,
    kind: WideArtifactKind,
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, ...],
    bits: tuple[int, ...],
) -> torch.Tensor:
    size = state.numel()
    output = torch.empty_like(state)
    if kind in {"phase-rotation", "parity-phases", "staggered"}:
        groups = (
            size
            // {
                "phase-rotation": 512,
                "parity-phases": 256,
                "staggered": 256 * FACTOR_QUAD_BLOCK,
            }[kind]
        )
        _launch(
            function,
            (state, *matrices, output),
            bits,
            groups,
            THREADS,
            shared_bytes=_FACTOR_SHARED.get(kind, 0),
        )
    elif kind in {"matrix1", "matrix2"}:
        launch_small_matrix_aot(function, state, matrices[0], output, bits)
    elif kind in (
        "factor-bridge",
        "factor-chain",
        "factor-star",
        "factor-mixed",
        "factor-ring",
    ):
        if kind == "factor-bridge":
            operands, order = _bridge_operands(matrices, bits, size)
        else:
            operands, order = _path_operands(kind, matrices, bits, size)
        _launch(
            function,
            (state, *operands, output),
            pack_quad_bits(order),
            size // (256 * FACTOR_QUAD_BLOCK),
            THREADS,
            shared_bytes=_FACTOR_SHARED[kind],
        )
    elif kind == "factor-quad":
        groups = size // 256
        _launch(
            function,
            (state, *matrices, output),
            (groups, *pack_quad_bits(bits)),
            groups // FACTOR_QUAD_BLOCK,
            THREADS,
            shared_bytes=_FACTOR_SHARED[kind],
        )
    elif kind == "factor-triple":
        groups = size // 64
        _launch(
            function,
            (state, *matrices, output),
            (groups, *pack_factor_bits(bits)),
            groups // FACTOR_TRIPLE_BLOCK,
            THREADS,
            shared_bytes=FACTOR_TRIPLE_SHARED,
        )
    else:
        groups = size >> (
            4 if kind == "factor-pair" else 2 if kind == "grouped-matrix" else 0
        )
        wide_scalar = kind in {"wide-matrix1", "wide-matrix2"}
        scalars = (groups, bits[0], 0) if kind == "wide-matrix1" else (groups, *bits)
        _launch(
            function,
            (state, *matrices, output),
            scalars,
            groups // WIDE_MATRIX_BLOCK,
            _ARTIFACTS[kind][2],
            first_scalar_int64=wide_scalar,
        )
    return output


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

    from .product_prefix import (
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


def launch_indexed_product_aot(
    function: int,
    left: torch.Tensor,
    right: torch.Tensor,
    index_map: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    size = 1 << n_qubits
    state = torch.empty((1, size), dtype=left.dtype, device=left.device)
    stream = torch.get_device_module(left.device).current_stream(left.device)
    for operand in (left, right, index_map):
        operand.record_stream(stream)
    _launch(
        ct.c_void_p(function),
        (left, right, index_map, state),
        (n_qubits // 2,),
        size // PRODUCT_BLOCK,
        _ARTIFACTS["product-prefix"][2],
    )
    return state


def launch_product_expansion_aot(
    function: int,
    compact: torch.Tensor,
    index_map: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    size = 1 << n_qubits
    state = torch.empty((1, size), dtype=compact.dtype, device=compact.device)
    index_map.record_stream(
        torch.get_device_module(compact.device).current_stream(compact.device)
    )
    _launch(
        ct.c_void_p(function),
        (compact, index_map, state),
        (n_qubits // 2,),
        size // EXPANSION_BLOCK,
        _ARTIFACTS["product-expansion"][2],
    )
    return state


def launch_small_matrix_aot(
    function: ct.c_void_p,
    state: torch.Tensor,
    matrix: torch.Tensor,
    output: torch.Tensor,
    bits: tuple[int, ...],
) -> None:
    size = state.numel()
    first, second = bits if len(bits) == 2 else (bits[0], 0)
    threads = _ARTIFACTS["matrix1" if len(bits) == 1 else "matrix2"][2]
    _launch(
        function,
        (state, matrix, output),
        (size, first, second),
        (size + BLOCK - 1) // BLOCK,
        threads,
    )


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
    _launch(function, (state, matrix, gates, output), (*bits, length), grid, THREADS)


def launch_dense_tile_aot(
    function: ct.c_void_p,
    state: torch.Tensor,
    matrix: torch.Tensor,
    output: torch.Tensor,
    bits: tuple[int, ...],
    grid: int,
    *,
    strided: bool = False,
) -> None:
    threads = _ARTIFACTS["strided"][2] if strided else THREADS
    _launch(function, (state, matrix, output), bits, grid, threads)


def launch_inplace_tile_aot(
    function: ct.c_void_p,
    state: torch.Tensor,
    matrix: torch.Tensor,
    bits: tuple[int, ...],
    grid: int,
    *,
    kind: Literal["inplace", "inplace-strided"],
) -> None:
    _launch(function, (state, matrix), bits, grid, _ARTIFACTS[kind][2])


def _launch(
    function: ct.c_void_p,
    tensors: tuple[torch.Tensor, ...],
    scalar_arguments: tuple[int, ...],
    grid: int,
    threads: int,
    *,
    first_scalar_int64: bool = False,
    shared_bytes: int = 0,
) -> None:
    arguments = (
        *(ct.c_uint64(tensor.data_ptr()) for tensor in tensors),
        *(
            ct.c_int64(value) if first_scalar_int64 and i == 0 else ct.c_int32(value)
            for i, value in enumerate(scalar_arguments)
        ),
        ct.c_uint64(0),
        ct.c_uint64(0),
    )
    params = (ct.c_void_p * len(arguments))(
        *(ct.addressof(argument) for argument in arguments)
    )
    device = tensors[0].device
    with torch.get_device_module(device).device(device):
        stream = torch.get_device_module(device).current_stream(device)
        _submit(function, grid, threads, shared_bytes, stream.cuda_stream, params)
        for tensor in tensors:
            tensor.record_stream(stream)


def _submit(
    function: ct.c_void_p,
    grid: int,
    threads: int,
    shared_bytes: int,
    stream: int,
    params: ct.Array[ct.c_void_p],
) -> None:
    status = _driver().cuLaunchKernel(
        function,
        grid,
        1,
        1,
        threads,
        1,
        1,
        shared_bytes,
        stream,
        params,
        None,
    )
    if status:
        raise RuntimeError(
            f"offline Triton CUDA tile launch failed with status {status}"
        )
