"""Verify artifact provenance and source digests before loading CUDA binaries."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from .catalog import (
    _ARTIFACTS,
    _FACTOR_SHARED,
    _SOURCE_FILES,
    BLOCK,
    EXPANSION_BLOCK,
    FACTOR_QUAD_BLOCK,
    FACTOR_TRIPLE_BLOCK,
    PRODUCT_BLOCK,
    SHARD_ABI,
    TRITON_VERSION,
    WIDE_MATRIX_BLOCK,
    ArtifactKind,
)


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
        "block": (
            SHARD_ABI[kind][2]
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
            }.get(kind, BLOCK)
        ),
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
            (Path(__file__).parents[1] / "tiles/small.py").read_bytes()
        ).hexdigest()
    except OSError:
        return None


def _source_digest(kind: ArtifactKind) -> str | None:
    if kind in ("matrix1", "matrix2"):
        return _small_matrix_source_digest()
    files = _SOURCE_FILES.get(kind)
    return _source_files_digest(files) if files else None


@lru_cache(maxsize=32)
def _source_files_digest(files: tuple[str, ...]) -> str | None:
    """Share file reads across variants with identical ordered dependencies."""
    digest = hashlib.sha256()
    try:
        for name in files:
            digest.update(name.encode("ascii"))
            digest.update(
                hashlib.sha256(
                    (Path(__file__).parents[1] / (name + ".py")).read_bytes()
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


@lru_cache(maxsize=8)
def _artifact_directory(override: str | None) -> Path:
    return Path(override) if override else Path(__file__).parent.with_name("_cuda_aot")
