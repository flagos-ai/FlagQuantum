"""Kernel compiler provenance resolved from installed package metadata."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from functools import lru_cache
from importlib import import_module, metadata
from inspect import getmodulename
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from flagquantum.errors import CapabilityError

if TYPE_CHECKING:
    import torch


def _triton_module_owners() -> Iterator[str]:
    """Read ownership declarations and check only relevant wheel records."""
    for distribution in metadata.distributions():
        declared = (distribution.read_text("top_level.txt") or "").split()
        if declared:
            if "triton" in declared:
                yield distribution.metadata["Name"]
            continue
        record = distribution.read_text("RECORD")
        paths = (
            (row[0] for row in csv.reader(record.splitlines()) if row)
            if record
            else map(str, distribution.files or ())
        )
        for raw in paths:
            if not raw.startswith(("triton", "./")):
                continue
            path = PurePosixPath(raw)
            name = path.parts[0] if len(path.parts) > 1 else getmodulename(raw)
            if name == "triton" and distribution.locate_file(path).exists():
                yield distribution.metadata["Name"]
                break


@lru_cache(maxsize=1)
def triton_compiler_provenance() -> tuple[str | None, str | None, str, str]:
    """Resolve which distribution installed ``triton`` without importing it."""

    owners = tuple(
        sorted(
            {owner.casefold().replace("_", "-") for owner in _triton_module_owners()}
        )
    )
    if not owners:
        return None, None, "unknown", "missing"
    if len(owners) != 1:
        return None, None, "unknown", "ambiguous"

    distribution = owners[0]
    try:
        version = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return distribution, None, "unknown", "missing_metadata"

    if distribution == "triton":
        return distribution, version, "direct", "resolved"
    if distribution == "flagtree":
        return distribution, version, "flagtree", "resolved"
    return distribution, version, "unknown", "unsupported_distribution"


def require_nvidia_triton_target(device: str | torch.device) -> None:
    """Check the actual Triton target for the device about to launch a kernel."""
    import torch

    try:
        with torch.cuda.device(device):
            runtime = import_module("triton.runtime")
            if runtime.driver.active.get_current_target().backend != "cuda":
                raise RuntimeError("the active Triton target is not NVIDIA CUDA")
    except (ImportError, OSError, RuntimeError) as error:
        raise CapabilityError(
            f"Triton CUDA kernels are unavailable: {error}"
        ) from error


__all__ = ("require_nvidia_triton_target", "triton_compiler_provenance")
