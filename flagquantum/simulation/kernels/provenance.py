"""Kernel compiler provenance resolved from installed package metadata."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module, metadata


@lru_cache(maxsize=1)
def triton_compiler_provenance() -> tuple[str | None, str | None, str, str]:
    """Resolve which distribution installed ``triton`` without importing it."""

    module_owners = metadata.packages_distributions().get("triton", ())
    owners = tuple(
        sorted({owner.casefold().replace("_", "-") for owner in module_owners})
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


def require_nvidia_triton_target() -> None:
    """Check that the active Triton compiler supports the NVIDIA CUDA family."""
    runtime = import_module("triton.runtime")
    if runtime.driver.active.get_current_target().backend != "cuda":
        raise RuntimeError("the active Triton target is not NVIDIA CUDA")


__all__ = ("require_nvidia_triton_target", "triton_compiler_provenance")
