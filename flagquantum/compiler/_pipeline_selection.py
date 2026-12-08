"""Select the installed compiler backend while honoring existing overrides."""

from functools import cache
from importlib.util import find_spec
from os import getenv


@cache
def _has_upstream_compiler() -> bool:
    return find_spec("flagquantum.compiler._upstream_compiler") is not None


def _rust_pipeline_setting(variable: str) -> str | None:
    requested = getenv(variable)
    if requested is not None:
        return requested
    return "sabre" if _has_upstream_compiler() else None
