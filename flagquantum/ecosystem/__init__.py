"""Optional control-plane adapters for external quantum frameworks.

Interop modules translate at the FlagQuantum IR boundary. Importing this
package never imports an external framework or changes runtime selection.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .conformance import (
    InteropConformanceCaseResult,
    InteropConformanceResult,
    InteropConformanceViolation,
    InteropRejectionCase,
    InteropRoundTripCase,
    run_adapter_conformance,
    semantic_fingerprint,
)
from .contracts import (
    INTEROP_API_VERSION,
    InteropAdapter,
    InteropConversionError,
    InteropConversionIssue,
    InteropConversionReport,
    InteropDependencyError,
    InteropError,
    InteropExportResult,
    InteropImportResult,
)
from .registry import DEFAULT_INTEROP_REGISTRY as DEFAULT_INTEROP_REGISTRY
from .registry import (
    InteropAdapterSpec,
    InteropRegistry,
    InteropRegistryError,
    available_adapters,
    get_adapter,
)

__all__ = (
    "INTEROP_API_VERSION",
    "InteropAdapter",
    "InteropAdapterSpec",
    "InteropConformanceCaseResult",
    "InteropConformanceResult",
    "InteropConformanceViolation",
    "InteropConversionError",
    "InteropConversionIssue",
    "InteropConversionReport",
    "InteropDependencyError",
    "InteropError",
    "InteropExportResult",
    "InteropImportResult",
    "InteropRejectionCase",
    "InteropRegistry",
    "InteropRegistryError",
    "InteropRoundTripCase",
    "available_adapters",
    "get_adapter",
    "run_adapter_conformance",
    "semantic_fingerprint",
)


def __getattr__(name: str) -> Any:
    if name == "braket":
        return import_module(".braket", __name__)
    if name == "cirq":
        return import_module(".cirq", __name__)
    if name == "cudaq":
        return import_module(".cudaq", __name__)
    if name == "pennylane":
        return import_module(".pennylane", __name__)
    if name == "qiskit":
        return import_module(".qiskit", __name__)
    if name == "simulators":
        return import_module(".simulators", __name__)
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
