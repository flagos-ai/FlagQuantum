"""Tensor-network simulation interfaces."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .entrypoints import (
        run_tensor_network as run_tensor_network,
    )
    from .entrypoints import (
        tensor_network_amplitude as tensor_network_amplitude,
    )
    from .entrypoints import (
        tensor_network_amplitudes as tensor_network_amplitudes,
    )
    from .entrypoints import (
        tensor_network_expectations as tensor_network_expectations,
    )
    from .local import (
        build_shape_only_tensor_network as build_shape_only_tensor_network,
    )
    from .local import (
        tensor_network_contraction_peak_bytes as tensor_network_contraction_peak_bytes,
    )

_EXPORT_MODULES = {
    "build_shape_only_tensor_network": ".local",
    "run_tensor_network": ".entrypoints",
    "tensor_network_amplitude": ".entrypoints",
    "tensor_network_amplitudes": ".entrypoints",
    "tensor_network_contraction_peak_bytes": ".local",
    "tensor_network_expectations": ".entrypoints",
}

__all__ = tuple(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({name for name in globals() if name.startswith("_")} | set(__all__))
