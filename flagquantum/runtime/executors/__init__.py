"""Internal runtime executors grouped by numerical representation.

Import an executor module explicitly so optional dependencies stay lazy:
``flagquantum.runtime.executors.statevector`` or
``flagquantum.runtime.executors.mps``.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

__all__ = ("jax", "mps", "stabilizer", "statevector", "tensor_network")


def __getattr__(name: str) -> ModuleType:
    if name == "jax":
        module = import_module("flagquantum.runtime.executors.jax")
    elif name == "mps":
        module = import_module("flagquantum.runtime.executors.mps")
    elif name == "stabilizer":
        module = import_module("flagquantum.runtime.executors.stabilizer")
    elif name == "statevector":
        module = import_module("flagquantum.runtime.executors.statevector")
    elif name == "tensor_network":
        module = import_module("flagquantum.runtime.executors.tensor_network")
    else:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from KeyError(name)
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
