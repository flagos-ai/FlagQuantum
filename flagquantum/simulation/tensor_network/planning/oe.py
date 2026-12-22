"""Optional opt_einsum optimizer protocol.

Derived from ``cotengra/oe.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or find_spec("opt_einsum") is None:

    class PathOptimizer:
        """Stateful path optimizer contract when opt_einsum is absent."""

        def _check_args_against_first_call(
            self, inputs: Any, output: Any, size_dict: Any
        ) -> None:
            args = (inputs, output, size_dict)
            if not hasattr(self, "_first_call_args"):
                self._first_call_args = args
            elif self._first_call_args != args:
                raise ValueError(
                    "Contraction changed. Use a separate optimizer instance."
                )

        def __call__(
            self, inputs: Any, output: Any, size_dict: Any, memory_limit: Any = None
        ) -> Any:
            raise NotImplementedError("Subclasses must implement path search")

else:
    from opt_einsum.paths import PathOptimizer as PathOptimizer

opt_einsum_installed = find_spec("opt_einsum") is not None


def get_path_fn(name: str) -> Any:
    """Resolve an external preset when the optional package is installed."""
    if not opt_einsum_installed:
        raise NotImplementedError("opt_einsum not installed")
    from opt_einsum.paths import get_path_fn as lookup

    return lookup(name)


def register_path_fn(name: str, fn: Any) -> None:
    """Register a native optimizer in the optional external registry."""
    if not opt_einsum_installed:
        import warnings

        warnings.warn("opt_einsum not installed", stacklevel=2)
        return
    from opt_einsum.paths import register_path_fn as register

    register(name, fn)
