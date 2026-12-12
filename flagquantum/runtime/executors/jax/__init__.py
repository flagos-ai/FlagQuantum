"""Optional JAX backend boundary.

Importing this module exposes contracts without initializing JAX devices.
The optional dependency is loaded only when an execution function is called.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = (
    "JAXDistributedQuantumPlan",
    "compile_quantum_kernel",
    "plan_jax_distributed_quantum_backend",
    "plan_jax_sharded_mps_training",
    "plan_jax_sharded_statevector_training",
    "run_jax_sharded_mps",
    "run_jax_sharded_statevector",
    "run_jax_sharded_tensor_network",
)


def __getattr__(name: str) -> Any:
    if name == "JAXDistributedQuantumPlan":
        return getattr(
            import_module("flagquantum.runtime.executors.jax.planning_core"),
            "JAXDistributedQuantumPlan",
        )
    if name == "compile_quantum_kernel":
        return getattr(
            import_module("flagquantum.runtime.executors.jax.kernel"),
            "compile_quantum_kernel",
        )
    if name == "plan_jax_distributed_quantum_backend":
        return getattr(
            import_module("flagquantum.runtime.executors.jax.backend_dispatch"),
            "plan_jax_distributed_quantum_backend",
        )
    if name == "plan_jax_sharded_mps_training":
        return getattr(
            import_module("flagquantum.runtime.executors.jax.mps.planning"),
            "plan_jax_sharded_mps_training",
        )
    if name == "plan_jax_sharded_statevector_training":
        return getattr(
            import_module("flagquantum.runtime.executors.jax.statevector.training"),
            "plan_jax_sharded_statevector_training",
        )
    if name == "run_jax_sharded_mps":
        return getattr(
            import_module("flagquantum.runtime.executors.jax.mps.execution"),
            "run_jax_sharded_mps",
        )
    if name == "run_jax_sharded_statevector":
        return getattr(
            import_module("flagquantum.runtime.executors.jax.statevector.execution"),
            "run_jax_sharded_statevector",
        )
    if name == "run_jax_sharded_tensor_network":
        return getattr(
            import_module("flagquantum.runtime.executors.jax.tensor_network.execution"),
            "run_jax_sharded_tensor_network",
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
