"""Experimental workflow entry points for training, deployment and QEC studies.

These names have no stable compatibility guarantee. Keep the placement planner
usable before a launcher imports PyTorch or creates a distributed process group.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from flagquantum.runtime._placement_policy import (
    PROBE_SHOTS,
    DeviceLoad,
    Placement,
    Workload,
    calibrated_times,
    choose_placement,
    probe_budget,
    probe_reason,
)

if TYPE_CHECKING:
    from flagquantum.runtime.correlation_benchmark import (
        evaluate_correlations,
    )
    from flagquantum.runtime.device_benchmark import (
        evaluate_device,
    )
    from flagquantum.runtime.distributed.context import (
        destroy_torch_distributed,
        init_torch_distributed,
    )
    from flagquantum.runtime.hybrid_benchmark import (
        evaluate_hybrid,
    )
    from flagquantum.runtime.logical_benchmark import (
        compare_logical_decoders,
    )
    from flagquantum.runtime.qec_workflow import (
        train_twin_predecoder,
    )
    from flagquantum.runtime.surface_benchmark import (
        surface_study,
    )
    from flagquantum.runtime.unified import (
        CircuitPauli,
        CorrelatedDecoder,
        MemoryPlan,
        SparsePlan,
        UnifiedResult,
        UnifiedRuntime,
        Workflow,
        WorkflowResult,
        compile_pauli_memory,
        prepare_sparse,
        run_circuit_pauli,
        run_sparse,
    )

__all__ = (
    "CircuitPauli",
    "CorrelatedDecoder",
    "DeviceLoad",
    "MemoryPlan",
    "PROBE_SHOTS",
    "Placement",
    "SparsePlan",
    "UnifiedResult",
    "UnifiedRuntime",
    "Workflow",
    "WorkflowResult",
    "Workload",
    "calibrated_times",
    "choose_placement",
    "compare_logical_decoders",
    "compile_pauli_memory",
    "destroy_torch_distributed",
    "evaluate_correlations",
    "evaluate_device",
    "evaluate_hybrid",
    "init_torch_distributed",
    "prepare_sparse",
    "probe_budget",
    "probe_reason",
    "run_circuit_pauli",
    "run_sparse",
    "surface_study",
    "train_twin_predecoder",
)

_MODULES = {
    "evaluate_correlations": "correlation_benchmark",
    "evaluate_device": "device_benchmark",
    "destroy_torch_distributed": "distributed",
    "init_torch_distributed": "distributed",
    "evaluate_hybrid": "hybrid_benchmark",
    "compare_logical_decoders": "logical_benchmark",
    "train_twin_predecoder": "qec_workflow",
    "surface_study": "surface_benchmark",
    "CircuitPauli": "unified",
    "CorrelatedDecoder": "unified",
    "MemoryPlan": "unified",
    "SparsePlan": "unified",
    "UnifiedResult": "unified",
    "UnifiedRuntime": "unified",
    "Workflow": "unified",
    "WorkflowResult": "unified",
    "compile_pauli_memory": "unified",
    "prepare_sparse": "unified",
    "run_circuit_pauli": "unified",
    "run_sparse": "unified",
}


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"flagquantum.runtime.{_MODULES[name]}"), name)
    globals()[name] = value
    return value
