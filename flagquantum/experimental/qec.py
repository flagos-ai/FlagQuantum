"""Experimental QEC entry points; implementations belong to QEC."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any

from flagquantum.qec._surgery.execution.simulate import run_surgery as run_surgery
from flagquantum.qec._surgery.planning.design import (
    optimize_surgery_resources as optimize_surgery_resources,
)
from flagquantum.qec._surgery.planning.resources import (
    estimate_surgery_resources as estimate_surgery_resources,
)
from flagquantum.qec._surgery.planning.schedule import (
    compile_surgery_execution as compile_surgery_execution,
)
from flagquantum.qec._surgery.planning.schedule import (
    iter_surgery_instructions as iter_surgery_instructions,
)
from flagquantum.qec._surgery.planning.schedule import (
    validate_surgery_execution as validate_surgery_execution,
)
from flagquantum.qec.decoders.sparse_blossom import (
    SparseBlossomDecoder as SparseBlossomDecoder,
)
from flagquantum.qec.execution.experiments import (
    run_stim_matching_experiment as run_stim_matching_experiment,
)

if _TYPE_CHECKING:
    from flagquantum.qec._surgery.accelerators.process_pool import (
        SurgeryProcessPool as SurgeryProcessPool,
    )
    from flagquantum.qec._surgery.cache.management import (
        invalidate_surgery_cache as invalidate_surgery_cache,
    )
    from flagquantum.qec._surgery.cache.management import (
        prune_surgery_cache as prune_surgery_cache,
    )
    from flagquantum.qec._surgery.cache.management import (
        surgery_cache_info as surgery_cache_info,
    )
    from flagquantum.qec._surgery.decoding.precompile import (
        precompile_surgery as precompile_surgery,
    )
    from flagquantum.qec._surgery.estimation.forecast import (
        forecast_surgery_budget as forecast_surgery_budget,
    )
    from flagquantum.qec._surgery.estimation.strata import (
        estimate_surgery_stratified as estimate_surgery_stratified,
    )
    from flagquantum.qec._surgery.execution.vm import run_surgery_vm as run_surgery_vm
    from flagquantum.qec._surgery.planning.optimizer import (
        optimize_surgery as optimize_surgery,
    )
    from flagquantum.qec._surgery.planning.selection import (
        select_surgery_distance as select_surgery_distance,
    )
    from flagquantum.qec._surgery.sampling.adaptive import (
        estimate_surgery_error as estimate_surgery_error,
    )
    from flagquantum.qec._surgery.sampling.importance import (
        estimate_surgery_importance as estimate_surgery_importance,
    )

__all__ = (
    "SparseBlossomDecoder",
    "run_stim_matching_experiment",
    "run_surgery",
    "run_surgery_vm",
    "surgery_cache_info",
    "prune_surgery_cache",
    "invalidate_surgery_cache",
    "precompile_surgery",
    "select_surgery_distance",
    "estimate_surgery_error",
    "estimate_surgery_importance",
    "estimate_surgery_stratified",
    "forecast_surgery_budget",
    "optimize_surgery",
    "estimate_surgery_resources",
    "optimize_surgery_resources",
    "compile_surgery_execution",
    "validate_surgery_execution",
    "iter_surgery_instructions",
    "SurgeryProcessPool",
)

# Planning and decoder discovery must also work without the simulation extras.
_LAZY = {
    "SurgeryProcessPool": "flagquantum.qec._surgery.accelerators.process_pool",
    "invalidate_surgery_cache": "flagquantum.qec._surgery.cache.management",
    "prune_surgery_cache": "flagquantum.qec._surgery.cache.management",
    "surgery_cache_info": "flagquantum.qec._surgery.cache.management",
    "precompile_surgery": "flagquantum.qec._surgery.decoding.precompile",
    "forecast_surgery_budget": "flagquantum.qec._surgery.estimation.forecast",
    "estimate_surgery_stratified": "flagquantum.qec._surgery.estimation.strata",
    "run_surgery_vm": "flagquantum.qec._surgery.execution.vm",
    "optimize_surgery": "flagquantum.qec._surgery.planning.optimizer",
    "select_surgery_distance": "flagquantum.qec._surgery.planning.selection",
    "estimate_surgery_error": "flagquantum.qec._surgery.sampling.adaptive",
    "estimate_surgery_importance": "flagquantum.qec._surgery.sampling.importance",
}


def __getattr__(name: str) -> _Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
