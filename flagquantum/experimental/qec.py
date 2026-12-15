"""Experimental QEC entry points; implementations belong to QEC."""

from flagquantum.qec._surgery.cache import (
    invalidate_surgery_cache as invalidate_surgery_cache,
)
from flagquantum.qec._surgery.cache import precompile_surgery as precompile_surgery
from flagquantum.qec._surgery.cache import prune_surgery_cache as prune_surgery_cache
from flagquantum.qec._surgery.cache import surgery_cache_info as surgery_cache_info
from flagquantum.qec._surgery.design import (
    optimize_surgery_resources as optimize_surgery_resources,
)
from flagquantum.qec._surgery.execution import (
    compile_surgery_execution as compile_surgery_execution,
)
from flagquantum.qec._surgery.execution import (
    iter_surgery_instructions as iter_surgery_instructions,
)
from flagquantum.qec._surgery.execution import (
    validate_surgery_execution as validate_surgery_execution,
)
from flagquantum.qec._surgery.forecast import (
    forecast_surgery_budget as forecast_surgery_budget,
)
from flagquantum.qec._surgery.importance import (
    estimate_surgery_importance as estimate_surgery_importance,
)
from flagquantum.qec._surgery.optimizer import optimize_surgery as optimize_surgery
from flagquantum.qec._surgery.process_pool import (
    SurgeryProcessPool as SurgeryProcessPool,
)
from flagquantum.qec._surgery.runtime import run_surgery as run_surgery
from flagquantum.qec._surgery.sampling import (
    estimate_surgery_error as estimate_surgery_error,
)
from flagquantum.qec._surgery.scale import (
    estimate_surgery_resources as estimate_surgery_resources,
)
from flagquantum.qec._surgery.scaling import (
    select_surgery_distance as select_surgery_distance,
)
from flagquantum.qec._surgery.strata import (
    estimate_surgery_stratified as estimate_surgery_stratified,
)
from flagquantum.qec._surgery.vm import run_surgery_vm as run_surgery_vm
from flagquantum.qec.decoders.sparse_blossom import (
    SparseBlossomDecoder as SparseBlossomDecoder,
)
from flagquantum.qec.execution.experiments import (
    run_stim_matching_experiment as run_stim_matching_experiment,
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
