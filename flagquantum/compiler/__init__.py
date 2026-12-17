"""Stable expert compiler interface.

Normal execution compiles internally through :func:`flagquantum.plan`.

The optimization pipeline is a named sequence of registered passes, and this
interface exposes both halves of that: the entry points that run it, and the
registry a caller extends it with. A caller-supplied transformation is admitted by
name through ``optimize(..., passes=...)`` and ``compile(..., passes=...)``, or
registered directly on ``default_pass_registry()`` when it needs to declare an
analysis, and then run by ``PassManager`` over ``OPTIMIZATION_PIPELINE``. The
modules hold the authority; these names are the supported way to reach it.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagquantum.compiler.lowering.noise import lower_noise_model
    from flagquantum.compiler.optimization.pass_manager import (
        OPTIMIZATION_PIPELINE,
        RESERVED_PASS_NAMES,
        AnalysisSpec,
        PassManager,
        PassRegistry,
        PassRegistryError,
        extension_pass_name,
    )
    from flagquantum.compiler.optimization.resource_estimation import (
        ESTIMATE_BASIS,
        ResourceEstimate,
        estimate_resources,
    )
    from flagquantum.compiler.topology.layout import (
        Layout,
        apply_layout,
        final_layout,
        remove_layout_restore,
    )
    from flagquantum.compiler.topology.layout_planning import (
        plan_dense_layout,
        plan_trivial_layout,
    )

    from .pipeline import (
        CouplingMap,
        LinkErrorRates,
        compile,
        default_pass_registry,
        optimize,
        route_to_topology,
        schedule_layers,
    )

# Initialize the published submodule before binding the same-named function.
from .translate import TRANSLATION_FORMATS, translate

__all__ = (
    "CouplingMap",
    "ESTIMATE_BASIS",
    "LinkErrorRates",
    "Layout",
    "OPTIMIZATION_PIPELINE",
    "RESERVED_PASS_NAMES",
    "ResourceEstimate",
    "TRANSLATION_FORMATS",
    "AnalysisSpec",
    "PassManager",
    "PassRegistry",
    "PassRegistryError",
    "apply_layout",
    "compile",
    "default_pass_registry",
    "estimate_resources",
    "extension_pass_name",
    "final_layout",
    "lower_noise_model",
    "optimize",
    "plan_dense_layout",
    "plan_trivial_layout",
    "remove_layout_restore",
    "route_to_topology",
    "schedule_layers",
    "translate",
)


# Circuit construction imports this package before an execution route is
# selected. Resolve the individual compiler services only when requested.
_SERVICES = {
    "lower_noise_model": ".lowering.noise",
    "OPTIMIZATION_PIPELINE": ".optimization.pass_manager",
    "RESERVED_PASS_NAMES": ".optimization.pass_manager",
    "AnalysisSpec": ".optimization.pass_manager",
    "PassManager": ".optimization.pass_manager",
    "PassRegistry": ".optimization.pass_manager",
    "PassRegistryError": ".optimization.pass_manager",
    "extension_pass_name": ".optimization.pass_manager",
    "ESTIMATE_BASIS": ".optimization.resource_estimation",
    "ResourceEstimate": ".optimization.resource_estimation",
    "estimate_resources": ".optimization.resource_estimation",
    "Layout": ".topology.layout",
    "apply_layout": ".topology.layout",
    "final_layout": ".topology.layout",
    "remove_layout_restore": ".topology.layout",
    "plan_dense_layout": ".topology.layout_planning",
    "plan_trivial_layout": ".topology.layout_planning",
    "CouplingMap": ".pipeline",
    "LinkErrorRates": ".pipeline",
    "compile": ".pipeline",
    "default_pass_registry": ".pipeline",
    "optimize": ".pipeline",
    "route_to_topology": ".pipeline",
    "schedule_layers": ".pipeline",
}


def __getattr__(name: str) -> Any:
    module = _SERVICES.get(name)
    if module is None:
        raise AttributeError(name)
    service = getattr(import_module(module, __name__), name)
    globals()[name] = service
    return service


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
