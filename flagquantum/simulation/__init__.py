"""Simulation engines, tensor utilities, and numerical kernels."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagquantum.simulation import unitary as unitary
    from flagquantum.simulation.dynamics.lindblad import adjoint

    lindblad_adjoint = adjoint
    from flagquantum.simulation.dynamics import lindblad as lindblad
    from flagquantum.simulation.dynamics.lindblad.adjoint import (
        adjoint_gradient as adjoint_gradient,
    )
    from flagquantum.simulation.dynamics.lindblad.evolution import (
        CollapseOperator as CollapseOperator,
    )
    from flagquantum.simulation.dynamics.lindblad.evolution import (
        EvolutionPlan as EvolutionPlan,
    )
    from flagquantum.simulation.dynamics.lindblad.evolution import (
        EvolutionResult as EvolutionResult,
    )
    from flagquantum.simulation.dynamics.lindblad.evolution import (
        EvolutionValidationError as EvolutionValidationError,
    )
    from flagquantum.simulation.dynamics.lindblad.evolution import (
        amplitude_damping as amplitude_damping,
    )
    from flagquantum.simulation.dynamics.lindblad.evolution import (
        evolve_density_matrix as evolve_density_matrix,
    )
    from flagquantum.simulation.dynamics.lindblad.evolution import (
        plan_density_matrix_evolution as plan_density_matrix_evolution,
    )

    from .statevector import small

    small_statevector = small
    from .statevector.small import small_data_reuploading_z as small_data_reuploading_z
    from .unitary import MAX_UNITARY_QUBITS as MAX_UNITARY_QUBITS
    from .unitary import get_unitary as get_unitary

_EXPORT_MODULES = {
    "small_data_reuploading_z": ".statevector.small",
    "CollapseOperator": ".dynamics.lindblad",
    "EvolutionPlan": ".dynamics.lindblad",
    "EvolutionResult": ".dynamics.lindblad",
    "EvolutionValidationError": ".dynamics.lindblad",
    "amplitude_damping": ".dynamics.lindblad",
    "evolve_density_matrix": ".dynamics.lindblad",
    "plan_density_matrix_evolution": ".dynamics.lindblad",
    "adjoint_gradient": ".dynamics.lindblad.adjoint",
    "MAX_UNITARY_QUBITS": ".unitary",
    "get_unitary": ".unitary",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    if name == "small_statevector":
        return import_module(".statevector.small", __name__)
    if name == "lindblad":
        return import_module(".dynamics.lindblad", __name__)
    if name == "lindblad_adjoint":
        return import_module(".dynamics.lindblad.adjoint", __name__)
    if name == "unitary":
        return import_module(".unitary", __name__)
    if name == "small_data_reuploading_z":
        value = getattr(import_module(".statevector.small", __name__), name)
    elif name in {
        "amplitude_damping",
        "EvolutionPlan",
        "EvolutionValidationError",
        "plan_density_matrix_evolution",
        "CollapseOperator",
        "evolve_density_matrix",
        "EvolutionResult",
    }:
        value = getattr(import_module(".dynamics.lindblad", __name__), name)
    elif name == "adjoint_gradient":
        value = getattr(import_module(".dynamics.lindblad.adjoint", __name__), name)
    elif name in {"get_unitary", "MAX_UNITARY_QUBITS"}:
        value = getattr(import_module(".unitary", __name__), name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
