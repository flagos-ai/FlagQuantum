"""FlagQuantum stable public API."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .version import __version__

if TYPE_CHECKING:
    from . import experimental, twin
    from ._api import compile, from_openqasm, gradient, jacobian, jvp, plan, run, vjp
    from .circuit import Circuit, Register
    from .compute.remote.jobs import restore_job, submit
    from .core.ir import (
        IR_VERSION,
        CircuitIR,
        Instruction,
        IRSerializationError,
        IRValidationError,
    )
    from .core.measurement import OutputRequest as OutputRequest
    from .core.measurement import counts as counts
    from .core.measurement import density_matrix as density_matrix
    from .core.measurement import expectation as expectation
    from .core.measurement import probabilities as probabilities
    from .core.measurement import samples as samples
    from .core.measurement import vn_entropy as vn_entropy
    from .core.operators.observable import I, Observable, Sx, Sy, Sz, X, Y, Z
    from .core.parameters import Parameter, ParameterExpression
    from .runtime.contracts import (
        ExecutionOptions,
        ExecutionResult,
        MeasurementResult,
        Module,
        RuntimePolicy,
    )
    from .runtime.distributed.context import distributed
    from .runtime.execution_plan import ExecutionPlan
    from .runtime.experiment import load, save
    from .runtime.training import TrainingResult, train

__author__, __license__ = "FlagQuantum Team", "Apache-2.0"

_MEASUREMENTS = "OutputRequest counts density_matrix expectation probabilities samples vn_entropy".split()

__all__ = (
    "Circuit",
    "CircuitIR",
    "ExecutionOptions",
    "ExecutionPlan",
    "ExecutionResult",
    "IRSerializationError",
    "IRValidationError",
    "IR_VERSION",
    "I",
    "Instruction",
    "MeasurementResult",
    "Module",
    "Observable",
    *_MEASUREMENTS,
    "Parameter",
    "ParameterExpression",
    "Register",
    "RuntimePolicy",
    "Sx",
    "Sy",
    "Sz",
    "TrainingResult",
    "X",
    "Y",
    "Z",
    "compile",
    "distributed",
    "from_openqasm",
    "gradient",
    "jacobian",
    "jvp",
    "plan",
    "run",
    "save",
    "load",
    "submit",
    "restore_job",
    "train",
    "vjp",
    "__version__",
    "experimental",
    "twin",
)


def __getattr__(name: str) -> Any:
    if name in {"experimental", "twin"}:
        return import_module(f".{name}", __name__)
    if name in {"save", "load"}:
        return getattr(import_module(".runtime.experiment", __name__), name)
    if name in {"Circuit", "Register"}:
        return getattr(import_module(".circuit", __name__), name)
    if name in ("CircuitIR", "IRSerializationError", "IRValidationError", "IR_VERSION"):
        return getattr(import_module(".core.ir", __name__), name)
    if name == "Instruction":
        return getattr(import_module(".core.ir", __name__), name)
    if name in {"Parameter", "ParameterExpression"}:
        return getattr(import_module(".core.parameters", __name__), name)
    if name == "ExecutionPlan":
        return getattr(import_module(".runtime.execution_plan", __name__), name)
    if name in {
        "ExecutionOptions",
        "ExecutionResult",
        "MeasurementResult",
        "Module",
        "RuntimePolicy",
    }:
        return getattr(import_module(".runtime.contracts", __name__), name)
    if name in {"TrainingResult", "train"}:
        return getattr(import_module(".runtime.training", __name__), name)
    if name == "distributed":
        return getattr(import_module(".runtime.distributed", __name__), name)
    if name in {"I", "Observable", "Sx", "Sy", "Sz", "X", "Y", "Z"}:
        return getattr(import_module(".core.operators.observable", __name__), name)
    if name in _MEASUREMENTS:
        return getattr(import_module(".core.measurement", __name__), name)
    if name in {"submit", "restore_job"}:
        return getattr(import_module(".compute.remote.jobs", __name__), name)
    if name in {"compile", "from_openqasm", "gradient", "plan", "run"}:
        return getattr(import_module("._api", __name__), name)
    if name in {"jacobian", "jvp", "vjp"}:
        return getattr(import_module("._api", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({name for name in globals() if name.startswith("_")} | set(__all__))
