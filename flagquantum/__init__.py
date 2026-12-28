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
    from .core.measurement import (
        OutputRequest,
        counts,
        density_matrix,
        expectation,
        probabilities,
        samples,
        vn_entropy,
    )
    from .core.operators.observable import I, Observable, X, Y, Z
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
    "OutputRequest",
    "Parameter",
    "ParameterExpression",
    "Register",
    "RuntimePolicy",
    "TrainingResult",
    "X",
    "Y",
    "Z",
    "compile",
    "counts",
    "density_matrix",
    "distributed",
    "expectation",
    "from_openqasm",
    "gradient",
    "jacobian",
    "jvp",
    "plan",
    "probabilities",
    "run",
    "save",
    "load",
    "submit",
    "restore_job",
    "samples",
    "train",
    "vjp",
    "vn_entropy",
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
    if name in {"I", "Observable", "X", "Y", "Z"}:
        return getattr(import_module(".core.operators.observable", __name__), name)
    if name in ("OutputRequest", "counts", "density_matrix", "expectation"):
        return getattr(import_module(".core.measurement", __name__), name)
    if name in ("probabilities", "samples", "vn_entropy"):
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
