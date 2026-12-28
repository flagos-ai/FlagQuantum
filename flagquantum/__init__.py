"""FlagQuantum stable public API."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .version import __version__

if TYPE_CHECKING:
    from . import dynamics, experimental, twin
    from ._api import compile, from_openqasm, gradient, jacobian, jvp, plan, run, vjp
    from ._register import Register
    from .circuit import Circuit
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
    from .core.operators.local import Sx, Sy, Sz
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

_MEASUREMENTS = "OutputRequest counts density_matrix expectation probabilities samples vn_entropy".split()
_DERIVATIVES = ("gradient", "jacobian", "jvp", "vjp")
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
    "dynamics",
    "from_openqasm",
    *_DERIVATIVES,
    "plan",
    "run",
    "save",
    "load",
    "submit",
    "restore_job",
    "train",
    "__version__",
    "experimental",
    "twin",
)


def __getattr__(name: str) -> Any:
    if name in {"dynamics", "experimental", "twin"}:
        return import_module(f".{name}", __name__)
    if name in {"save", "load"}:
        return getattr(import_module(".runtime.experiment", __name__), name)
    if name == "Register":
        return import_module("._register", __name__).Register
    if name in {"Sx", "Sy", "Sz"}:
        return getattr(import_module(".core.operators.local", __name__), name)
    if name == "Circuit":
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
    if name in _MEASUREMENTS:
        return getattr(import_module(".core.measurement", __name__), name)
    if name in {"submit", "restore_job"}:
        return getattr(import_module(".compute.remote.jobs", __name__), name)
    if name in ("compile", "from_openqasm", "plan", "run") or name in _DERIVATIVES:
        return getattr(import_module("._api", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({name for name in globals() if name.startswith("_")} | set(__all__))
