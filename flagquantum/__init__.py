"""FlagQuantum stable public API."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .version import __version__

if TYPE_CHECKING:
    from . import boson, dynamics, experimental, fermion, states, twin
    from ._api import compile, from_openqasm, gradient, jacobian, jvp, plan, run, vjp
    from .circuit import Circuit
    from .compute.remote.jobs import restore_job, submit
    from .core._register import Register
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
    from .core.operators.local import Sm, Sp, Sx, Sy, Sz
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
_SPINS = ("Sm", "Sp", "Sx", "Sy", "Sz")
_NAMESPACES = ("boson", "dynamics", "experimental", "fermion", "states", "twin")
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
    *_SPINS,
    "TrainingResult",
    "X",
    "Y",
    "Z",
    "compile",
    "distributed",
    *_NAMESPACES,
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
)


def __getattr__(name: str) -> Any:
    if name in _NAMESPACES:
        return import_module(f".{name}", __name__)
    if name in {"save", "load"}:
        return getattr(import_module(".runtime.experiment", __name__), name)
    if name == "Register":
        return import_module(".core._register", __name__).Register
    if name in _SPINS:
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
