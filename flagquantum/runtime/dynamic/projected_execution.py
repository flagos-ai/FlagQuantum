"""Stable remote execution with a device-scoped, qualified dynamic adapter."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from ...errors import CapabilityError
from ..projected_outputs import _project_execution_result, _projected_output

if TYPE_CHECKING:
    from ...core.ir.circuit import CircuitIR
    from ...core.measurement import OutputRequest
    from ...dynamic import DynamicCircuit
    from ..results import ExecutionResult
    from .projected_deployment import _ProjectedDynamicTarget

_qualified_target: ContextVar[_ProjectedDynamicTarget | None] = ContextVar(
    "qualified_projected_dynamic_target",
    default=None,
)


@contextmanager
def _bind_qualified_projected_target(
    target: _ProjectedDynamicTarget | None,
) -> Iterator[None]:
    """Bind one provider-owned target for the current execution context."""
    if target is not None:
        profile = target.profile
        if (
            target.snapshot.target_identity.target_id
            != f"{profile.provider.lower()}:{profile.name}"
        ):
            raise CapabilityError("projected_dynamic_target_incompatible")
    from .projected_deployment import _bind_feedback_view_scope

    token = _qualified_target.set(target)
    try:
        with _bind_feedback_view_scope(target):
            yield
    finally:
        _qualified_target.reset(token)


def _resolve_qualified_projected_target(
    target: str | None,
) -> _ProjectedDynamicTarget | None:
    qualified = _qualified_target.get()
    if qualified is None or target is None:
        return None
    provider, separator, device = target.partition(":")
    if (
        separator
        and f"{provider.lower()}:{device}"
        == qualified.snapshot.target_identity.target_id
    ):
        return qualified
    return None


def _is_projected_feedback_view(circuit: object) -> bool:
    from ...core.ir.circuit import CircuitIR
    from .projected_deployment import _FEEDBACK_VIEW

    return isinstance(circuit, CircuitIR) and _FEEDBACK_VIEW in circuit.metadata


def _compile_projected_dynamic(
    circuit: CircuitIR,
    target: _ProjectedDynamicTarget,
    target_qubits: Sequence[int] | None = None,
) -> CircuitIR:
    from .projected_deployment import (
        _projected_feedback_view,
        _remember_projected_feedback_view,
        _resolve_projected_feedback,
    )

    source, conformance, source_proof = _resolve_projected_feedback(
        circuit, target, target_qubits
    )
    view = _projected_feedback_view(source, target, conformance)
    _remember_projected_feedback_view(view, target, conformance, source_proof)
    return view


def _execute_projected_dynamic(
    circuit: DynamicCircuit | CircuitIR,
    target: _ProjectedDynamicTarget,
    *,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
    name: str | None,
    target_qubits: Sequence[int] | None = None,
) -> ExecutionResult:
    from .deployment import deploy_dynamic_circuit
    from .projected_deployment import _projected_feedback_source

    if type(shots) is not int or shots <= 0:
        raise ValueError("remote execution shots must be a positive integer")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("remote execution name must be a non-empty string")
    from ...core.ir.circuit import CircuitIR

    logical_width = (
        _projected_feedback_source(circuit, target).n_wires
        if isinstance(circuit, CircuitIR)
        else circuit.n_qubits
    )
    output, wires = _projected_output(outputs, logical_width)
    if target_qubits is not None:
        if not isinstance(circuit, CircuitIR):
            if circuit.bsz != 1 or circuit._inputs is not None:
                raise ValueError(
                    "dynamic hardware deployment requires one circuit with the default "
                    "|0...0> initial state"
                )
            if circuit.parameter_names:
                raise ValueError(
                    "dynamic deployment requires all parameters to be bound"
                )
            circuit = circuit.to_ir()
        circuit = _compile_projected_dynamic(circuit, target, target_qubits)
    result = deploy_dynamic_circuit(
        circuit,
        target.adapter,
        backend=target,
        name=name or "flagquantum_dynamic_job",
        shots=shots,
    )
    return _project_execution_result(result, output, wires, shots, logical_width)
