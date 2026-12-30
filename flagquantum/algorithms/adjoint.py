"""Explicit local first derivatives of weighted Z and ZZ expectations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.circuit import Circuit
from flagquantum.core.classical.control import is_classical_control_instruction
from flagquantum.core.operators.observable import Observable
from flagquantum.runtime.executors.statevector.checkpointing import (
    StatevectorCheckpointPolicy,
)
from flagquantum.runtime.executors.statevector.reverse import (
    execute_torch_distributed_statevector_reverse,
)


class UnsupportedAdjointError(ValueError):
    """The analytic objective is outside the reversible kernel profile."""


@dataclass(frozen=True)
class AdjointResult:
    """Detached expectation and named gradient with the completed reverse summary."""

    value: torch.Tensor
    gradient: torch.Tensor
    parameter_names: tuple[str, ...]
    evidence: dict[str, Any]


def adjoint_gradient(
    circuit: Circuit, values: torch.Tensor, observable: Observable
) -> AdjointResult:
    """Evaluate one analytic expectation and its gradient without populating .grad.

    Pass a static, batch-one circuit with named rotation angles in
    circuit.parameter_names order. Only CPU RX, RY, RZ and CX with default
    initial state are admitted. No shot, noise or fallback mode is selected.

    Examples:
        >>> import flagquantum as fq
        >>> c = fq.Circuit(1).ry(0, fq.Parameter("x"))
        >>> answer = adjoint_gradient(c, torch.tensor([0.5]), fq.Z(0))
        >>> round(answer.gradient.item(), 5)
        -0.47943
    """
    if (
        type(circuit) is not Circuit
        or circuit.bsz != 1
        or circuit.circuit_param["inputs"] is not None
    ):
        raise ValueError(
            "expected a static batch-one circuit with default initial state"
        )
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() != 1
    ):
        raise ValueError("adjoint_gradient requires a single process")
    if torch.device(circuit.device).type != "cpu" or values.device.type != "cpu":
        raise ValueError("adjoint_gradient requires a CPU circuit and values")
    names = circuit.parameter_names
    if (
        not names
        or values.shape != (len(names),)
        or values.dtype != torch.empty((), dtype=circuit.dtype).real.dtype
        or not torch.isfinite(values).all()
    ):
        raise ValueError(f"provide finite values in circuit precision for {names}")
    for index, gate in enumerate(circuit.to_ir().instructions):
        if (
            gate.name not in {"rx", "ry", "rz", "cx"}
            or is_classical_control_instruction(gate)
            or gate.matrix is not None
        ):
            raise UnsupportedAdjointError(
                f"instruction {index}: unsupported adjoint gate {gate.name}"
            )
    terms = []
    constant = 0.0
    for term in observable.terms:
        if not term.factors:
            constant += term.coefficient
        elif len(term.factors) <= 2 and all(axis == "z" for _, axis in term.factors):
            terms.append((term.coefficient, tuple(q for q, _ in term.factors)))
        else:
            raise UnsupportedAdjointError("expected a weighted sum of Z and ZZ terms")
    if not terms:
        raise UnsupportedAdjointError("at least one Z or ZZ term is required")
    with torch.enable_grad():
        point = values.detach().requires_grad_()
        bound = circuit.bind_parameters(dict(zip(names, point, strict=True)))
        reverse = execute_torch_distributed_statevector_reverse(
            bound,
            observable_terms=terms,
            device=circuit.device,
            checkpoint_policy=StatevectorCheckpointPolicy(
                strategy="reversible_adjoint"
            ),
        )
        (gradient,) = torch.autograd.grad(reverse.value, point)
    evidence = reverse.summary()
    if (
        evidence["backward_status"] != "completed"
        or evidence["checkpoint_policy"]["strategy"] != "reversible_adjoint"
    ):
        raise RuntimeError("the requested reversible adjoint sweep did not complete")
    return AdjointResult(reverse.value.detach() + constant, gradient, names, evidence)
