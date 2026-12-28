"""Resolve symbolic outputs once, at the owning circuit boundary."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ._register import RegisterIndex
from .core.measurement import OutputRequest
from .core.operators.local import LocalObservable
from .core.operators.observable import Observable, _PauliTerm
from .errors import CapabilityError, ValidationError


def _bind(circuit: Any, request: OutputRequest) -> OutputRequest:
    axes = request.qubits
    obs = request.observable
    if any(isinstance(i, RegisterIndex) for i in axes):
        axes = tuple(circuit.index(i) for i in axes)
    if isinstance(obs, Observable) and any(
        isinstance(i, RegisterIndex) for t in obs.terms for i, _ in t.factors
    ):
        terms = []
        for t in obs.terms:
            factors = tuple(sorted((circuit.index(i), a) for i, a in t.factors))
            if len(set(i for i, _ in factors)) != len(factors):
                raise ValidationError("Overlapping Pauli operands")
            terms.append(replace(t, factors=factors))
        obs = Observable(tuple(terms))
    if isinstance(obs, LocalObservable):
        obs = LocalObservable(
            tuple(
                replace(
                    t,
                    factors=tuple(
                        replace(f, target=circuit.index(f.target)) for f in t.factors
                    ),
                )
                for t in obs.terms
            )
        )
        if circuit.is_qubit:
            paulis = []
            for term in obs.terms:
                if any(
                    f.kind not in ("x", "y", "z", "sx", "sy", "sz")
                    for f in term.factors
                ) or type(term.weight) not in (int, float):
                    raise CapabilityError(
                        "Pure qubit circuits support Pauli and constant-weight spin observables"
                    )
                scale = 0.5 ** sum(f.kind.startswith("s") for f in term.factors)
                paulis.append(
                    _PauliTerm(
                        term.weight * scale,
                        tuple(sorted((f.target, f.kind[-1]) for f in term.factors)),
                    )
                )
            obs = Observable(tuple(paulis))
    if axes is request.qubits and obs is request.observable:
        return request
    return replace(request, qubits=axes, observable=obs)


def bind_outputs(circuit: Any, outputs: Any) -> Any:
    if isinstance(outputs, OutputRequest):
        return _bind(circuit, outputs)
    if isinstance(outputs, (list, tuple)):
        return tuple(
            _bind(circuit, r) if isinstance(r, OutputRequest) else r for r in outputs
        )
    return outputs
