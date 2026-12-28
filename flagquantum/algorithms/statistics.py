"""Analytic statistics from native measurement requests, one value per batch item."""

from __future__ import annotations

from collections.abc import Iterable

import torch

import flagquantum as fq
from flagquantum.algorithms.fermion.observables import to_observable
from flagquantum.core.classical.control import is_classical_control_instruction
from flagquantum.core.noise import NoiseModel
from flagquantum.core.operators.pauli import PauliOperator, PauliTerm


def _analytic(circuit: fq.Circuit, options: fq.ExecutionOptions | None) -> None:
    if any(is_classical_control_instruction(op) for op in circuit.to_ir().instructions):
        raise ValueError("expected a static circuit")
    if options is not None and options.shots is not None:
        raise ValueError("analytic statistics require shots=None")


def variance(
    circuit: fq.Circuit,
    observable: fq.Observable,
    *,
    options: fq.ExecutionOptions | None = None,
    noise_model: NoiseModel | None = None,
) -> torch.Tensor:
    """Compute the variance of a real Pauli sum, including cross terms.

    Squaring a sum of m terms forms m² products before like terms are collected.

    Examples:
        >>> from flagquantum.algorithms.statistics import variance
        >>> round(variance(fq.Circuit(1).h(0), fq.Z(0)).item(), 5)
        1.0
    """
    _analytic(circuit, options)
    if not isinstance(observable, fq.Observable):
        raise TypeError("variance requires a Pauli Observable")
    operator = PauliOperator(
        tuple(PauliTerm(t.coefficient, t.factors) for t in observable.terms)
    )
    square = to_observable(operator * operator)
    result = fq.run(
        circuit,
        options=options,
        noise_model=noise_model,
        outputs=[fq.expectation(observable), fq.expectation(square)],
    )
    return result.expectation(1) - result.expectation(0).square()


def purity(
    circuit: fq.Circuit,
    qubits: int | Iterable[int],
    *,
    options: fq.ExecutionOptions | None = None,
    noise_model: NoiseModel | None = None,
) -> torch.Tensor:
    """Compute Tr(ρ²) using the reduced density matrix of the selected qubits.

    Examples:
        >>> from flagquantum.algorithms.statistics import purity
        >>> round(purity(fq.Circuit(2).h(0).cx(0, 1), 0).item(), 5)
        0.5
    """
    _analytic(circuit, options)
    rho = fq.run(
        circuit,
        options=options,
        noise_model=noise_model,
        outputs=fq.density_matrix(qubits),
    ).density_matrix
    # Hermiticity gives Tr(ρ²) = sum_ij |ρ_ij|² without another matrix product.
    return (rho.conj() * rho).real.sum(dim=(-2, -1))


def mutual_info(
    circuit: fq.Circuit,
    left: int | Iterable[int],
    right: int | Iterable[int],
    *,
    log_base: float | None = None,
    options: fq.ExecutionOptions | None = None,
    noise_model: NoiseModel | None = None,
) -> torch.Tensor:
    """Compute S(A) + S(B) − S(AB) for disjoint subsystems, in nats by default.

    Examples:
        >>> from flagquantum.algorithms.statistics import mutual_info
        >>> round(mutual_info(fq.Circuit(2).h(0).cx(0, 1), 0, 1, log_base=2).item(), 5)
        2.0
    """
    _analytic(circuit, options)
    a = fq.vn_entropy(left, log_base=log_base)
    b = fq.vn_entropy(right, log_base=log_base)
    if set(a.qubits).intersection(b.qubits):
        raise ValueError("mutual information requires disjoint qubit selections")
    ab = fq.vn_entropy(a.qubits + b.qubits, log_base=log_base)
    result = fq.run(
        circuit, options=options, noise_model=noise_model, outputs=[a, b, ab]
    )
    values = []
    for measurement in result.measurements:
        if not isinstance(measurement.value, torch.Tensor):
            raise TypeError("expected tensor-valued entropy measurements")
        values.append(measurement.value)
    first, second, joint = values
    return first + second - joint
