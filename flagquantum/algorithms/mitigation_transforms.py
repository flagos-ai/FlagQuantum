"""Compose existing folding and readout mitigation with static circuit splits."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from flagquantum.algorithms.error_mitigation import richardson_weights
from flagquantum.algorithms.error_mitigation.folding import fold_program
from flagquantum.algorithms.error_mitigation.readout import (
    ReadoutMitigationPlan,
    run_readout_mitigation,
)
from flagquantum.algorithms.transforms import Reducer, Transform
from flagquantum.circuit import Circuit


def fold_extrapolation(scales: Sequence[float]) -> Transform:
    """Fold at requested lengths and extrapolate using realized gate counts.

    Each leaf must measure the same real tensor. Do not run a pass that
    cancels the inserted inverse pairs after folding. Noise amplification
    proportional to length is an assumption about the caller's noise model.
    """
    requested = tuple(scales)
    if len(requested) < 2:
        raise ValueError("extrapolation requires at least two scales")

    def split(circuit: Circuit) -> tuple[tuple[Circuit, ...], Reducer]:
        plans = [fold_program(circuit, scale_factor=s) for s in requested]
        actual = tuple(p.scale_factor for p in plans)
        if len(set(actual)) != len(actual):
            raise ValueError(f"folding produced duplicate realized scales {actual}")
        weights = richardson_weights(actual, order=len(actual) - 1)
        children = tuple(
            Circuit.from_ir(p.program, **circuit.circuit_param) for p in plans
        )

        def combine(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
            if any(
                value.shape != values[0].shape or not value.is_floating_point()
                for value in values
            ):
                raise ValueError("provide real floating measurements of equal shape")
            return torch.stack(
                [value * weight for value, weight in zip(values, weights, strict=True)]
            ).sum(dim=0)

        return children, combine

    return split


def correct_readout(plan: ReadoutMitigationPlan) -> Transform:
    """Correct full-register probabilities with the supplied calibration plan.

    Put this stage last so its inverse acts on each raw distribution before
    extrapolation. The caller retains plan.identity and plan.sampling_overhead.
    Negative quasi-probabilities are preserved.
    """

    def split(circuit: Circuit) -> tuple[tuple[Circuit], Reducer]:
        if circuit.n_qubits != plan.n_qubits:
            raise ValueError("readout calibration width does not match the circuit")

        def combine(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
            return run_readout_mitigation(values[0], plan).probabilities

        return (circuit,), combine

    return split
