"""Local random Pauli records for repeated, offline observable estimation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

import flagquantum as fq
from flagquantum.core.classical.control import is_classical_control_instruction

_AXES = ("x", "y", "z")


@dataclass(frozen=True)
class ClassicalShadow:
    """CPU records, with one column per qubit and bases encoded X=0, Y=1, Z=2."""

    qubits: tuple[int, ...]
    bases: torch.Tensor
    bits: torch.Tensor

    def __post_init__(self) -> None:
        if (
            not self.qubits
            or len(set(self.qubits)) != len(self.qubits)
            or any(type(q) is not int or q < 0 for q in self.qubits)
        ):
            raise ValueError("expected distinct nonnegative qubit indices")
        if (
            self.bases.ndim != 2
            or self.bases.shape[0] < 2
            or self.bases.shape[1] != len(self.qubits)
            or self.bases.shape != self.bits.shape
        ):
            raise ValueError(
                "expected matching (shots, qubits) arrays with at least two shots"
            )
        for data, maximum in ((self.bases, 2), (self.bits, 1)):
            if (
                data.device.type != "cpu"
                or data.dtype != torch.uint8
                or (data > maximum).any()
            ):
                raise ValueError(f"expected CPU uint8 records from 0 through {maximum}")

    def estimate(self, observable: fq.Observable) -> tuple[float, float]:
        """Return mean and estimated standard error, retaining term covariance."""
        columns = {q: i for i, q in enumerate(self.qubits)}
        samples = torch.zeros(len(self.bits), dtype=torch.float64)
        for term in observable.terms:
            contribution = torch.full_like(samples, term.coefficient)
            for q, axis in term.factors:
                if q not in columns:
                    raise ValueError(f"qubit {q} was not measured")
                column = columns[q]
                match = self.bases[:, column] == _AXES.index(axis)
                sign = 1.0 - 2.0 * self.bits[:, column].double()
                contribution *= 3.0 * match * sign
            samples += contribution
        return samples.mean().item(), samples.std().item() / len(samples) ** 0.5


def classical_shadow(
    circuit: fq.Circuit,
    qubits: Sequence[int],
    *,
    shots: int,
    seed: int,
) -> ClassicalShadow:
    """Measure uniformly random local Pauli bases, reusing identical settings.

    Each independent shot chooses one basis per selected qubit. The number of
    native executions is bounded by min(shots, 3**len(qubits)). The local
    sampler supports up to eight selected qubits per Pauli request.
    """
    if type(shots) is not int or shots < 2:
        raise ValueError("shots must be an integer of at least two")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("seed must be a nonnegative 31-bit integer")
    if (
        circuit.bsz != 1
        or circuit.is_parameterized()
        or any(
            is_classical_control_instruction(op) for op in circuit.to_ir().instructions
        )
    ):
        raise ValueError("expected one bound static circuit")
    ordered = tuple(qubits)
    if (
        not 1 <= len(ordered) <= 8
        or any(type(q) is not int or not 0 <= q < circuit.n_qubits for q in ordered)
        or len(set(ordered)) != len(ordered)
    ):
        raise ValueError("select one to eight distinct qubits in the circuit")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    bases = torch.randint(
        3, (shots, len(ordered)), generator=generator, dtype=torch.uint8, device="cpu"
    )
    bits = torch.empty_like(bases)
    settings, inverse = torch.unique(bases, dim=0, return_inverse=True)
    # Native Pauli factors are sorted by qubit ID, independent of caller order.
    sorted_columns = sorted(range(len(ordered)), key=ordered.__getitem__)
    restore = [sorted_columns.index(i) for i in range(len(ordered))]
    for i, setting in enumerate(settings.tolist()):
        rows = torch.where(inverse == i)[0]
        basis = fq.I()
        for q, axis in zip(ordered, setting, strict=True):
            basis = basis @ (fq.X, fq.Y, fq.Z)[axis](q)
        result = fq.run(
            circuit,
            outputs=fq.samples(basis),
            options=fq.ExecutionOptions(shots=len(rows), seed=seed + 1 + i),
        )
        bits[rows] = result.require_samples()[0, :, restore].to(
            device="cpu", dtype=torch.uint8
        )
    return ClassicalShadow(ordered, bases, bits)
