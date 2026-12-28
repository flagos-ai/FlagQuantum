"""Plan finite-shot Jacobians over explicit bound shifts and Pauli groups."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

import flagquantum as fq
from flagquantum.algorithms.grouped_sampling import GroupedEstimate, sample_groups
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian
from flagquantum.core.classical.control import is_classical_control_instruction
from flagquantum.runtime.parallel import group_observables


@dataclass(frozen=True)
class SampledJacobian:
    """Per-entry uncertainties and the measurement record for each shift and output."""

    value: torch.Tensor
    standard_error: torch.Tensor
    records: tuple[tuple[GroupedEstimate, ...], ...]


@dataclass(frozen=True)
class ShiftPlan:
    """Rows are bound shifts and columns are output observables."""

    jobs: tuple[tuple[fq.Circuit, torch.Tensor], ...]
    outputs: tuple[fq.Observable, ...]
    groups_per_output: tuple[int, ...]
    budgets: tuple[tuple[int, ...], ...]

    @property
    def executions(self) -> int:
        """Number of independent Pauli basis executions before any reuse."""
        return len(self.jobs) * sum(self.groups_per_output)

    @property
    def shots(self) -> int:
        """Total draws across all shifts, outputs and groups."""
        return sum(map(sum, self.budgets))

    def evaluate(self, *, seed: int) -> SampledJacobian:
        """Estimate the output-by-parameter Jacobian with independent group seeds."""
        if type(seed) is not int or not 0 <= seed < 2**31 - self.executions:
            raise ValueError("seed range must fit nonnegative 31-bit integers")
        records = []
        weights = torch.stack([w for _, w in self.jobs]).to(
            device="cpu", dtype=torch.float64
        )
        for (circuit, _), budgets in zip(self.jobs, self.budgets, strict=True):
            row = []
            for op, budget, groups in zip(
                self.outputs, budgets, self.groups_per_output, strict=True
            ):
                (estimate,) = sample_groups(
                    circuit, op, shots=max(budget, 1), seed=seed
                )
                seed += groups
                row.append(estimate)
            records.append(tuple(row))
        means = torch.tensor(
            [[x.mean for x in row] for row in records],
            dtype=torch.float64,
            device="cpu",
        )
        errors = torch.tensor(
            [[x.standard_error for x in row] for row in records],
            dtype=torch.float64,
            device="cpu",
        )
        return SampledJacobian(
            means.T @ weights,
            (errors.square().T @ weights.square()).sqrt(),
            tuple(records),
        )


def plan_sampled_jacobian(
    jobs: Iterable[tuple[fq.Circuit, torch.Tensor]],
    outputs: Sequence[fq.Observable],
    *,
    shots: int,
) -> ShiftPlan:
    """Split a total budget evenly among Pauli groups before any dispatch.

    Each job pairs a bound local circuit with a vector of chain-rule weights
    in the same parameter order. Supply linear Pauli expectations only.
    """
    shifts = tuple(jobs)
    if not shifts or not outputs:
        raise ValueError("provide at least one shift and one observable")
    if type(shots) is not int or shots <= 0:
        raise ValueError("shots must be a positive integer")
    for circuit, weight in shifts:
        if (
            circuit.bsz != 1
            or circuit.is_parameterized()
            or any(
                is_classical_control_instruction(x)
                for x in circuit.to_ir().instructions
            )
        ):
            raise ValueError("provide only bound static batch-one circuits")
        if (
            weight.ndim != 1
            or not weight.numel()
            or weight.shape != shifts[0][1].shape
            or not weight.is_floating_point()
            or not torch.isfinite(weight).all()
        ):
            raise ValueError("expected matching finite real weight vectors")
    width = min(c.n_qubits for c, _ in shifts)
    counts = []
    for output in outputs:
        h = Hamiltonian.from_observable(output)
        groups = group_observables(h.terms)
        if h.n_qubits > width or any(len(g.basis) > 8 for g in groups):
            raise ValueError(
                "observable exceeds circuit width or local Pauli sampling limit"
            )
        counts.append(sum(bool(g.basis) for g in groups))
    calls = sum(counts) * len(shifts)
    if shots < 2 * calls:
        raise ValueError(
            f"budget requires at least {2 * calls} shots for {calls} executions"
        )
    per_group, extra = divmod(shots, calls) if calls else (0, 0)
    budgets = []
    for _ in shifts:
        row = []
        for count in counts:
            bonus = min(count, extra)
            row.append(count * per_group + bonus)
            extra -= bonus
        budgets.append(tuple(row))
    return ShiftPlan(shifts, tuple(outputs), tuple(counts), tuple(budgets))
