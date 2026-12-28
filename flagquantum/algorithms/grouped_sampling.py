"""Estimate real Pauli sums from common local measurement shots."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

import flagquantum as fq
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian
from flagquantum.core.classical.control import is_classical_control_instruction
from flagquantum.runtime.parallel import ObservableGroup, group_observables


@dataclass(frozen=True)
class GroupedEstimate:
    """One independent shot segment. Pilot draws only determine allocation."""

    mean: float
    standard_error: float
    production_shots: tuple[int, ...]
    pilot_per_group: int

    @property
    def shots(self) -> int:
        """Actual number of samples consumed, including the pilot."""
        return (
            sum(self.production_shots)
            + len(self.production_shots) * self.pilot_per_group
        )


def _allocate(total: int, scales: list[float]) -> tuple[int, ...]:
    # Two independent observations per group are needed for a sample variance.
    extra = total - 2 * len(scales)
    if not any(scales):
        scales = [1.0] * len(scales)
    norm = sum(scales)
    shares = [extra * s / norm for s in scales]
    sizes = [int(x) + 2 for x in shares]
    order = sorted(range(len(sizes)), key=lambda i: shares[i] % 1, reverse=True)
    for i in order[: total - sum(sizes)]:
        sizes[i] += 1
    return tuple(sizes)


def _draw(
    circuit: fq.Circuit,
    observable: fq.Observable,
    group: ObservableGroup,
    shots: int,
    seed: int,
) -> torch.Tensor:
    axes = {"x": fq.X, "y": fq.Y, "z": fq.Z}
    basis = fq.I()
    positions = {}
    for index, (qubit, axis) in enumerate(group.basis):
        basis = basis @ axes[axis](qubit)
        positions[qubit] = index
    samples = fq.run(
        circuit,
        options=fq.ExecutionOptions(shots=shots, seed=seed),
        outputs=fq.samples(basis),
    ).require_samples()[0]
    values = torch.zeros(shots, dtype=torch.float64, device=samples.device)
    for index in group.term_indices:
        term = observable.terms[index]
        columns = [positions[q] for q, _ in term.factors]
        parity = samples[:, columns].sum(dim=1) % 2
        values += term.coefficient * (1 - 2 * parity).double()
    return values


def sample_groups(
    circuit: fq.Circuit,
    observable: fq.Observable,
    *,
    shots: int | Sequence[int],
    seed: int,
    pilot_per_group: int = 0,
) -> tuple[GroupedEstimate, ...]:
    """Estimate a Pauli sum for each total budget, including all pilot costs.

    The default splits shots evenly. With at least two pilot samples per group,
    split the remaining budget in proportion to pilot standard deviations after
    reserving two production draws per group. Independent production samples
    avoid reusing data that selected the allocation. Nonzero pilot estimates
    are not required. A constant observable consumes no shots.
    """
    budgets = (shots,) if isinstance(shots, int) else tuple(shots)
    if not budgets or any(type(x) is not int or x < 1 for x in budgets):
        raise ValueError("shots must provide positive integer budgets")
    if type(pilot_per_group) is not int or pilot_per_group < 0 or pilot_per_group == 1:
        raise ValueError("pilot_per_group must be zero or at least two")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("seed must be a nonnegative 31-bit integer")
    if any(is_classical_control_instruction(op) for op in circuit.to_ir().instructions):
        raise ValueError("expected a static circuit")
    if circuit.bsz != 1 or circuit.is_parameterized():
        raise ValueError("provide one bound circuit")
    terms = Hamiltonian.from_observable(observable).terms
    groups = tuple(g for g in group_observables(terms) if g.basis)
    if not groups:
        constant = sum(t.coefficient for t in observable.terms)
        return tuple(GroupedEstimate(constant, 0.0, (), 0) for _ in budgets)
    if any(q >= circuit.n_qubits for g in groups for q, _ in g.basis):
        raise ValueError("observable references a qubit outside the circuit")
    if min(budgets) < len(groups) * (pilot_per_group + 2):
        raise ValueError(
            "insufficient shots for pilots and two production draws per group"
        )
    estimates = []
    for budget in budgets:
        scales = []
        if pilot_per_group:
            for group in groups:
                pilot = _draw(circuit, observable, group, pilot_per_group, seed)
                seed += 1
                scales.append(pilot.std().item())
        sizes = _allocate(
            budget - len(groups) * pilot_per_group, scales or [1.0] * len(groups)
        )
        mean = variance = 0.0
        for group, size in zip(groups, sizes, strict=True):
            data = _draw(circuit, observable, group, size, seed)
            seed += 1
            mean += data.mean().item()
            variance += data.var().item() / size
        estimates.append(
            GroupedEstimate(mean, math.sqrt(variance), sizes, pilot_per_group)
        )
    return tuple(estimates)
