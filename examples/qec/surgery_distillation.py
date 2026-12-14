"""Feed a postselected FlagQuantum 15-to-1 density matrix into logical T injection."""

from __future__ import annotations

import math
from functools import lru_cache

import torch

from examples.qec.surgery_injection import _instrument, _magic, _Pauli
from flagquantum.qec.resources.fifteen_to_one import FifteenToOneFactory
from flagquantum.simulation.density_matrix import density_matrix_from_ir


@lru_cache(maxsize=1)
def _accepted_counts() -> tuple[int, ...]:
    """Enumerate all independent Z patterns using four binary parity checks."""
    counts = [0] * 16
    for pattern in range(1 << 15):
        syndrome = 0
        for column in range(1, 16):
            if pattern & (1 << (column - 1)):
                syndrome ^= column
        if syndrome == 0:
            counts[pattern.bit_count()] += 1
    return tuple(counts)


def _ideal_factory(p: float) -> tuple[float, float]:
    """Acceptance and conditional logical Z probability for perfect checks."""
    if not 0 <= p <= 1:
        raise ValueError("expected a probability")
    weights = [
        count * p**k * (1 - p) ** (15 - k) for k, count in enumerate(_accepted_counts())
    ]
    accepted = math.fsum(weights)
    return accepted, math.fsum(weights[1::2]) / accepted


def _factory_state(
    factory: FifteenToOneFactory, p: float, scaler: float
) -> tuple[float, torch.Tensor]:
    """Project all four check wires onto plus, retaining the output coherence."""
    ir = factory.to_ir(physical_error=p, error_rate_scaler=scaler)
    density = density_matrix_from_ir(ir, device="cpu", dtype=torch.complex128)[0]
    # The four check bits occupy the low-order positions. Each plus bra
    # contributes 1/4 for the four-wire register, on both sides of rho.
    kept = density.reshape(2, 16, 2, 16).sum(dim=(1, 3)) / 16
    acceptance = kept.trace().real.item()
    if acceptance <= 0:
        raise ValueError("no accepted resource states")
    return acceptance, kept / acceptance


def _injected_choi(
    resource: torch.Tensor, incoming: _Pauli | None = None
) -> torch.Tensor:
    """Mix both outcomes of every occupied resource eigenstate without discarding shots."""
    resource = resource.to(device="cpu", dtype=torch.complex128)
    if (
        resource.shape != (2, 2)
        or not torch.isfinite(resource).all()
        or not torch.allclose(resource, resource.mH, atol=1e-12, rtol=0)
        or abs(resource.trace().item() - 1) > 1e-12
    ):
        raise ValueError("expected a normalized Hermitian single-qubit density matrix")
    weights, states = torch.linalg.eigh(resource)
    if weights.min().item() < -1e-12:
        raise ValueError("expected a positive semidefinite state")
    choi = torch.zeros((4, 4), dtype=torch.complex128)
    for weight, state in zip(weights, states.T, strict=True):
        if weight <= 0:
            continue
        for branch in _instrument(state, incoming=incoming or _Pauli()):
            vector = branch.logical().flatten() / math.sqrt(2)
            choi += weight * torch.outer(vector, vector.conj())
    return choi


def _infidelity(choi: torch.Tensor) -> float:
    """Entanglement infidelity relative to the ideal T channel."""
    target = torch.diag(_magic()).flatten()
    return (1 - torch.vdot(target, choi @ target).real).item()


def main() -> None:
    """Report perfect-check and native noisy factory results separately."""
    for p in (0.001, 0.01):
        accepted, error = _ideal_factory(p)
        print(
            f"Independent Z p={p:g} acceptance={accepted:.12g} conditional_Z={error:.12g}"
        )
    for distances, p in (((7, 3, 3), 1e-4), ((9, 3, 3), 1e-3), ((17, 7, 7), 1e-3)):
        accepted, rho = _factory_state(FifteenToOneFactory(*distances), p, 0.1)
        error = 1 - torch.vdot(_magic(), rho @ _magic()).real.item()
        injected = _infidelity(_injected_choi(rho))
        print(
            f"Native factory {distances} physical_error={p:g} acceptance={accepted:.12g} resource_infidelity={error:.12g} T_entanglement_infidelity={injected:.12g}"
        )


if __name__ == "__main__":
    main()
