"""Drive Clifford+T trajectories with decoded surgery faults and a 15-to-1 factory."""

from __future__ import annotations

from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery._arrays import _Bits
from flagquantum.qec.resources.fifteen_to_one import FifteenToOneFactory
from flagquantum.simulation.density_matrix import density_matrix_from_ir


def _factory_state(
    factory: FifteenToOneFactory, p: float, scaler: float
) -> tuple[float, torch.Tensor]:
    """Project all four check qubits onto plus, retaining the output coherence."""
    ir = factory.to_ir(physical_error=p, error_rate_scaler=scaler)
    density = density_matrix_from_ir(ir, device="cpu", dtype=torch.complex128)[0]
    # The four check bits occupy the low-order positions. Each plus bra
    # contributes 1/4 for the four-qubit register, on both sides of rho.
    kept = density.reshape(2, 16, 2, 16).sum(dim=(1, 3)) / 16
    acceptance = kept.trace().real.item()
    if acceptance <= 0:
        raise ValueError("no accepted resource states")
    return acceptance, kept / acceptance


_State = NDArray[np.complex128]


def _fault(state: _State, mask: int, errors: _Bits) -> None:
    """Apply the low Z and X bits of one joint residual per trajectory."""
    cols = np.arange(state.shape[1])
    rows = (errors & 1) != 0
    state[np.ix_(rows, (cols & mask) != 0)] *= -1
    rows = (errors & 2) != 0
    state[rows] = state[rows][:, cols ^ mask]


def _inject(
    state: _State, mask: int, resources: _State, errors: _Bits, rng: np.random.Generator
) -> NDArray[np.bool_]:
    """Contract CX and Z readout. Only the decoded bit drives feedback."""
    bit = ((np.arange(state.shape[1]) & mask) != 0).astype(int)
    # The target's Z fault commutes with readout. Its X fault flips the
    # observed result while the unflipped Kraus index selects the data map.
    zero = state * resources[:, bit]
    p0 = np.sum(np.abs(zero) ** 2, axis=1)
    one = rng.random(len(state)) >= p0
    state[:] = np.where(one[:, None], state * resources[:, 1 - bit], zero)
    state /= np.linalg.norm(state, axis=1, keepdims=True)
    _fault(state, mask, errors)
    return cast(NDArray[np.bool_], one ^ ((errors & 8) != 0))


def _distill(
    fd: int, p: float
) -> tuple[FifteenToOneFactory, float, torch.Tensor, torch.Tensor, NDArray[np.float64]]:
    model = FifteenToOneFactory(fd, fd, fd)
    acceptance, rho = _factory_state(model, p, 0.1)
    if not 0 < acceptance <= 1 + 1e-12 or not torch.allclose(
        rho, rho.mH, atol=1e-12, rtol=0
    ):
        raise ValueError("invalid postselected factory output")
    acceptance = min(1.0, acceptance)
    weights, vectors = torch.linalg.eigh((rho + rho.mH) / 2)
    if weights.min().item() < -1e-12 or abs(weights.sum().item() - 1) > 1e-12:
        raise ValueError("expected a positive normalized factory state")
    probs = weights.clamp_min(0).numpy()
    probs /= probs.sum()
    return model, acceptance, rho, vectors, probs
