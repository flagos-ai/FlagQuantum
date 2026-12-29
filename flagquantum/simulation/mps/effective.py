"""Matrix-free local Hamiltonians on open-chain MPS windows."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from .mpo import MPOEnvironment


def effective_hamiltonian(
    environment: MPOEnvironment, start: int, width: int, *, offset: float = 0.0
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bind a one- or two-site action for a single mixed-canonical MPS.

    The external bases must be orthonormal for the ordinary eigenproblem
    and identity shift. Rebind after editing either external basis.
    The local tensor has no batch axis and retains both virtual legs.
    """
    if width not in (1, 2) or not math.isfinite(offset):
        raise ValueError("Expected one or two sites and a finite identity offset.")
    if environment.sites[0].shape[0] != 1:
        raise ValueError("Local solves require a single MPS.")
    left, right = environment.outside(start, start + width)
    first = environment.cores[start]
    shape = (left.shape[-1],) + (2,) * width + (right.shape[-1],)

    def apply(theta: torch.Tensor) -> torch.Tensor:
        if (
            theta.shape != shape
            or theta.dtype != left.dtype
            or theta.device != left.device
        ):
            raise ValueError("Local tensor must match window shape, dtype and device.")
        # Contract from the left, carrying just one MPO bond at each step.
        if width == 1:
            ket = torch.einsum("alc,cqd->alqd", left[0], theta)
            projected = torch.einsum("alqd,lrpq->aprd", ket, first)
            result = torch.einsum("aprd,srd->aps", projected, right[0])
        else:
            pair = torch.einsum("alc,cqjd->alqjd", left[0], theta)
            partial = torch.einsum("alqjd,lmpq->apmjd", pair, first)
            applied = torch.einsum(
                "apmjd,mrij->apird", partial, environment.cores[start + 1]
            )
            result = torch.einsum("apird,srd->apis", applied, right[0])
        return result + offset * theta if offset else result

    return apply
