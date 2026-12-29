"""Matrix-free local Hamiltonians on open-chain MPS windows."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from .mpo import MPOEnvironment


def _bind_two_site(
    left: torch.Tensor, first: torch.Tensor, second: torch.Tensor, right: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Pack fixed operands once for the lifetime of one local solve."""
    a, l_bond, c = left.shape
    s, r_bond, d = right.shape
    middle = first.shape[1]
    # Preserve the contraction order of the four einsums, including the
    # order of each pair of summed indices: c, (l,q), (j,m), (d,r).
    lhs = left.reshape(1, a * l_bond, c)
    core1 = first.permute(0, 3, 2, 1).reshape(1, 2 * l_bond, 2 * middle)
    core2 = second.permute(3, 0, 2, 1).reshape(1, 2 * middle, 2 * r_bond)
    rhs = right.permute(2, 1, 0).reshape(1, d * r_bond, s)

    def contract(theta: torch.Tensor) -> torch.Tensor:
        # Keep one live intermediate across successive matrix products.
        x = torch.bmm(lhs, theta.reshape(1, c, 4 * d))
        x = x.view(a, 2 * l_bond, 2 * d).transpose(1, 2)
        x = torch.bmm(x.reshape(1, a * 2 * d, 2 * l_bond), core1)
        x = x.view(a, 2, d, 2, middle).permute(0, 3, 2, 1, 4)
        x = torch.bmm(x.reshape(1, a * 2 * d, 2 * middle), core2)
        x = x.view(a * 2, d, 2, r_bond).transpose(1, 2)
        return torch.bmm(x.reshape(1, a * 4, d * r_bond), rhs).view(a, 2, 2, s)

    return contract


def effective_hamiltonian(
    environment: MPOEnvironment, start: int, width: int, *, offset: float = 0.0
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bind a one- or two-site action for a single mixed-canonical MPS.

    The external bases must be orthonormal for the ordinary eigenproblem
    and identity shift. Rebind after editing either external basis or either local MPO core.
    The local tensor has no batch axis and retains both virtual legs.
    """
    if width not in (1, 2) or not math.isfinite(offset):
        raise ValueError("Expected one or two sites and a finite identity offset.")
    if environment.sites[0].shape[0] != 1:
        raise ValueError("Local solves require a single MPS.")
    left, right = environment.outside(start, start + width)
    first = environment.cores[start]
    shape = (left.shape[-1],) + (2,) * width + (right.shape[-1],)

    packed = None
    if (
        width == 2
        and left.is_cuda
        and left.dtype in (torch.complex64, torch.complex128)
        and not torch.is_grad_enabled()
        and shape[0] > 1
        and shape[-1] > 1
    ):
        packed = _bind_two_site(left[0], first, environment.cores[start + 1], right[0])

    def apply(theta: torch.Tensor) -> torch.Tensor:
        if (
            theta.shape != shape
            or theta.dtype != left.dtype
            or theta.device != left.device
        ):
            raise ValueError("Local tensor must match window shape, dtype and device.")
        # Contract from the left, carrying just one MPO bond at each step.
        # A callable bound under no_grad may later be used with autograd.
        if packed is not None and not torch.is_grad_enabled():
            result = packed(theta)
        elif width == 1:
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
