"""Batch an exact open chain with alternating local and diagonal layers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from flagquantum.core.ir.circuit import Instruction

if TYPE_CHECKING:
    from .state import MPSState


def try_diagonal_layers(gates: tuple[Instruction, ...], state: MPSState) -> bool:
    """Double each internal bond once per verified diagonal layer.

    Add an identity incoming edge at the first site and a dummy control
    projection at the last. Each site now has identical virtual dimensions.
    Fix the dummy incoming index and sum out all outgoing histories at the
    end. No truncation or projection onto a physical state is performed.
    """
    n = state.n_qubits
    depth, remainder = divmod(len(gates) - n, 2 * n - 1)
    if (
        remainder
        or not 2 <= depth <= 4
        or not 10 <= n <= 32
        or state.dtype != torch.complex64
        or state.bsz != 1
        or state.config.max_bond is None
        or state.config.max_bond < 2**depth
        or state.config.cutoff != 0
        or torch.is_grad_enabled()
        or any(d != 1 for d in state.bond_dims)
    ):
        return False
    device = state.device
    singles: list[torch.Tensor] = []
    pairs: list[torch.Tensor] = []
    for i, g in enumerate(gates):
        offset = i % (2 * n - 1)
        single = offset < n
        q = offset if single else offset - n
        matrix = g.matrix
        if (
            g.wires != ((q,) if single else (q, q + 1))
            or g.name != "prebuilt"
            or g.params
            or g.metadata
            or getattr(g, "parameter_slots", {})
            or type(matrix) is not torch.Tensor
            or matrix.requires_grad
            or matrix.layout != torch.strided
            or matrix.dtype != torch.complex64
            or matrix.device != device
            or matrix.shape != ((2, 2) if single else (4, 4))
        ):
            return False
        (singles if single else pairs).append(matrix)
    rotations = torch.stack(singles).view(depth + 1, n, 1, 2, 2)
    operators = torch.stack(pairs)
    diagonals = operators.diagonal(dim1=-2, dim2=-1)
    sites = torch.cat(state.tensors)
    # Recheck mutable matrices on every invocation, including off-diagonal
    # entries too small for a numerical tolerance. Reject nonfinite inputs.
    valid = (operators == torch.diag_embed(diagonals)).all()
    valid &= torch.isfinite(diagonals).all()
    valid &= torch.isfinite(rotations).all()
    valid &= torch.isfinite(sites).all()
    if not bool(valid):
        return False
    diagonals = diagonals.reshape(depth, n - 1, 4)
    phases = torch.cat((diagonals.new_ones(depth, 1, 4), diagonals), dim=1)
    for d in range(depth):
        # Incoming branch b selects phase[b, physical]. Append the new
        # branch above the older bits on both sides of each cut.
        rotated = rotations[d] @ sites
        phase = phases[d].view(n, 2, 1, 2, 1)
        target = (rotated.unsqueeze(1) * phase).flatten(1, 2)
        # The outgoing bit equals the physical bit, resolving the identity
        # into two orthogonal projectors without a two-site decomposition.
        zero, one = target.unbind(2)
        blank = torch.zeros_like(zero)
        sites = torch.stack(
            (torch.cat((zero, blank), -1), torch.cat((blank, one), -1)), dim=2
        )
    sites = rotations[-1] @ sites
    result = [site.unsqueeze(0) for site in sites.unbind()]
    result[0] = result[0][:, :1]
    result[-1] = result[-1].sum(-1, keepdim=True)
    state.tensors[:] = result
    state.eager_two_site_regions += depth * (n - 1)
    state._canonical_center_valid = False
    state.orthogonality_center = None
    return True
