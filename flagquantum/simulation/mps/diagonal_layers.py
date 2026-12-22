"""Batch an exact open chain with alternating local and diagonal layers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from flagquantum.core.ir.circuit import Instruction

from .controlled import expand_controlled_site

if TYPE_CHECKING:
    from .state import MPSState


def try_diagonal_layers(gates: tuple[Instruction, ...], state: MPSState) -> bool:
    """Called only after controlled_fits checked every diagonal and cut.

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
    diagonals = torch.stack(pairs).diagonal(dim1=-2, dim2=-1).view(depth, n - 1, 4)
    phases = torch.cat((diagonals.new_ones(depth, 1, 4), diagonals), dim=1)
    sites = torch.cat(state.tensors)
    for d in range(depth):
        sites = expand_controlled_site(
            rotations[d] @ sites,
            control=False,
            left=False,
            gate="prebuilt",
            diagonal=phases[d],
            project_opposite=True,
        )
    sites = rotations[-1] @ sites
    result = [site.unsqueeze(0) for site in sites.unbind()]
    result[0] = result[0][:, :1]
    result[-1] = result[-1].sum(-1, keepdim=True)
    state.tensors[:] = result
    pairs_count = depth * (n - 1)
    state.controlled_expansion_count += pairs_count
    state.eager_two_site_regions += pairs_count
    state.spatial_one_site_bucket_count += depth + 1
    state.spatial_one_site_bucketed_gate_count += len(singles)
    state._canonical_center_valid = False
    state.orthogonality_center = None
    return True
