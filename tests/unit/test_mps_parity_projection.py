"""An exact two-sector split still has one global Schmidt rank budget."""

import pytest
import torch

from flagquantum.simulation.mps.parity import (
    factor_sector,
    merge_sectors,
    parity_blocks,
    parity_order,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("left,right", [(0, 1), (1, 0)])
def test_parity_requires_exact_zero_outside_blocks(left: int, right: int) -> None:
    matrix = torch.eye(8, dtype=torch.complex128)
    peer = matrix.clone().reshape(1, 8, 2, 4)
    gate = torch.eye(4, dtype=matrix.dtype)
    order = parity_order(8, matrix.device)
    assert (
        parity_blocks(matrix.reshape(1, 4, 2, 8), peer, gate, order, reverse=False)
        is not None
    )
    matrix[left, right] = 1e-30j
    assert (
        parity_blocks(matrix.reshape(1, 4, 2, 8), peer, gate, order, reverse=True)
        is None
    )


@pytest.mark.parametrize("tie", [False, True])
def test_unequal_sector_ranks_and_stable_global_tie(tie: bool) -> None:
    even = torch.diag(torch.tensor([9, 7, 6, 1], dtype=torch.complex128))
    odd = torch.diag(torch.tensor([8, 6 if tie else 5, 3, 2], dtype=torch.complex128))
    u, s, v, _ = factor_sector(even, "gesvd")
    a, t, b, _ = factor_sector(odd, "gesvd")
    order = parity_order(8, even.device)
    left, values = merge_sectors(u, a, s, t, order, left=True)
    right, other = merge_sectors(v, b, s, t, order, left=False)
    assert values.tolist() == [9, 8, 7, 6, 6 if tie else 5, 3, 2, 1]
    torch.testing.assert_close(values, other)
    basis = left.reshape(8, 4)
    torch.testing.assert_close(basis.mH @ basis, torch.eye(4, dtype=even.dtype))
    projected = basis @ right.reshape(4, 8)
    expected = torch.diag(torch.tensor([9, 7, 6, 0, 8, 0, 0, 0], dtype=even.dtype))
    torch.testing.assert_close(projected[order][:, order], expected)
