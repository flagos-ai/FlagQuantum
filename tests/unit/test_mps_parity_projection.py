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


@pytest.mark.parametrize("odd", [0, 1, 3, 4])
def test_compressed_right_qr_preserves_parity_and_zero_columns(odd: int) -> None:
    from flagquantum.simulation.mps.parity import parity_right_qr

    raw = torch.randn(
        4, 8, dtype=torch.complex128, generator=torch.Generator().manual_seed(22)
    )
    order = parity_order(8, raw.device)
    raw[:odd, order[:4]] = 0
    raw[odd:, order[4:]] = 0
    raw[-1] = 0
    site = raw.view(1, 4, 2, 4)
    result = parity_right_qr(site, order)
    assert result is not None
    basis, transfer = result
    q = basis.reshape(4, 8)
    torch.testing.assert_close(q @ q.mH, torch.eye(4, dtype=q.dtype))
    torch.testing.assert_close(transfer[0] @ q, raw)
    assert not (q[:, order[:4]].any(1) & q[:, order[4:]].any(1)).any()
    raw[0, order[0]] = 1e-30j
    raw[0, order[4]] = 1e-30j
    assert parity_right_qr(site, order) is None


@pytest.mark.parametrize("left", [False, True])
def test_compressed_parity_infers_pairs_and_rejects_mixed_support(left: bool) -> None:
    from flagquantum.simulation.mps.parity import ordered_parity_blocks

    pair = torch.zeros(8, 8, dtype=torch.complex128)
    order = parity_order(8, pair.device)
    dynamic = torch.tensor(
        [1, 2, 5, 7, 0, 3, 4, 6] if left else [4, 1, 6, 7, 0, 5, 2, 3]
    )
    view = pair.mT if left else pair
    view[order, dynamic] = torch.arange(1, 9, dtype=torch.float64).to(pair.dtype)
    result = ordered_parity_blocks(
        pair[None], order, compressed="left" if left else "right"
    )
    assert result is not None
    a, b, rows, cols = result
    torch.testing.assert_close(pair[rows][:, cols], torch.block_diag(a, b))
    assert torch.equal(rows if left else cols, dynamic)
    view[order[0], dynamic[4]] = 1e-30j
    assert (
        ordered_parity_blocks(pair[None], order, compressed="left" if left else "right")
        is None
    )
