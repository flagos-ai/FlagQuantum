"""Exact parity decomposition of a single, square MPS pair matrix."""

from __future__ import annotations

from typing import Literal

import torch

from .factorization import (
    _GRAM_EIGH_STATS,
    _cuda_svd,
    _gram_eigh_projected_svd,
    _resolve_mps_factorization_driver,
)
from .rank_local import _contract_pair_matrix


def parity_order(width: int, device: torch.device) -> torch.Tensor:
    """Group computational indices by Hamming weight modulo two."""
    order = sorted(range(width), key=lambda i: i.bit_count() & 1)
    return torch.tensor(order, dtype=torch.long, device=device)


def parity_right_qr(
    site: torch.Tensor, order: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Keep exact zeros when a compressed suffix meets the physical basis."""
    k = order.numel() // 2
    if site.shape != (1, k, 2, k):
        return None
    grouped = site[0].flatten(1).mT.index_select(0, order)
    even, odd = grouped.chunk(2)
    labels = odd.any(0)
    if bool((even.any(0) & labels).any()):
        return None
    # Both row spaces have dimension k, so even zero columns fit either.
    basis = torch.zeros_like(grouped)
    transfer = site.new_zeros((k, k))
    for offset, block, mask in ((0, even, ~labels), (k, odd, labels)):
        indices = mask.nonzero().flatten()
        if indices.numel():
            q, r = torch.linalg.qr(block.index_select(1, indices))
            basis[offset : offset + k].index_copy_(1, indices, q)
            transfer[indices[:, None], indices] = r
    restored = torch.empty_like(basis).index_copy_(0, order, basis)
    return restored.mT.reshape_as(site), transfer.mT.unsqueeze(0)


def parity_blocks(
    left: torch.Tensor,
    right: torch.Tensor,
    matrix: torch.Tensor,
    order: torch.Tensor,
    *,
    reverse: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the two blocks when both physical bases have known parity."""
    pair = _contract_pair_matrix(left, right, matrix, reverse=reverse)
    blocks = ordered_parity_blocks(pair, order)
    return None if blocks is None else blocks[:2]


def ordered_parity_blocks(
    pair: torch.Tensor,
    order: torch.Tensor,
    *,
    compressed: Literal["left", "right", ""] = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Infer the compressed axis from support, then prove both cross blocks zero."""
    n = order.numel()
    if pair.shape != (1, n, n):
        return None
    k = n // 2
    rows = cols = order
    if compressed:
        # The two physical states of each virtual index have opposite
        # parity. One column from each such pair belongs in each sector.
        fixed = pair[0].mT if compressed == "left" else pair[0]
        even, odd = fixed.index_select(0, order).chunk(2)
        partners = torch.arange(n, device=order.device)
        if compressed == "left":
            partners = partners.view(k, 2).mT.flatten()
        low, high = partners.chunk(2)
        swap = odd.any(0).index_select(0, low) | even.any(0).index_select(0, high)
        dynamic = torch.cat(
            (torch.where(swap, high, low), torch.where(swap, low, high))
        )
        if compressed == "left":
            rows = dynamic
        else:
            cols = dynamic
    grouped = pair[0].index_select(0, rows).index_select(1, cols)
    if bool(grouped[k:, :k].any() | grouped[:k, k:].any()):
        return None
    return grouped[:k, :k].contiguous(), grouped[k:, k:].contiguous(), rows, cols


def factor_sector(
    block: torch.Tensor, driver: str | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str | None]:
    """Return all candidate vectors, since either sector can fill the cap."""
    matrix = block.unsqueeze(0)
    resolved, gram = _resolve_mps_factorization_driver(
        matrix, driver=driver, balanced=False
    )
    if gram:
        try:
            u, s, v = _gram_eigh_projected_svd(
                matrix, use_fp64=resolved == "gram_eigh_fp64"
            )
            _GRAM_EIGH_STATS["selected"] += 1
            if resolved == "gram_eigh_fp64":
                _GRAM_EIGH_STATS["selected_fp64"] += 1
            return u[0], s[0], v[0], resolved
        except RuntimeError:
            _GRAM_EIGH_STATS["fallbacks"] += 1
            resolved = "gesvd"
    u, s, vh = _cuda_svd(matrix, driver=resolved)
    return u[0], s[0], s[0, :, None] * vh[0], resolved


def merge_sectors(
    even: torch.Tensor,
    odd: torch.Tensor,
    even_values: torch.Tensor,
    odd_values: torch.Tensor,
    order: torch.Tensor,
    *,
    left: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select a single global rank with identical tie ordering on both peers."""
    k = even.shape[0]
    spectrum, indices = torch.sort(
        torch.cat((even_values, odd_values)), descending=True, stable=True
    )
    factors = even.new_zeros((2 * k, 2 * k))
    factors[:k, :k] = even
    factors[k:, k:] = odd
    selected = factors.index_select(1 if left else 0, indices[:k])
    site = torch.empty_like(selected).index_copy_(0 if left else 1, order, selected)
    return site.reshape(1, k, 2, k), spectrum


def sector_diagnostics(spectrum: torch.Tensor, rank: int) -> tuple[float, float]:
    """Use the global cutoff for both discarded weight and boundary gap."""
    weight, gap = torch.stack(
        (spectrum[rank:].square().sum(), spectrum[rank - 1] - spectrum[rank])
    ).tolist()
    return float(weight), float(gap)
