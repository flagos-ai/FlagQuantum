"""Checked batched Cholesky QR for consecutive equal-width MPS sites."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from ..kernels.dispatch import _opt_in_environment_flag
from .training_policy import _auto_enabled, cuda_stream_is_capturing

_CHAIN_SHAPE = (1, 64, 2, 64)
_MAX_CHAIN_LENGTH = 8
MIN_ALIGNMENT_SITES = 6
# Bound the stored inputs to 2 MiB at width 64 and 4 MiB at width 128.
ALIGNMENT_LIMIT = {64: 32, 128: 16}


class ChainFactorization(NamedTuple):
    """Validated canonical sites and the final transfer of a local run."""

    sites: tuple[torch.Tensor, ...]
    transfer: torch.Tensor
    working_bytes: int


class _ChainOutputs(NamedTuple):
    valid: torch.Tensor
    canonical: torch.Tensor
    transfer: torch.Tensor


def _prefix_chain(
    sites: Sequence[torch.Tensor],
    *,
    right: bool,
    preview: Callable[[torch.Tensor], None] | None = None,
) -> _ChainOutputs:
    """Factor equal square sites with one batched Cholesky and solve.

    The incoming transfer of each site is represented by its Gram matrix.
    For a left sweep, if ``M`` is the previous Gram matrix and ``A`` is the
    next site, the next Gram matrix is ``A^H (M tensor I_2) A``. This removes
    every factorization from the sequential dependency between sites.
    """

    batch = torch.cat(tuple(sites))
    if right:
        batch = batch.transpose(1, 3)
    stored_sites = batch.to(torch.complex64).contiguous()
    del batch
    count, bond, physical, _ = stored_sites.shape
    checked, solved_stored, upper_stored = _solve_segment(
        stored_sites.to(torch.complex128), right, preview
    )
    stored_flat = stored_sites.reshape(count, bond, physical * bond)
    stored_absorbed = torch.matmul(upper_stored[:-1], stored_flat[1:])
    rounded = torch.cat(
        (
            stored_flat[:1].reshape(1, physical * bond, bond),
            stored_absorbed.reshape(count - 1, physical * bond, bond),
        )
    )
    del stored_absorbed
    reconstruction = solved_stored.to(torch.complex128) @ upper_stored.to(
        torch.complex128
    ) - rounded.to(torch.complex128)
    error = torch.view_as_real(reconstruction).square().sum((1, 2, 3))
    energy = torch.view_as_real(rounded.to(torch.complex128)).square().sum((1, 2, 3))
    stored_finite = (
        torch.isfinite(torch.view_as_real(stored_sites)).all()
        & torch.isfinite(torch.view_as_real(solved_stored)).all()
        & torch.isfinite(torch.view_as_real(upper_stored)).all()
    )
    valid = checked & stored_finite & (error <= 1e-12 * energy).all()

    canonical = solved_stored.reshape(count, bond, physical, bond)
    if right:
        canonical = canonical.transpose(1, 3)
    transfer = upper_stored[-1:].mT if right else upper_stored[-1:]
    return _ChainOutputs(valid, canonical, transfer)


def _solve_segment(
    source: torch.Tensor,
    right: bool,
    preview: Callable[[torch.Tensor], None] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Release double precision intermediates before checking rounded outputs."""
    count, bond, physical, right_bond = source.shape
    if physical != 2 or bond != right_bond:
        raise ValueError("canonical chains require equal square bond dimensions")

    site_rows = source.reshape(count, bond, physical, bond)
    metric: torch.Tensor | None = None
    grams: list[torch.Tensor] = []
    for site in site_rows.unbind():
        matrix = site.reshape(physical * bond, bond)
        if metric is None:
            weighted = matrix
        else:
            contracted = torch.matmul(metric, site.reshape(bond, physical * bond))
            weighted = contracted.reshape(physical * bond, bond)
        metric = matrix.mH @ weighted
        grams.append(metric)

    stacked_grams = torch.stack(grams)
    del grams
    eye = torch.eye(bond, dtype=source.dtype, device=source.device)
    finite_metric = torch.isfinite(torch.view_as_real(stacked_grams)).all()
    factors, info = torch.linalg.cholesky_ex(
        torch.where(finite_metric, stacked_grams, eye), upper=True
    )
    factorized = finite_metric & (info == 0).all()
    upper = torch.where(factorized, factors, eye)

    if preview is not None:
        outgoing = upper[-1:].to(torch.complex64)
        preview(outgoing.mT if right else outgoing)
    del stacked_grams, factors
    flat_source = site_rows.reshape(count, bond, physical * bond)
    absorbed = torch.matmul(upper[:-1], flat_source[1:])
    matrices = torch.cat(
        (
            flat_source[:1].reshape(1, physical * bond, bond),
            absorbed.reshape(count - 1, physical * bond, bond),
        )
    )
    del absorbed
    solved = torch.linalg.solve_triangular(
        upper,
        torch.nan_to_num(matrices, posinf=0.0, neginf=0.0),
        upper=True,
        left=False,
    )
    identity = eye.unsqueeze(0)
    defect = (solved.mH @ solved - identity).abs().amax()

    return (
        factorized & (defect < 1e-9),
        solved.to(torch.complex64),
        upper.to(torch.complex64),
    )


def _chain_enabled(site: torch.Tensor) -> bool:
    if (
        not site.is_cuda
        or site.dtype != torch.complex64
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
    ):
        return False
    override = os.getenv("FQ_MPS_CHAIN_QR")
    if override is not None:
        return _opt_in_environment_flag("FQ_MPS_CHAIN_QR")
    return _auto_enabled(site.device)


def chain_enabled(site: torch.Tensor) -> bool:
    """Whether the current execution policy admits checked local chains."""

    return _chain_enabled(site)


def alignment_width(site: torch.Tensor, cap: int) -> int:
    """Select a bounded local alignment segment for canonical inference."""
    if (
        cap not in ALIGNMENT_LIMIT
        or not site.is_cuda
        or site.dtype != torch.complex64
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or torch.compiler.is_compiling()
        or any(
            key in os.environ
            for key in ("FQ_MPS_CHAIN_QR", "FQ_MPS_AUTO", "FQ_MPS_SVD_DRIVER")
        )
        or cuda_stream_is_capturing(site.device)
        or torch.get_device_module(site.device).get_device_name(site.device)
        != "NVIDIA A100-SXM4-40GB"
    ):
        return 0
    return cap


def try_alignment_segment(
    sites: Sequence[torch.Tensor],
    *,
    right: bool,
    preview: Callable[[torch.Tensor], None] | None = None,
) -> ChainFactorization | None:
    """Validate the whole run before committing any site or boundary transfer."""
    if not sites:
        return None
    bond = sites[0].shape[1]
    if not MIN_ALIGNMENT_SITES <= len(sites) <= ALIGNMENT_LIMIT.get(bond, 0):
        return None
    if any(
        site.shape != (1, bond, 2, bond)
        or site.dtype != torch.complex64
        or site.device != sites[0].device
        or site.requires_grad
        for site in sites
    ):
        return None
    return _factor_chain(sites, right=right, preview=preview)


def _factor_chain(
    sites: Sequence[torch.Tensor],
    *,
    right: bool,
    preview: Callable[[torch.Tensor], None] | None = None,
) -> ChainFactorization | None:
    outputs = _prefix_chain(sites, right=right, preview=preview)
    if not bool(outputs.valid):
        return None
    count = len(sites)
    site_bytes = sites[0].numel() * sites[0].element_size()
    # Account for the stored outputs retained while the batch workspace and
    # validation buffers coexist.
    working = count * site_bytes * 12
    return ChainFactorization(
        tuple(outputs.canonical[index : index + 1] for index in range(count)),
        outputs.transfer,
        working,
    )


def try_canonical_chain(
    sites: Sequence[torch.Tensor], *, right: bool
) -> ChainFactorization | None:
    """Factor a supported local run or leave every input untouched."""

    count = len(sites)
    if not 2 <= count <= _MAX_CHAIN_LENGTH or not _chain_enabled(sites[0]):
        return None
    device = sites[0].device
    if any(
        site.shape != _CHAIN_SHAPE
        or site.device != device
        or site.dtype != torch.complex64
        or site.requires_grad
        for site in sites
    ):
        return None
    return _factor_chain(sites, right=right)


__all__ = (
    "ALIGNMENT_LIMIT",
    "MIN_ALIGNMENT_SITES",
    "ChainFactorization",
    "alignment_width",
    "try_alignment_segment",
    "chain_enabled",
    "try_canonical_chain",
)
