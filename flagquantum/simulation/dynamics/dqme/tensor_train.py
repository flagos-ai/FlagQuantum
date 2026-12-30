"""Projected bosonic generator as an MPO acting on mixed-dimension MPS cores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.simulation.mps.factorization import (
    _cuda_svd,
    _discarded_weight,
    _pair_qr,
    _select_rank,
)

from ..integrators import SUBSTEPS_PER_INTERVAL
from ..lindblad.generator import Liouvillian
from .evolution import Problem

Chain = list[torch.Tensor]


@dataclass
class Rounding:
    """Left orthogonalize, then truncate Schmidt spectra from the right."""

    max_bond: int
    cutoff: float
    largest_bond: int = 1
    discarded_weight: float = 0.0

    def __call__(self, cores: Chain) -> Chain:
        for i in range(len(cores) - 1):
            a, n, b = cores[i].shape
            q, r = _pair_qr(cores[i].reshape(a * n, b))
            cores[i] = q.reshape(a, n, -1)
            cores[i + 1] = torch.einsum("ab,bnc->anc", r, cores[i + 1])
        return self.truncate(cores)

    def truncate(self, cores: Chain) -> Chain:
        """Sweep an already left-orthogonal chain from right to left."""
        for i in range(len(cores) - 1, 0, -1):
            a, n, b = cores[i].shape
            u, s, vh = _cuda_svd(cores[i].reshape(a, n * b), driver="auto")
            rank = _select_rank(s, self.max_bond, self.cutoff)
            self.largest_bond = max(self.largest_bond, rank)
            self.discarded_weight += _discarded_weight(s, rank)
            cores[i] = vh[:rank].reshape(rank, n, b).contiguous().clone()
            cores[i - 1] = cores[i - 1] @ (u[:, :rank] * s[:rank])
        return cores


def _add(x: Chain, y: Chain, weight: torch.Tensor) -> Chain:
    """Represent x + weight*y by direct sums of the virtual bonds."""
    result = [torch.cat((x[0], weight * y[0]), dim=2)]
    for a, b in zip(x[1:-1], y[1:-1], strict=True):
        core = a.new_zeros(a.size(0) + b.size(0), a.size(1), a.size(2) + b.size(2))
        core[: a.size(0), :, : a.size(2)] = a
        core[a.size(0) :, :, a.size(2) :] = b
        result.append(core)
    result.append(torch.cat((x[-1], y[-1]), dim=0))
    return result


def _transitions(
    n: int, w: int, rdim: int, owner: int, first: bool, last: bool
) -> list[tuple[int, int, int, float]]:
    entries = []

    def link(channel: int, i: int, occ: int, y: int, j: int, value: float) -> None:
        entries.append((channel, occ, (i * n + y) * rdim + j, value))

    for tier in range(1 if first else n):
        for occ in range(n - tier):
            total = tier + occ
            j = 0 if last else total * w
            for c in range(1 if first else w):
                if last and total == n - 1 and c >= 2 and (c - 2) % 3 != 0:
                    continue
                link(0, tier * w + c, occ, occ, j + c, 1)
            base = 2 + 3 * owner
            link(1, tier * w, occ, occ, j + 1, occ)
            if occ:
                link(2, tier * w, occ, occ - 1, j + base, occ**0.5)
            if total < n - 1:
                link(3, tier * w, occ, occ + 1, j + base + 1, (occ + 1) ** 0.5)
                link(4, tier * w, occ, occ + 1, j + base + 2, (occ + 1) ** 0.5)
    return entries


def mpo_bytes(p: Problem) -> int:
    """Count (source, destination, coefficient) triples without building the MPO."""
    n = p.max_tier + 1
    modes = len(p.coefficients[0])
    interactions = len(p.couplings)
    entries = 2 * n + 3 * (n - 1)
    if modes > 1:
        pairs = n * (n + 1) // 2
        entries += (modes - 1) * ((3 + 3 * interactions) * pairs + 3 * (pairs - n))
        entries -= 2 * interactions * n
    return entries * (16 + p.initial.element_size())


class ProjectedMPO:
    """Carry the input tier and one outstanding system action on each bond.

    Channel zero applies the system Liouvillian. Channel one passes a decay
    term. Each interaction adds a commutator and two one-sided channels.
    The last mode rejects upward transitions from the top tier.
    """

    def __init__(self, p: Problem):
        eta, right, gamma = p.coefficients
        self.free = Liouvillian(
            p.hamiltonian, p.collapse, hilbert_dimension=p.initial.size(-1)
        )
        self.couplings = p.couplings
        self.d = p.initial.size(-1)
        self.width = 2 + 3 * len(p.couplings)
        n = p.max_tier + 1
        w = self.width
        magnitude = (eta.abs() + right.abs()) / 2
        scale = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude)).sqrt()
        owners = [i for i, count in enumerate(p.mode_counts) for _ in range(count)]
        self.sites = []
        # Precompute integer transition templates on CPU, then bind device weights.
        for k, owner in enumerate(owners):
            last = k == len(owners) - 1
            ldim = 1 if k == 0 else n * w
            rdim = w if last else n * w
            entries = _transitions(n, w, rdim, owner, k == 0, last)
            weights = torch.stack(
                (
                    gamma.new_ones(()),
                    -gamma[k],
                    -1j * scale[k],
                    -1j * eta[k] / scale[k],
                    1j * right[k] / scale[k],
                )
            )
            channel, source, destination, factor = zip(*entries, strict=True)
            ix = torch.tensor(source, device=gamma.device)
            dest = torch.tensor(destination, device=gamma.device)
            value = weights[torch.tensor(channel, device=gamma.device)] * torch.tensor(
                factor, dtype=gamma.real.dtype, device=gamma.device
            )
            self.sites.append((ldim, rdim, ix, dest, value))

    def __call__(self, x: Chain) -> Chain:
        result = []
        carry = None
        for site, core in zip(self.sites, x[:-1], strict=True):
            left_dim, right_dim, ix, dest, value = site
            a, n, b = core.shape
            contracted = core.new_zeros(a, left_dim * n * right_dim, b)
            contracted.index_add_(
                1, dest, core.index_select(1, ix) * value[None, :, None]
            )
            # Absorb the previous transfer and orthogonalize as sites arrive.
            # Never keep a whole chain of unrounded MPO products.
            site_core = (
                contracted.reshape(a * left_dim, n, right_dim, b)
                .transpose(2, 3)
                .reshape(a * left_dim, -1)
            )
            if carry is not None:
                site_core = carry @ site_core
            q, carry = _pair_qr(site_core.reshape(-1, b * right_dim))
            result.append(q.reshape(site_core.size(0), n, -1))
        rho = x[-1].reshape(-1, self.d, self.d)
        terms = [self.free.derivative(rho), rho]
        for op in self.couplings:
            left = op @ rho
            right = rho @ op
            terms.extend((left - right, left, right))
        assert carry is not None
        result.append(
            (carry @ torch.stack(terms, dim=1).reshape(-1, self.d**2)).unsqueeze(-1)
        )
        return result


def _vacuum(cores: Chain, d: int) -> torch.Tensor:
    v = cores[0][:, 0, :]
    for core in cores[1:-1]:
        v = v @ core[:, 0, :]
    return (v @ cores[-1][..., 0]).reshape(d, d)


def evolve_mps(
    p: Problem, max_bond: int, cutoff: float
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Propagate only cores. No full hierarchy is allocated for readout."""
    rho = p.initial
    mpo = ProjectedMPO(p)
    truncate = Rounding(max_bond, cutoff)
    zero = rho.new_zeros(1, p.max_tier + 1, 1)
    zero[0, 0, 0] = 1
    state = [zero.clone() for _ in mpo.sites] + [rho.reshape(1, -1, 1)]
    trajectory = [rho]
    peak = sum(c.numel() for c in state)
    for interval in p.times.diff():
        h = interval / SUBSTEPS_PER_INTERVAL
        for _ in range(SUBSTEPS_PER_INTERVAL):
            k1 = truncate.truncate(mpo(state))
            k2 = truncate.truncate(mpo(truncate(_add(state, k1, h / 2))))
            k3 = truncate.truncate(mpo(truncate(_add(state, k2, h / 2))))
            k4 = truncate.truncate(mpo(truncate(_add(state, k3, h))))
            updated = state
            for slope, weight in ((k1, h / 6), (k2, h / 3), (k3, h / 3), (k4, h / 6)):
                updated = _add(updated, slope, weight)
            state = truncate(updated)
            peak = max(peak, sum(c.numel() for c in state))
        trajectory.append(_vacuum(state, rho.size(-1)))
    physical = torch.stack(trajectory)
    if not torch.isfinite(physical).all():
        raise ValueError("nonfinite MPS trajectory")
    return physical, dict(
        peak_state_bytes=peak * rho.element_size(),
        largest_bond=truncate.largest_bond,
        discarded_weight=truncate.discarded_weight,
        mpo_bytes=sum(
            t.numel() * t.element_size() for site in mpo.sites for t in site[2:]
        ),
    )
