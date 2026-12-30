"""Prony recurrence and adaptive barycentric power spectrum fitting."""

from __future__ import annotations

import torch


def prony(
    times: torch.Tensor, values: torch.Tensor, n: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Real recurrence on both components enforces conjugate decay poles."""
    if type(n) is not int or n < 1 or 2 * n > times.numel():
        raise ValueError(
            "Prony needs a positive n_modes and at least 2*n_modes samples"
        )
    dt = (times[-1] - times[0]) / (times.numel() - 1)
    windows = torch.cat(
        [values.real.unfold(0, n + 1, 1), values.imag.unfold(0, n + 1, 1)]
    )
    design = windows[:, :-1]
    if torch.linalg.matrix_rank(design) < n:
        raise ValueError("rank deficient Prony fit. Reduce n_modes")
    recurrence = torch.linalg.lstsq(design, windows[:, -1]).solution
    companion = torch.diag(torch.ones(n - 1, device=times.device, dtype=times.dtype), 1)
    companion[-1] = recurrence
    roots = torch.linalg.eigvals(companion)
    if (roots.abs() >= 1).any() or ((roots.imag == 0) & (roots.real <= 0)).any():
        raise ValueError(
            "unstable or aliased Prony roots. Adjust n_modes or sample spacing"
        )
    gamma = -roots.log() / dt
    # Build each conjugate pair explicitly for exact pole matching on all devices.
    real = gamma[gamma.imag == 0]
    pos = gamma[gamma.imag > 0]
    gamma = torch.cat((real, pos, pos.conj()))
    if gamma.numel() != n:
        raise ValueError("inconsistent Prony conjugate pairs")
    basis = torch.exp(-times[:, None] * gamma)
    if torch.linalg.matrix_rank(basis) < n:
        raise ValueError("unresolved Prony modes. Reduce n_modes")
    return torch.linalg.lstsq(basis, values).solution, gamma


def _barycentric(
    x: torch.Tensor, y: torch.Tensor, tol: float, limit: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Greedy AAA with a zero value at infinity (no delta-function term)."""
    free = torch.ones_like(x, dtype=torch.bool)
    residual = y.abs()
    for size in range(1, min(limit, x.numel() // 2) + 1):
        free[residual.masked_fill(~free, -1).argmax()] = False
        z, f = x[~free], y[~free]
        if size == 1:
            residual = (y - f[0]).abs()
            continue
        cauchy = 1 / (x[free, None] - z)
        loewner = (y[free, None] - f) * cauchy
        # Restrict the weights to the null space of f^T.
        null = torch.linalg.qr(f[:, None], mode="complete").Q[:, 1:]
        v = torch.linalg.svd(loewner @ null, full_matrices=False).Vh[-1]
        weights = null @ v
        fit = (cauchy @ (weights * f)) / (cauchy @ weights)
        residual.zero_()
        residual[free] = (fit - y[free]).abs()
        # Real coefficients require an even denominator degree to avoid
        # a forced real pole. Continue refining until poles can pair.
        if size % 2 and residual.max() <= tol * y.abs().max():
            return z, f, weights
    raise ValueError(
        "AAA failed to reach tolerance. Increase max_terms or refine the frequency grid"
    )


def aaa(
    w: torch.Tensor, spectrum: torch.Tensor, tolerance: float, max_terms: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert lower-half-plane poles to C(t) for t >= 0 by inverse Fourier transform."""
    if not w[0] < 0 < w[-1] or (spectrum < 0).any() or spectrum.max() <= 0:
        raise ValueError("AAA requires a nonnegative, nonzero two-sided power spectrum")
    if not 0 < tolerance < 1 or type(max_terms) is not int or max_terms < 3:
        raise ValueError("AAA needs 0 < tolerance < 1 and max_terms >= 3")
    scale = w.abs().max()
    z, f, weights = _barycentric(w / scale, spectrum, tolerance, max_terms)
    if weights.sum().abs() < 1e-14:
        raise ValueError("degenerate AAA denominator")
    # Eliminate the last support point in sum_j w_j/(p-z_j) = 0.
    matrix = (
        torch.diag(z[:-1]) - (z[:-1] - z[-1])[:, None] * weights[:-1] / weights.sum()
    )
    poles = torch.linalg.eigvals(matrix)
    if (poles.imag == 0).any():
        raise ValueError(
            "AAA produced a real pole. Refine the spectrum or change tolerance"
        )
    poles = poles[poles.imag < 0]
    cauchy = 1 / (poles[:, None] - z)
    residues = -(cauchy * f * weights).sum(1) / (cauchy.square() * weights).sum(1)
    gamma = 1j * scale * poles
    eta = -1j * scale * residues
    # Remove roundoff on the imaginary frequency axis before pairing.
    gamma = torch.where(
        gamma.imag.abs() < 128 * torch.finfo(w.dtype).eps * scale,
        gamma.real.to(gamma.dtype),
        gamma,
    )
    # An asymmetric spectrum need not include the opposite oscillation.
    # Zero-weight partners carry its conjugate in the right hierarchy action.
    rates = list(gamma.detach().cpu().tolist())
    missing = [i for i, r in enumerate(rates) if r.conjugate() not in rates]
    if missing:
        gamma = torch.cat((gamma, gamma[missing].conj()))
        eta = torch.cat((eta, eta.new_zeros(len(missing))))
    return eta, gamma
