"""Bounded Hermitian Lanczos iteration for a single local tensor."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

_MAX_SCREEN_SIZE = 64


@dataclass(frozen=True)
class RitzPair:
    value: float
    vector: torch.Tensor
    residual: float
    iterations: int
    converged: bool


def _cuda_step(
    alpha: torch.Tensor, beta: torch.Tensor, scale: torch.Tensor, eps: float
) -> tuple[bool, float, float]:
    """Return breakdown, the next coupling and the diagonal in one read."""
    # Keep threshold rounding in the recurrence dtype. Read the diagnostics
    # together instead of synchronizing separately for each predicate.
    fields = [beta, scale, eps * scale, alpha.real]
    if alpha.is_complex():
        fields.extend((alpha.imag, (64 * eps) * scale))
    norm, magnitude, threshold, diagonal, *hermitian = torch.stack(fields).tolist()
    if not math.isfinite(norm) or not math.isfinite(magnitude):
        raise ValueError("Non-finite Lanczos action.")
    if hermitian and abs(hermitian[0]) > hermitian[1]:
        raise ValueError("Expected a Hermitian action.")
    return bool(norm <= threshold), norm, diagonal


def _exclude_ritz_check(
    diagonal: list[float], couplings: list[float], tolerance: float
) -> bool:
    """Rule out a small lowest Ritz residual using the tridiagonal recurrence.

    If the test can pass then |z[-1]| <= tol / beta for the normalized lowest
    eigenvector z. Bound earlier components backwards from that cap. When
    even these upper bounds cannot give unit norm, no solve is needed.
    The final coupling multiplies the residual and is outside the projection.
    """
    size = len(couplings)
    if not 2 <= size <= _MAX_SCREEN_SIZE or min(couplings) <= 0:
        return False
    # Gershgorin and the Rayleigh quotient give lower <= lambda <= min(diagonal).
    lower = min(
        d - (couplings[i - 1] if i else 0.0) - (couplings[i] if i + 1 < size else 0.0)
        for i, d in enumerate(diagonal)
    )
    scale = max(abs(lower), abs(max(diagonal)), max(couplings))
    if not 1e-140 <= scale <= 1e140:
        return False
    current = tolerance / couplings[-1]
    # Require the implied norm to be below 1/2, well away from a unit vector.
    squared = current * current
    right = 0.0
    # Allow a small backward error in each row of the projected system.
    error = 64 * size * math.ulp(scale)
    for i in range(size - 1, 0, -1):
        if squared >= 0.25:
            return False
        previous = ((diagonal[i] - lower) * current + right + error) / couplings[i - 1]
        right = couplings[i - 1] * current
        current = previous
        squared += current * current
    return squared < 0.25


def _reorthogonalize(
    active: torch.Tensor,
    w: torch.Tensor,
    reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Use two passes even near invariant subspaces."""
    # Conjugating vectors avoids materializing a full conjugated basis.
    # For small matrices the extra vector launches can cost more than a copy.
    large = (
        active.is_cuda
        and active.is_complex()
        and (active.shape[0] >= 8 or w.numel() >= 2**22)
        and active.numel() >= 2**22
    )
    for _ in range(2):
        coeff = (active @ w.conj()).conj() if large else active.conj() @ w
        if reduce_sum is not None:
            coeff = reduce_sum(coeff)
            w.addmv_(active.T, coeff, alpha=-1)
        else:
            w = w - coeff @ active
    return w


def validate_krylov_dim(krylov_dim: int | None) -> None:
    """A restart must have space for a seed and a search direction."""
    if krylov_dim is not None and (
        not isinstance(krylov_dim, int)
        or isinstance(krylov_dim, bool)
        or krylov_dim < 2
    ):
        raise ValueError("krylov_dim must be an integer of at least two.")


@torch.no_grad()
def lowest_ritz_pair(
    apply: Callable[[torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    *,
    max_iterations: int,
    tolerance: float,
    verify: Callable[[torch.Tensor], torch.Tensor] | None = None,
    krylov_dim: int | None = None,
    reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
    global_size: int | None = None,
) -> RitzPair:
    """Find the smallest Ritz value accessible from the supplied seed.

    Assumes a Hermitian action. Convergence measures the absolute residual
    against the original action, not overlap with a global ground state.
    For single precision, verify may evaluate the same action in double
    precision on the rounded candidate. The basis remains in the input dtype.
    On CUDA, double precision uses a tridiagonal bound to skip projected
    solves only when the residual estimate cannot pass the tolerance.
    krylov_dim limits the basis vectors in each cycle. Restarts use the
    last checked Ritz vector and share the total iteration budget.
    """
    if max_iterations < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError(
            "Expected positive iterations and a finite positive tolerance."
        )
    if initial.dtype not in (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        raise ValueError("Expected a single or double precision floating tensor.")
    validate_krylov_dim(krylov_dim)
    if (reduce_sum is None) != (global_size is None):
        raise ValueError("Sharded Lanczos requires both reduction and global size.")
    if reduce_sum is not None and initial.dtype not in (
        torch.complex128,
        torch.float64,
    ):
        raise ValueError("Sharded Lanczos requires double precision.")
    limit = min(max_iterations, initial.numel() if global_size is None else global_size)
    budget = limit
    if krylov_dim is not None and krylov_dim < limit:
        limit = krylov_dim
        budget = max_iterations
    used = 0
    seed = initial
    while True:
        count = min(limit, budget - used)
        pair = _cycle(apply, seed, count, tolerance, verify, reduce_sum)
        used += pair.iterations
        # A one-vector restart would only reassess the same vector.
        if pair.converged or pair.iterations < count or budget - used < 2:
            return RitzPair(
                pair.value, pair.vector, pair.residual, used, pair.converged
            )
        seed = pair.vector


def _cycle(
    apply: Callable[[torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    count: int,
    tolerance: float,
    verify: Callable[[torch.Tensor], torch.Tensor] | None,
    reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None,
) -> RitzPair:
    """One fully reorthogonalized cycle, releasing the basis before restart."""

    def length(x: torch.Tensor) -> torch.Tensor:
        local = torch.linalg.vector_norm(x)
        return local if reduce_sum is None else reduce_sum(local.square()).sqrt()

    norm = length(initial)
    if not 0 < float(norm) < math.inf:
        raise ValueError("Expected a finite nonzero seed.")
    basis = initial.new_empty((count, initial.numel()))
    torch.div(initial.reshape(-1), norm, out=basis[0])
    single = initial.dtype in (
        torch.float32,
        torch.complex64,
    ) and initial.device.type in ("cpu", "cuda")
    if verify is not None and not single:
        raise ValueError(
            "Double-precision verification requires a single-precision CPU or CUDA seed."
        )
    wide = torch.complex128 if initial.is_complex() else torch.float64
    tri = norm.new_zeros((count, count), dtype=torch.float64 if single else norm.dtype)
    eps = torch.finfo(norm.dtype).eps

    def action(x: torch.Tensor, *, checking: bool = False) -> torch.Tensor:
        fn = verify if checking and verify is not None else apply
        y = fn(x.reshape_as(initial))
        if y.shape != initial.shape or y.dtype != x.dtype or y.device != initial.device:
            raise ValueError("Operator changed tensor shape, dtype or device.")
        return y.reshape(-1)

    def assess(x: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, float]:
        # Check the vector after rounding to the actual basis dtype, without
        # subtracting nearly equal single-precision energies.
        if single:
            vector = x.to(wide)
            applied = (
                action(vector, checking=True)
                if verify is not None
                else action(x).to(wide)
            )
            value = torch.vdot(vector, applied).real / torch.vdot(vector, vector).real
        else:
            vector, applied = x, action(x)
        residual = float(length(applied - value * vector))
        if not math.isfinite(residual):
            raise ValueError("Non-finite Ritz residual.")
        return value, residual

    couplings: list[float] = []
    diagonal: list[float] = []
    for j in range(count):
        q = basis[j]
        y = action(q)
        if single:
            q64 = q.to(wide)
            alpha = torch.vdot(q64, y.to(wide)) / torch.vdot(q64, q64).real
            del q64
        else:
            alpha = torch.vdot(q, y)
            if reduce_sum is not None:
                alpha = reduce_sum(alpha)

        tri[j, j] = alpha.real
        # The action may return a view of the basis. Only overwrite our
        # private recurrence buffer and release the action before projection.
        scale = torch.linalg.vector_norm(y)
        w = alpha.real * q
        torch.sub(y, w, out=w)
        del y
        if j:
            w.sub_(tri[j, j - 1] * basis[j - 1])
        active = basis[: j + 1]
        w = _reorthogonalize(active, w, reduce_sum)
        if reduce_sum is None:
            beta = length(w)
        else:
            # Both squared norms are ready after reorthogonalization.
            local = torch.stack((w.norm(), scale))
            beta, scale = reduce_sum(local.square()).sqrt().unbind()
        skip = False
        if beta.is_cuda:
            breakdown, coupling, entry = _cuda_step(alpha, beta, scale, eps)
            stop = breakdown or j + 1 == count
            if not stop and beta.dtype == torch.float64 and j < _MAX_SCREEN_SIZE:
                couplings.append(coupling)
                diagonal.append(entry)
                skip = _exclude_ritz_check(diagonal, couplings, tolerance)
        else:
            if not bool(torch.isfinite(beta) & torch.isfinite(scale)):
                raise ValueError("Non-finite Lanczos action.")
            if alpha.is_complex() and bool(alpha.imag.abs() > 64 * eps * scale):
                raise ValueError("Expected a Hermitian action.")
            stop = j + 1 == count or bool(beta <= eps * scale)
        if not skip:
            if j == 0 and tri.is_cuda:
                # The one-dimensional projected eigenproblem is already diagonal.
                values = tri[0, :1]
                coeff = tri.new_ones(1)
            else:
                values, vectors = torch.linalg.eigh(tri[: j + 1, : j + 1])
                coeff = vectors[:, 0]
            if stop or bool(beta * coeff[-1].abs() <= tolerance):
                x = coeff.to(initial.dtype) @ active
                x.div_(length(x))
                if stop:
                    # Verification can need a second, wider two-site workspace.
                    del q, active, basis, w
                value, residual = assess(x, values[0])
                if stop or residual <= tolerance:
                    return RitzPair(
                        float(value),
                        x.reshape_as(initial),
                        residual,
                        j + 1,
                        residual <= tolerance,
                    )
                del x
        tri[j + 1, j] = tri[j, j + 1] = beta
        # Avoid carrying a full window through the next operator exchange.
        torch.div(w, beta, out=basis[j + 1])
        del w
    raise RuntimeError("Lanczos iteration did not return a Ritz pair.")
