"""Time-integration schemes for the Lindblad generator.

The generator is applied, never formed: ``derivative`` maps a density matrix to
``d rho / dt``. An explicit scheme is therefore a fixed combination of
applications, an implicit scheme additionally needs a matrix-free linear solve,
and an exponential scheme needs the matrix-free action of the generator's
exponential. No scheme pays for the ``16**n`` entries of the vectorized
generator.

The schemes are not interchangeable in what their accuracy depends on. Runge--
Kutta and Crank--Nicolson are order-``p`` in the step: their error falls as a
power of the step size and vanishes only as the step does. The exponential of a
time-independent generator has no step-size error at all -- the grid is exact up
to the Krylov defect the exponential action measures -- so its accuracy is set
by ``solve_tolerance`` rather than by an order, and it reports no order.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from ..torch.integrators.crank_nicolson import _crank_nicolson_interval
from ..torch.integrators.krylov import _krylov_exponential_interval
from ..torch.integrators.runge_kutta import _runge_kutta_4_step

RUNGE_KUTTA = "runge-kutta"
CRANK_NICOLSON = "crank-nicolson"
KRYLOV_EXPONENTIAL = "krylov-exponential"

DEFAULT_INTEGRATOR = RUNGE_KUTTA

# The explicit output grid defines the integration step, and every scheme that
# carries a step-size error takes the same number of substeps inside one output
# interval. Schemes therefore differ only by the scheme, and a reported step
# size means the same thing for all of them: the step the scheme actually took.
SUBSTEPS_PER_INTERVAL = 2

# The Krylov basis of a matrix-free solve or exponential is bounded so that its
# memory stays independent of the 4**n state; a solve that needs more than this
# many vectors restarts instead of growing the basis.
SOLVE_RESTART = 30

_INTEGRATOR_ORDERS: Mapping[str, int | None] = {
    RUNGE_KUTTA: 4,
    CRANK_NICOLSON: 2,
    KRYLOV_EXPONENTIAL: None,
}

_SUBSTEPS: Mapping[str, int] = {
    RUNGE_KUTTA: SUBSTEPS_PER_INTERVAL,
    CRANK_NICOLSON: SUBSTEPS_PER_INTERVAL,
    # An exponential step is exact for a time-independent generator, so
    # subdividing its interval would repeat the same exact step and pay for it
    # twice.
    KRYLOV_EXPONENTIAL: 1,
}

INTEGRATOR_NAMES: tuple[str, ...] = tuple(_INTEGRATOR_ORDERS)

KRYLOV_SCHEMES: tuple[str, ...] = (CRANK_NICOLSON, KRYLOV_EXPONENTIAL)
# Schemes whose accuracy is a Krylov precision target, not a step order.


def integrator_order(method: str) -> int | None:
    """Return the step-size order of a scheme, or ``None`` if it has none.

    ``None`` is the declared answer for a scheme whose error does not fall as a
    power of the step size: the exponential of a time-independent generator is
    exact on the grid, so a finite order would understate it.
    """

    return _INTEGRATOR_ORDERS[method]


def substeps_per_interval(method: str) -> int:
    """Return how many internal steps a scheme takes across one output interval."""

    return _SUBSTEPS[method]


def advance_interval(
    derivative: Callable[[torch.Tensor], torch.Tensor],
    state: torch.Tensor,
    interval: torch.Tensor,
    *,
    method: str,
    solve_tolerance: float,
    solve_max_iterations: int,
) -> tuple[torch.Tensor, float]:
    """Integrate ``state`` across one output interval with the named scheme.

    The second element of the return value is the relative defect of the last
    Krylov step -- the residual of the implicit solve, or the defect the
    exponential action measured -- or ``0.0`` when the scheme is explicit. The
    caller owns the policy for what defect is acceptable, so a scheme that could
    not reach its target is never silently reported as a converged evolution. An
    unknown method is refused here as well as at planning time; no scheme is
    ever substituted for another.
    """

    if method not in _INTEGRATOR_ORDERS:
        raise ValueError(f"unknown integration method {method!r}")
    step = interval / substeps_per_interval(method)
    if method == RUNGE_KUTTA:
        resolved = step.to(dtype=state.real.dtype)
        for _ in range(SUBSTEPS_PER_INTERVAL):
            state = _runge_kutta_4_step(derivative, state, resolved)
        return state, 0.0
    if method == CRANK_NICOLSON:
        return _crank_nicolson_interval(
            derivative,
            state,
            step.to(dtype=state.real.dtype),
            tolerance=solve_tolerance,
            max_iterations=solve_max_iterations,
            restart=SOLVE_RESTART,
            substeps=SUBSTEPS_PER_INTERVAL,
        )
    return _krylov_exponential_interval(
        derivative,
        state,
        float(step),
        tolerance=solve_tolerance,
        max_iterations=solve_max_iterations,
        restart=SOLVE_RESTART,
    )


__all__ = (
    "CRANK_NICOLSON",
    "DEFAULT_INTEGRATOR",
    "INTEGRATOR_NAMES",
    "KRYLOV_EXPONENTIAL",
    "KRYLOV_SCHEMES",
    "RUNGE_KUTTA",
    "SOLVE_RESTART",
    "SUBSTEPS_PER_INTERVAL",
    "advance_interval",
    "integrator_order",
    "substeps_per_interval",
)
