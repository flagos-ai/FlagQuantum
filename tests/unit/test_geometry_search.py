"""Verify Cartesian geometry steps, accounting and termination."""

import pytest
import torch

from flagquantum.algorithms.chemistry.molecular.geometry import (
    nuclear_gradient,
    optimize_geometry,
)
from flagquantum.algorithms.chemistry.molecular.integrals import MolecularGeometry

pytestmark = pytest.mark.unit


def test_polyatomic_backtracking():
    start = MolecularGeometry.from_bohr(
        [("O", (0, 0, 0)), ("H", (1, 0, 0)), ("H", (0, 1, 0))]
    )

    def energy(g):
        return 2 * sum(
            (a - b) ** 2
            for row, target in zip(
                g.in_bohr(), [(0, 0, 0), (1.1, 0, 0), (0, 1.1, 0)], strict=True
            )
            for a, b in zip(row, target, strict=True)
        )

    result = optimize_geometry(start, energy, max_displacement=1)
    assert result.reason == "gradient_tolerance"
    assert result.energies[-1] < 1e-12
    assert result.evaluations > 1 + 18 * len(result.energies) + len(result.energies) - 1
    assert result.geometry.symbols == start.symbols


def test_step_limit_and_bad_inputs():
    g = MolecularGeometry.from_bohr([("H", (0, 0, 1))])
    r = optimize_geometry(g, lambda p: p.in_bohr()[0][2], max_steps=0)
    assert r.reason == "max_steps" and r.evaluations == 7
    torch.testing.assert_close(
        r.gradient, torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    )
    with pytest.raises(ValueError, match="finite"):
        nuclear_gradient(g, lambda _: float("nan"))
    with pytest.raises(ValueError, match="positive"):
        optimize_geometry(g, lambda _: 0.0, step=0.0)


def test_failed_search_keeps_initial_geometry():
    g = MolecularGeometry.from_bohr([("H", (0, 0, 0))])
    r = optimize_geometry(
        g,
        lambda p: (
            0.0 if p.in_bohr()[0][2] == 0 else (2.0 if p.in_bohr()[0][2] > 0 else 1.0)
        ),
    )
    assert r.reason == "line_search_failed" and r.geometry == g
    assert r.energies == (0.0,)
