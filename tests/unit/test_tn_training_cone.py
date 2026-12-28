"""Backward support must preserve the Pauli product and every angle derivative."""

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network.training import _default_sliced_labels
from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
)
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


def _rotation(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64, requires_grad=True)


def test_remap_and_rebind_shared_rotations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    shared, other, unused = map(_rotation, (0.2, -0.7, 1.1))

    def live(c: fq.Circuit, a: int, b: int, target: int) -> None:
        c.ry(a, theta=shared)
        c.rx(b, theta=other)
        c.ry(target, theta=shared)
        c.cx(a, b)
        c.cx(b, target)
        c.rz(b, theta=other)

    source = fq.Circuit(32, device="cpu", dtype=torch.complex128)
    live(source, 3, 9, 26)
    # These gates are outside support even though wire 3 was needed earlier.
    source.rx(3, theta=shared)
    for i in range(10, 24):
        source.ry(i, theta=unused)
    cone = training_cone(source, ((9,), (26,), ()), 8)
    assert cone is not None and cone.axes == ((1,), (2,), ())
    assert len(cone.program.instructions) == 6
    for _ in range(2):
        ref = fq.Circuit(3, device="cpu", dtype=torch.complex128)
        live(ref, 0, 1, 2)
        ref.rx(0, theta=shared)
        expected = ref.expectation_ps(x=[1], y=[2]).real.sum()
        plan = build_tensor_network_expectation(cone.bind(), x=[1], y=[2])
        result = plan.contract().real.sum()
        actual = torch.autograd.grad(result, (shared, other, unused), allow_unused=True)
        assert actual[2] is None
        torch.testing.assert_close(result, expected, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(
            actual[:2],
            torch.autograd.grad(expected, (shared, other)),
            rtol=1e-11,
            atol=1e-11,
        )
        with torch.no_grad():
            shared.add_(0.31)
    with torch.no_grad():
        unused.fill_(float("inf"))
    with pytest.raises(ValueError, match="nonfinite rotation"):
        cone.bind()


def test_grid_default_keeps_the_sliced_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    c = fq.Circuit(100, device="cpu", dtype=torch.complex128)
    for layer in range(8):
        for i in range(100):
            c.ry(i, theta=_rotation(0.01 * i))
        for line in range(10):
            for j in range(layer // 2 % 2, 9, 2):
                if layer % 2:
                    c.cx(10 * j + line, 10 * j + line + 10)
                else:
                    c.cx(10 * line + j, 10 * line + j + 1)
    axes = ((), (), (0,))
    cone = training_cone(c, axes, 8)
    assert cone is not None and cone.program.n_wires == 16
    plan = build_tensor_network_expectation(cone.bind(), z=[0])
    assert len(plan.nodes) == 195
    labels = _default_sliced_labels(plan, slice_count=2, world_size=8)
    original = automatic_training_cuts(plan, labels)
    materialized = automatic_training_cuts(plan, labels, materialize=True)
    assert not original.contraction_path
    assert materialized.sliced_labels == original.sliced_labels
    assert len(materialized.contraction_path) == 194
    assert automatic_training_cuts(plan, labels, materialize=True) is materialized
    assert not automatic_training_cuts(plan, labels).contraction_path
    assert training_cone(c, ((), (), tuple(range(100))), 8) is None
    assert training_cone(c, ((), (), (100,)), 8) is None
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert training_cone(c, axes, 8) is None
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    c.h(99)
    assert training_cone(c, axes, 8) is None
