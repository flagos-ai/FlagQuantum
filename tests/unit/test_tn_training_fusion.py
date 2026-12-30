"""Check the exact binary control factorization and its training gradients."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network.training import _default_sliced_labels
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
)
from flagquantum.runtime.executors.tensor_network.training_fusion import (
    _factor_layers,
    factor_cx_layers,
)
from flagquantum.simulation.tensor_network.local import ensure_local_tensor_network_plan
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


def _chain(
    width: int, complex_angles: bool = False
) -> tuple[fq.Circuit, list[torch.Tensor]]:
    c = fq.Circuit(width, device="cpu", dtype=torch.complex128)
    angles = [
        torch.tensor(0.033 * i + 0.14, requires_grad=True, dtype=torch.float64)
        for i in range(width)
    ]
    for layer in range(10):
        for wire, theta in enumerate(angles):
            if complex_angles and layer % 3:
                c.rx(wire, theta=theta)
            else:
                c.ry(wire, theta=theta)
        for wire in range(layer % 2, width - 1, 2):
            c.cx(wire, wire + 1)
    return c, angles


@pytest.mark.parametrize("width", [7, 8])
@pytest.mark.parametrize("complex_angles", [True, False])
def test_factored_values_and_shared_parameter_gradients(
    width: int, complex_angles: bool
) -> None:
    circuit, params = _chain(width, complex_angles)
    for _ in range(2):
        original = ensure_local_tensor_network_plan(circuit, training=True)
        assert factor_cx_layers(original) is original
        fused = _factor_layers(original)
        assert len(fused.nodes) < len(original.nodes)
        # Use a fresh dense state for every reference trajectory point.
        reference, angles = _chain(width, complex_angles)
        with torch.no_grad():
            for dest, source in zip(angles, params, strict=True):
                dest.copy_(source)
        expected = reference.expectation_ps(x=[0], z=[3, width - 1]).real.sum()
        plan = build_tensor_network_expectation(fused, x=[0], z=[3, width - 1])
        got = plan.contract().real.sum()
        torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(
            torch.autograd.grad(got, params),
            torch.autograd.grad(expected, angles),
            rtol=1e-10,
            atol=1e-11,
        )
        with torch.no_grad():
            params[3].add_(0.18)


def test_nonstandard_controls_keep_original_plan() -> None:
    circuit, _ = _chain(8)
    original = ensure_local_tensor_network_plan(circuit, training=True)
    fixed = original.nodes[16].tensor
    for gate in (fixed.flip(0), fixed.clone().requires_grad_()):
        nodes = tuple(
            replace(node, tensor=gate) if node.tensor is fixed else node
            for node in original.nodes
        )
        changed = replace(original, nodes=nodes)
        assert _factor_layers(changed) is changed
    reordered = list(original.nodes)
    reordered[16], reordered[17] = reordered[17], reordered[16]
    swapped = replace(original, nodes=tuple(reordered))
    assert _factor_layers(swapped) is swapped


@pytest.mark.parametrize("world", [4, 8])
def test_wide_control_bonds_keep_all_tasks_and_bound_the_tape(
    world: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    circuit, _ = _chain(100)
    original = ensure_local_tensor_network_plan(circuit, training=True)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert factor_cx_layers(original) is original
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    fused = factor_cx_layers(original)
    assert len(fused.nodes) == len(original.nodes) - 495
    plan = build_tensor_network_expectation(fused, z=[0])
    labels = _default_sliced_labels(plan, slice_count=2, world_size=world)
    selected = automatic_training_cuts(plan, labels)
    assert selected.n_slices == world
    assert len(selected.contraction_path) == len(plan.nodes) - 1
    assert selected.peak_bytes <= 256 * 1024
    assert (
        sum(s.intermediate_size for s in selected.contraction_path) * 16 < 16 * 1024**2
    )


@pytest.mark.parametrize("width", [128, 178, 179])
def test_replay_limit_applies_after_factorization(
    width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit, _ = _chain(width)
    original = ensure_local_tensor_network_plan(circuit, training=True)
    assert 2 * len(original.nodes) + width + 1 > 4096
    fused = factor_cx_layers(original)
    if width == 179:
        assert fused is original
        return
    plan = build_tensor_network_expectation(fused, z=[0])
    assert len(plan.nodes) == 23 * width + 1 <= 4096
    if width == 178:
        # The optimistic bound fits, but the unpaired edge gates count too.
        monkeypatch.setattr(
            "flagquantum.runtime.executors.tensor_network.training_fusion._PACKED_REPLAY_LIMIT",
            len(plan.nodes) - 1,
        )
        assert factor_cx_layers(original) is original
