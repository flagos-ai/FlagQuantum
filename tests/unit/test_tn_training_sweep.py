"""Validate the diagonal sweep with independent statevector derivatives."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
    execute_sliced_tn_explicit_reverse,
)
from flagquantum.runtime.executors.tensor_network.training import (
    _default_sliced_labels,
)
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
)
from flagquantum.runtime.executors.tensor_network.training_sweep import diagonal_sweep
from flagquantum.simulation.tensor_network.contraction import (
    _dynamic_path_from_pair_steps,
)
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


def _ring(
    n: int, layers: int, complex_gates: bool
) -> tuple[fq.Circuit, list[torch.Tensor]]:
    circuit = fq.Circuit(n, device="cpu", dtype=torch.complex128)
    angles = []
    for layer in range(layers):
        for wire in range(n):
            theta = torch.tensor(
                0.12 * layer + 0.03 * wire, dtype=torch.float64, requires_grad=True
            )
            angles.append(theta)
            if complex_gates and layer % 2:
                circuit.rx(wire, theta=theta)
            else:
                circuit.ry(wire, theta=theta)
        for wire in range(n):
            circuit.cx(wire, (wire + 1) % n)
    return circuit, angles


@pytest.mark.parametrize("complex_gates", [False, True])
def test_projected_sweep_preserves_gradients(complex_gates: bool) -> None:
    circuit, parameters = _ring(16, 4, complex_gates)
    plan = build_tensor_network_expectation(circuit, z=[0])
    path = diagonal_sweep(plan)
    assert len(path) == len(plan.nodes) - 1
    assert len(_dynamic_path_from_pair_steps(plan.nodes, path)) == len(path)
    labels = _default_sliced_labels(plan, slice_count=2, world_size=4)
    selected = automatic_training_cuts(plan, labels)
    assert selected.peak_size <= 32768
    actual = execute_sliced_tn_explicit_reverse(plan, selected, parameters)
    loss = circuit.expectation_ps(z=[0]).real.sum()
    gradients = torch.autograd.grad(loss, parameters)
    torch.testing.assert_close(actual.value.real.sum(), loss, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(
        actual.parameter_gradients, gradients, atol=1e-11, rtol=1e-11
    )


def test_sweep_rejects_an_incomplete_or_disconnected_row() -> None:
    circuit, _ = _ring(12, 3, False)
    plan = build_tensor_network_expectation(circuit, z=[0])
    assert diagonal_sweep(plan)
    assert not diagonal_sweep(replace(plan, nodes=plan.nodes[:-1]))
    nodes = list(plan.nodes)
    nodes[25], nodes[29] = nodes[29], nodes[25]
    assert not diagonal_sweep(replace(plan, nodes=tuple(nodes)))


def test_deep_ring_limits_projected_peak_without_more_tasks() -> None:
    circuit, _ = _ring(32, 6, False)
    plan = build_tensor_network_expectation(circuit, z=[0])
    labels = _default_sliced_labels(plan, slice_count=2, world_size=8)
    selected = automatic_training_cuts(plan, labels)
    assert selected.n_slices == 8
    assert len(selected.contraction_path) == len(plan.nodes) - 1
    assert selected.peak_bytes <= 64 * 1024**2
    assert (
        sum(x.intermediate_size for x in selected.contraction_path) * 16 < 2 * 1024**3
    )


def test_wide_sweep_keeps_single_assignment_within_replay_budget() -> None:
    circuit, _ = _ring(100, 6, False)
    plan = build_tensor_network_expectation(circuit, z=[0])
    labels = _default_sliced_labels(plan, slice_count=2, world_size=8)
    selected = automatic_training_cuts(plan, labels)
    assert selected.n_slices == 8
    assert len(selected.contraction_path) == len(plan.nodes) - 1 > 2048
    assert selected.peak_bytes <= 64 * 1024**2
    assert (
        sum(x.intermediate_size for x in selected.contraction_path)
        * selected.element_size_bytes
        < 12 * 1024**3
    )
    nodes = list(plan.nodes)
    nodes[201], nodes[205] = nodes[205], nodes[201]
    irregular = replace(plan, nodes=tuple(nodes))
    assert not diagonal_sweep(irregular)
    assert automatic_training_cuts(irregular, labels) == irregular.slicing_plan(
        sliced_labels=labels
    )


@pytest.mark.parametrize(
    "n, layers, tasks", [(64, 6, 4), (80, 6, 8), (100, 5, 4), (100, 6, 8)]
)
def test_default_sweep_adds_a_cut_only_to_fit_the_replay_tape(
    n: int, layers: int, tasks: int
) -> None:
    circuit, _ = _ring(n, layers, False)
    plan = build_tensor_network_expectation(circuit, z=[0])
    labels = _default_sliced_labels(plan, slice_count=2, world_size=4)
    assert len(labels) == 2
    selected = automatic_training_cuts(plan, labels)
    assert selected.n_slices == tasks
    assert selected.slice_shape == (2,) * len(selected.sliced_labels)
    assert 2 ** len(selected.sliced_labels) == tasks
    assert selected.total_estimated_cost == tasks * selected.per_slice_cost
    assert selected.recomputation_factor == pytest.approx(
        selected.total_estimated_cost / selected.baseline_estimated_cost
    )
    outputs = sum(step.intermediate_size for step in selected.contraction_path)
    leaves = sum(node.tensor.numel() for node in plan.nodes)
    assert (outputs + leaves) * selected.element_size_bytes <= 12 * 1024**3
    if tasks == 8:
        more = _default_sliced_labels(plan, slice_count=2, world_size=8)
        forced = automatic_training_cuts(plan, more)
        assert selected.sliced_labels == forced.sliced_labels
        assert selected.contraction_path == forced.contraction_path


def test_wide_training_keeps_sliced_quality_search_and_uses_sweep_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cuts

    circuit, _ = _ring(80, 6, False)
    plan = build_tensor_network_expectation(circuit, z=[0])
    labels = _default_sliced_labels(plan, slice_count=2, world_size=4)
    original = plan.slicing_plan(sliced_labels=labels)
    reference = training_cuts.select_training_cuts(plan, original)
    sweep_cost = sum(s.estimated_cost for s in diagonal_sweep(plan))
    expected = replace(
        reference,
        baseline_estimated_cost=sweep_cost,
        recomputation_factor=reference.total_estimated_cost / sweep_cost,
    )
    monkeypatch.setattr(
        type(plan),
        "slicing_plan",
        lambda *_args, **_kwargs: pytest.fail("unexpected unsliced search"),
    )
    token = training_cuts._last_cuts.set(None)
    try:
        assert automatic_training_cuts(plan, labels) == expected
    finally:
        training_cuts._last_cuts.reset(token)


def _brickwork(width: int, layers: int) -> tuple[fq.Circuit, list[torch.Tensor]]:
    circuit = fq.Circuit(width, device="cpu", dtype=torch.complex128)
    parameters = []
    for layer in range(layers):
        for wire in range(width):
            angle = torch.tensor(
                0.05 * (layer + 1) + 0.01 * wire,
                dtype=torch.float64,
                requires_grad=True,
            )
            parameters.append(angle)
            circuit.ry(wire, theta=angle)
        for wire in range(layer % 2, width - 1, 2):
            circuit.cx(wire, wire + 1)
    return circuit, parameters


@pytest.mark.parametrize("width", [64, 100])
def test_wide_brickwork_refines_the_existing_tree(width: int) -> None:
    circuit, _ = _brickwork(width, 10)
    plan = build_tensor_network_expectation(circuit, z=[0])
    labels = _default_sliced_labels(plan, slice_count=2, world_size=4)
    original = plan.slicing_plan(sliced_labels=labels)
    selected = automatic_training_cuts(plan, labels)
    assert not diagonal_sweep(plan)
    assert selected.n_slices == original.n_slices == 4
    assert len(selected.contraction_path) == len(plan.nodes) - 1 > 2048
    assert selected.peak_bytes <= 8 * 1024**2 < original.peak_bytes
    assert selected.total_estimated_cost * 10 < original.total_estimated_cost
    assert selected.baseline_estimated_cost == original.baseline_estimated_cost


def test_brickwork_recognition_and_projected_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cuts

    circuit, parameters = _brickwork(15, 10)
    plan = build_tensor_network_expectation(circuit, z=[6])
    assert training_cuts._brickwork_layers(plan)
    nodes = list(plan.nodes)
    nodes[30], nodes[31] = nodes[31], nodes[30]
    assert not training_cuts._brickwork_layers(replace(plan, nodes=tuple(nodes)))
    assert not training_cuts._brickwork_layers(replace(plan, nodes=plan.nodes[:-2]))
    labels = _default_sliced_labels(plan, slice_count=2, world_size=4)
    monkeypatch.setattr(training_cuts, "_GENERAL_NODE_LIMIT", 128)
    selected = training_cuts.select_training_cuts(
        plan, plan.slicing_plan(sliced_labels=labels)
    )
    assert selected.contraction_path
    actual = execute_sliced_tn_explicit_reverse(plan, selected, parameters)
    loss = circuit.expectation_ps(z=[6]).real.sum()
    gradients = torch.autograd.grad(loss, parameters)
    torch.testing.assert_close(actual.value.real.sum(), loss, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(
        actual.parameter_gradients, gradients, atol=1e-11, rtol=1e-11
    )


def test_wide_training_reuses_descriptors_but_rebinds_each_gate() -> None:
    from flagquantum.simulation.tensor_network.local import (
        ensure_local_tensor_network_plan,
    )
    from flagquantum.simulation.tensor_network.observables import _bind_expectation

    circuit, parameters = _brickwork(100, 10)
    ket = ensure_local_tensor_network_plan(circuit, training=True)
    count = len(ket.nodes)
    assert 1536 < count <= 2048
    first = _bind_expectation(ket, x=(), y=(), z=(0,), share_constants=True)
    with torch.no_grad():
        parameters[-1].add_(0.3)
    fresh = ensure_local_tensor_network_plan(circuit, training=True)
    second = _bind_expectation(fresh, x=(), y=(), z=(0,), share_constants=True)
    assert second.path[2 * count - 1] is first.path[2 * count - 1]
    gate = count - 50
    assert not torch.equal(first.nodes[gate].tensor, second.nodes[gate].tensor)
    assert second.nodes[gate].tensor is fresh.nodes[gate].tensor
    bra = second.nodes[count + gate].tensor
    torch.testing.assert_close(bra, fresh.nodes[gate].tensor.conj())
    (gradient,) = torch.autograd.grad(bra.real.sum(), parameters[-1])
    assert gradient.abs() > 0
    public = build_tensor_network_expectation(fresh, z=[0])
    assert second.path == public.path
    assert second.path[0] is not public.path[0]
