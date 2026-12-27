"""Automatic training cuts preserve the sliced expectation and its pullback."""

from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network import training
from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
    _sliced_tn_dag,
    execute_sliced_tn_explicit_reverse,
)
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    select_training_cuts,
)
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


def _ring() -> tuple[fq.Circuit, list[torch.Tensor]]:
    circuit = fq.Circuit(10, device="cpu", dtype=torch.complex128)
    parameters = []
    for layer in range(5):
        for wire in range(10):
            angle = torch.tensor(
                0.05 * (layer + 1) + 0.01 * wire,
                dtype=torch.float64,
                requires_grad=True,
            )
            parameters.append(angle)
            circuit.ry(wire, theta=angle)
        for wire in range(10):
            circuit.cx(wire, (wire + 1) % 10)
    return circuit, parameters


def test_projected_cuts_reduce_work_and_preserve_all_gradients() -> None:
    circuit, parameters = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    original = plan.slicing_plan(sliced_labels=(11, 12))
    chosen = select_training_cuts(plan, original)
    assert chosen == select_training_cuts(plan, original)
    assert chosen.n_slices == original.n_slices == 4
    assert chosen.slice_shape == original.slice_shape
    assert chosen.peak_bytes < original.peak_bytes
    assert chosen.total_estimated_cost < original.total_estimated_cost
    assert chosen.total_estimated_cost == 4 * sum(
        step.estimated_cost for step in chosen.contraction_path
    )
    assert chosen.peak_size == max(
        step.intermediate_size for step in chosen.contraction_path
    )
    assert _sliced_tn_dag(plan, chosen, None).objective == "quality_multistart"
    for node in plan.nodes:
        if sum(d > 1 for d in node.tensor.shape) < 2:
            assert set(chosen.sliced_labels).isdisjoint(node.labels)
    reference = plan.contract(strategy="quality_sliced", sliced_labels=(11, 12))
    gradients = torch.autograd.grad(reference.real.sum(), parameters, retain_graph=True)
    result = execute_sliced_tn_explicit_reverse(plan, chosen, parameters)
    torch.testing.assert_close(result.value.real, reference.real)
    torch.testing.assert_close(result.parameter_gradients, gradients)


def test_training_cut_fallbacks() -> None:
    circuit, _ = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    original = plan.slicing_plan(sliced_labels=(11, 12))
    for fallback in (
        replace(original, peak_size=16),
        replace(original, per_slice_cost=1),
        replace(original, slice_shape=(2, 3)),
        replace(original, canonicalize_unit_extent_labels=True),
        replace(original, budget_satisfied=False),
    ):
        assert select_training_cuts(plan, fallback) is fallback
    assert select_training_cuts(replace(plan, bsz=2), original) is original


@pytest.mark.parametrize(
    "option",
    [
        "sliced_labels",
        "checkpoint_directory",
        "checkpoint_budget_bytes",
        "slice_batch_size",
    ],
)
def test_explicit_controls_keep_original_cuts(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    circuit, params = _ring()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(training, "_resolve_process_group", lambda group: group)
    monkeypatch.setattr(
        training,
        "select_training_cuts",
        lambda *_: pytest.fail("unexpected replanning"),
    )

    class StopPlanningError(Exception):
        pass

    def stop(*args: object, **kwargs: object) -> None:
        raise StopPlanningError

    monkeypatch.setattr(training, "plan_distributed_tn_slice_tasks", stop)
    with pytest.raises(StopPlanningError):
        training.train_distributed_tensor_network(
            circuit,
            params,
            steps=1,
            observable={0: "z"},
            sliced_labels=(11, 12) if option == "sliced_labels" else None,
            checkpoint_directory="unused" if option == "checkpoint_directory" else None,
            checkpoint_budget_bytes=(
                1000 if option == "checkpoint_budget_bytes" else None
            ),
            slice_batch_size=2 if option == "slice_batch_size" else 1,
        )
