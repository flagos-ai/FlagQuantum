"""CPU correctness of replicated outputs with disjoint planned slices."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network.execution import (
    run_distributed_tensor_network,
)
from flagquantum.simulation.tensor_network.local import build_local_tensor_network


def _check_execution(
    rank: int, rendezvous: str | None = None, *, use_default: bool = False
) -> None:
    theta = torch.tensor(0.37, requires_grad=True)
    phi = torch.tensor(-0.41, requires_grad=True)
    circuit = fq.Circuit(3)
    circuit.ry(0, theta=theta).cx(0, 1).rz(2, theta=phi).h(2).cx(1, 2)
    plan = build_local_tensor_network(circuit)
    if use_default:
        slicing = plan.cotengra_slicing_plan(target_peak_elements=256, target_slices=2)
        assert slicing.contraction_path_source == "native:planning"
    else:
        slicing = plan.cotengra_slicing_plan(
            target_peak_elements=256,
            target_slices=2,
            methods="optimal",
            planner_backend="native",
        )
    expected = plan.contract(strategy="einsum").reshape(1, -1)
    torch.testing.assert_close(
        plan.contract_slicing_plan(slicing).reshape(1, -1), expected
    )
    options = dict(world_size=2, local_world_size=2, distributed_profile="development")
    if rendezvous is None:
        options.update(torch_backend="local_tensor")
    else:
        options.update(
            distributed_executor="torch",
            backend="gloo",
            rank=rank,
            init_method=rendezvous,
            device="cpu",
        )
    result = run_distributed_tensor_network(circuit, slicing_plan=slicing, **options)
    actual = result.state()
    assert {task.owner_rank for task in result.tasks} == {0, 1}
    assert len({task.assignments for task in result.tasks}) == slicing.n_slices
    torch.testing.assert_close(actual, expected)
    weights = torch.arange(1, 9)
    for value in (actual, expected):
        assert value.requires_grad
    gradients = [
        torch.autograd.grad(((x.real + x.imag) * weights).sum(), (theta, phi))
        for x in (actual, expected)
    ]
    torch.testing.assert_close(*gradients)
    if rendezvous is not None:
        assert dist.get_world_size() == 2
        inconsistent = replace(slicing, per_slice_cost=slicing.per_slice_cost + rank)
        with pytest.raises(ValueError, match="identical"):
            run_distributed_tensor_network(
                circuit, slicing_plan=inconsistent, **options
            )
    else:
        single = run_distributed_tensor_network(
            circuit, slicing_plan=slicing, world_size=1
        )
        torch.testing.assert_close(single.state(), expected)
        with pytest.raises(ValueError, match="memory budget"):
            run_distributed_tensor_network(
                circuit, slicing_plan=replace(slicing, target_peak_size=1)
            )
        with pytest.raises(ValueError, match="owns"):
            run_distributed_tensor_network(
                circuit, slicing_plan=slicing, sliced_labels=()
            )
        with pytest.raises(ValueError, match="one slice"):
            run_distributed_tensor_network(
                circuit, slicing_plan=slicing, **{**options, "world_size": 4}
            )


def _worker(rank: int, rendezvous: str, use_default: bool) -> None:
    try:
        _check_execution(rank, rendezvous, use_default=use_default)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.integration
def test_local_slice_ownership() -> None:
    _check_execution(0)


@pytest.mark.distributed_cpu
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
@pytest.mark.parametrize("use_default", [False, True], ids=["optimal", "default"])
def test_two_rank_planned_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_default: bool
) -> None:
    monkeypatch.delenv("FLAGQUANTUM_TN_PLANNER_BACKEND", raising=False)
    torch.multiprocessing.spawn(
        _worker, args=((tmp_path / "group").as_uri(), use_default), nprocs=2, join=True
    )
