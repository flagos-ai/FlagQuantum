"""Compare circuit contractions with independent statevector execution."""

import pytest
import torch

from benchmarks.runners.tn.circuit_path_execution import _execute, _select, _workload

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "name,amplitude", [("qaoa", False), ("qaoa", True), ("butterfly", False)]
)
@pytest.mark.parametrize("method", ["quality_greedy", "cotengra"])
def test_circuit_contraction(name: str, amplitude: bool, method: str) -> None:
    if method == "cotengra" and pytest.importorskip("cotengra").__version__ != "0.8.3":
        pytest.skip("requires pinned cotengra")
    plan, expected = _workload(name, amplitude, torch.device("cpu"))
    result = _select(plan, method)
    assert len(result.steps) == len(plan.nodes) - 1
    assert expected.numel() == (1 if amplitude else 65536)
    torch.testing.assert_close(_execute(plan, result), expected, atol=2e-6, rtol=2e-5)


def test_vqe_energy_and_gradient_match_statevector() -> None:
    from benchmarks.runners.tn.vqe_graph_training import (
        _bind,
        _circuit,
        _energy,
        _ising,
        _reference,
    )
    from flagquantum.simulation.tensor_network.local import build_local_tensor_network
    from flagquantum.simulation.tensor_network.stages import execute_pair_steps

    theta = torch.linspace(-0.8, 1.1, 20, requires_grad=True)
    plan = build_local_tensor_network(
        _circuit(torch.zeros_like(theta)), device=theta.device, dtype=torch.complex64
    )
    state = execute_pair_steps(
        _bind(plan.nodes, theta), plan.output_labels, plan.quality_greedy_path()
    )
    loss = _energy(state, _ising(10, theta.device))
    expected, grad = _reference(theta)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, theta)[0], grad)
