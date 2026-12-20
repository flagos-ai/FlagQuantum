"""Check fixed graph bindings and refusal paths without a GPU."""

from dataclasses import replace

import pytest
import torch

from flagquantum.runtime.executors.tensor_network.graph_replay import (
    _Layout,
    capture_pair_steps,
)
from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.stages import execute_pair_steps

pytestmark = pytest.mark.unit


def _inputs() -> tuple[TensorNetworkNode, TensorNetworkNode]:
    return (
        TensorNetworkNode(
            torch.randn(2, 3, dtype=torch.complex64).T.conj(), (9, 1), "a"
        ),
        TensorNetworkNode(torch.randn(2, 4, dtype=torch.complex64), (1, 5), "b"),
    )


def test_packed_snapshot_preserves_values_and_axis_order() -> None:
    from flagquantum.simulation.tensor_network.path_search import _contract_nodes_greedy

    nodes = _inputs()
    _, steps = _contract_nodes_greedy(nodes, (5, 9), dry_run=True)
    layout = _Layout.from_nodes(nodes)
    snapshot = layout.pack(nodes)
    expected = (nodes[0].tensor @ nodes[1].tensor).T
    nodes[1].tensor.zero_()
    actual = execute_pair_steps(layout.bind(snapshot), (5, 9), steps)
    torch.testing.assert_close(actual, expected)
    assert not torch.equal(snapshot, layout.pack(nodes))


def test_capture_refuses_cpu_and_binding_rejects_invalid_inputs() -> None:
    a, b = _inputs()
    layout = _Layout.from_nodes((a, b))
    with pytest.raises(ValueError, match="CUDA"):
        capture_pair_steps((a, b), (9, 5), ())
    with pytest.raises(ValueError, match="at least two"):
        _Layout.from_nodes((a,))
    for changed in (
        (b, a),
        (replace(a, name="changed"), b),
        (replace(a, labels=(9, 2)), b),
        (replace(a, tensor=a.tensor.T), b),
        (replace(a, tensor=a.tensor.to(torch.complex128)), b),
        (replace(a, tensor=a.tensor.detach().requires_grad_()), b),
    ):
        with pytest.raises(ValueError):
            layout.pack(changed)


def test_packed_vjp_matches_complex_matrix_product() -> None:
    from flagquantum.runtime.executors.tensor_network.graph_replay import (
        _pair_vjp,
        capture_training_pair_steps,
    )
    from flagquantum.simulation.tensor_network.path_search import _contract_nodes_greedy

    nodes = _inputs()
    _, steps = _contract_nodes_greedy(nodes, (5, 9), dry_run=True)
    layout = _Layout.from_nodes(nodes)
    packed = layout.pack(nodes).requires_grad_()
    a, b = layout.bind(packed)
    expected = (a.tensor @ b.tensor).T
    seed = torch.randn_like(expected)
    payload = torch.cat((packed.detach(), seed.flatten()))
    actual = _pair_vjp(layout, payload, expected.shape, (5, 9), steps)
    torch.testing.assert_close(actual, torch.autograd.grad(expected, packed, seed)[0])
    with pytest.raises(ValueError, match="CUDA"):
        capture_training_pair_steps((a, b), (5, 9), steps)
