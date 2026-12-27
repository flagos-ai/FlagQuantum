"""Scalar rotations may share arithmetic only in the training plan."""

from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.gate_matrix import _parameter_batch_window, gate_matrix
from flagquantum.simulation.tensor_network import local

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_training_rotation_groups_preserve_inputs_and_shared_gradient(
    dtype: torch.dtype,
) -> None:
    real = torch.float64 if dtype == torch.complex128 else torch.float32
    circuit = fq.Circuit(4, device="cpu", dtype=dtype)
    params = [torch.nn.Parameter(torch.tensor(i / 13, dtype=real)) for i in range(5)]
    for i in range(4):
        circuit.rx(i, theta=params[i])
        circuit.ry(i, theta=params[i + 1])
        circuit.rz(i, theta=params[0])
        circuit.cx(i, (i + 1) % 4)
    circuit.ry(1, theta=0.7)
    circuit.rx(0, theta=torch.tensor([0.4], dtype=real, requires_grad=True))
    for _ in range(2):
        eager = local.ensure_local_tensor_network_plan(circuit)
        with patch.object(local, "gate_matrix", wraps=gate_matrix) as gate:
            grouped = local.ensure_local_tensor_network_plan(circuit, training=True)
        assert [call.kwargs["bsz"] for call in gate.call_args_list].count(4) == 3
        assert gate.call_count == 3 + 4 + 2
        assert grouped.path == eager.path
        assert grouped.output_labels == eager.output_labels
        for old, new in zip(eager.nodes, grouped.nodes, strict=True):
            assert old.labels == new.labels and old.name == new.name
            assert old.tensor.requires_grad == new.tensor.requires_grad
            torch.testing.assert_close(old.tensor, new.tensor)
        lhs = tuple(n.tensor for n in eager.nodes if n.tensor.requires_grad)
        rhs = tuple(n.tensor for n in grouped.nodes if n.tensor.requires_grad)
        seeds = tuple(
            torch.arange(1, 5, dtype=real).reshape_as(x) * complex(i + 1, 0.2 * i)
            for i, x in enumerate(lhs)
        )
        torch.testing.assert_close(
            torch.autograd.grad(lhs, params, seeds),
            torch.autograd.grad(rhs, params, seeds),
        )
        with torch.no_grad():
            params[0].add_(0.37)


def test_training_rotation_groups_do_not_consume_circuit_batch_windows() -> None:
    circuit = fq.Circuit(4, device="cpu")
    theta = torch.tensor(0.5, requires_grad=True)
    for i in range(4):
        circuit.ry(i, theta=theta)
    with _parameter_batch_window(1, 2, 4):
        expected = local.ensure_local_tensor_network_plan(circuit)
        actual = local.ensure_local_tensor_network_plan(circuit, training=True)
    for old, new in zip(expected.nodes, actual.nodes, strict=True):
        torch.testing.assert_close(old.tensor, new.tensor)
