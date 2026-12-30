"""Scalar rotations may share arithmetic only in the training plan."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.gate_matrix import _parameter_batch_window, gate_matrix
from flagquantum.simulation.tensor_network import local
from flagquantum.simulation.tensor_network.models import TensorNetworkContractionPlan
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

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
        assert gate.call_count == 3 + 1 + 2
        assert sum(call.args[0].name == "cx" for call in gate.call_args_list) == 1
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


def test_cached_expectation_rebinds_current_operands_and_metadata() -> None:
    def build(angle: torch.Tensor) -> TensorNetworkContractionPlan:
        circuit = fq.Circuit(2, device="cpu", dtype=torch.complex128)
        circuit.rx(0, theta=angle).cx(0, 1)
        return local.ensure_local_tensor_network_plan(circuit, training=True)

    old = torch.tensor(0.12, dtype=torch.float64, requires_grad=True)
    new = torch.tensor(0.47, dtype=torch.float64, requires_grad=True)
    first = build_tensor_network_expectation(build(old), x=[0])
    ket = build(new)
    marker = {"current": True}
    ket = replace(ket, nodes=(replace(ket.nodes[0], metadata=marker), *ket.nodes[1:]))
    actual = build_tensor_network_expectation(ket, z=[1])
    expected = build_tensor_network_expectation(replace(ket, program_cache=None), z=[1])
    assert first.path[0] is actual.path[0]
    assert actual.path == expected.path
    assert actual.nodes[0].metadata is actual.nodes[len(ket.nodes)].metadata is marker
    for a, b in zip(actual.nodes, expected.nodes, strict=True):
        assert a.labels == b.labels and a.name == b.name
        torch.testing.assert_close(a.tensor, b.tensor)
    previous, current = torch.autograd.grad(
        actual.contract().real.sum(), (old, new), allow_unused=True
    )
    assert previous is None
    torch.testing.assert_close(current, -new.sin())


def test_expectation_layout_changes_with_wiring_and_batch() -> None:
    for size, target in ((1, 1), (1, 2), (2, 2)):
        circuit = fq.Circuit(3, bsz=size, device="cpu")
        circuit.cx(0, target)
        plan = local.ensure_local_tensor_network_plan(circuit, training=True)
        cached = build_tensor_network_expectation(plan, y=[target])
        eager = build_tensor_network_expectation(
            replace(plan, program_cache=None), y=[target]
        )
        assert cached.path == eager.path
        assert cached.output_labels == eager.output_labels
        torch.testing.assert_close(cached.contract(), eager.contract())


def test_training_binds_fresh_operands_to_compiled_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit = fq.Circuit(4, device="cpu", dtype=torch.complex128)
    angle = torch.tensor(0.21, dtype=torch.float64, requires_grad=True)
    for i in range(4):
        circuit.ry(i, theta=angle)
        circuit.cx(i, (i + 1) % 4)
    first = local.ensure_local_tensor_network_plan(circuit, training=True)
    with torch.no_grad():
        angle.add_(0.5)
    expected = local.ensure_local_tensor_network_plan(circuit)
    monkeypatch.setattr(local, "_layout_complex_bmm_declared_for", lambda **_: True)
    actual = local.ensure_local_tensor_network_plan(circuit, training=True)
    assert actual.path is first.path
    assert actual.output_labels == expected.output_labels
    assert not torch.equal(actual.nodes[4].tensor, first.nodes[4].tensor)
    for a, b in zip(actual.nodes, expected.nodes, strict=True):
        assert (a.name, a.labels, a.metadata) == (b.name, b.labels, b.metadata)
        torch.testing.assert_close(a.tensor, b.tensor)
    fixed = actual.nodes[5::2]
    assert len(fixed) == 4 and all(node.tensor is fixed[0].tensor for node in fixed)
    assert fixed[0].tensor is not first.nodes[5].tensor

    def gradient(plan: TensorNetworkContractionPlan) -> torch.Tensor:
        loss = torch.stack([n.tensor.real.sum() for n in plan.nodes]).sum()
        return torch.autograd.grad(loss, angle)[0]

    torch.testing.assert_close(gradient(actual), gradient(expected))


def test_private_training_observables_share_only_within_one_binding() -> None:
    from flagquantum.simulation.tensor_network.observables import _bind_expectation

    circuit = fq.Circuit(5, device="cpu", dtype=torch.complex128)
    theta = torch.tensor(0.21, dtype=torch.float64, requires_grad=True)
    circuit.rx(0, theta=theta).cx(0, 1).cx(1, 2)
    previous = None
    for _ in range(2):
        ket = local.ensure_local_tensor_network_plan(circuit, training=True)
        public = build_tensor_network_expectation(ket, y=[0], x=[1, 2])
        private = _bind_expectation(ket, x=[1, 2], y=[0], z=(), share_constants=True)
        assert public.path == private.path
        assert public.nodes[-1].tensor is not public.nodes[-2].tensor
        assert private.nodes[-1].tensor is private.nodes[-2].tensor
        assert private.nodes[-3].tensor is private.nodes[-4].tensor
        assert private.nodes[-5].tensor is not private.nodes[-4].tensor
        bra = private.nodes[len(ket.nodes) : 2 * len(ket.nodes)]
        assert bra[-1].tensor is bra[-2].tensor
        if previous is not None:
            assert previous.nodes[-1].tensor is not private.nodes[-1].tensor
        for a, b in zip(public.nodes, private.nodes, strict=True):
            torch.testing.assert_close(a.tensor, b.tensor)
        expected = public.contract().real.sum()
        actual = private.contract().real.sum()
        torch.testing.assert_close(actual, expected)
        gradient = torch.autograd.grad(actual, theta, retain_graph=True)[0]
        torch.testing.assert_close(gradient, torch.autograd.grad(expected, theta)[0])
        torch.testing.assert_close(gradient, -theta.cos())
        previous = private
        with torch.no_grad():
            theta.add_(0.5)


def test_training_reuses_topology_without_a_fused_pair_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(local, "_layout_complex_bmm_declared_for", lambda **_: False)
    theta = torch.tensor(0.29, dtype=torch.float64, requires_grad=True)
    circuit = fq.Circuit(2, device="cpu", dtype=torch.complex128)
    circuit.ry(0, theta=theta).cx(0, 1)
    first = local.ensure_local_tensor_network_plan(circuit, training=True)
    with torch.no_grad():
        theta.add_(0.3)
    rebound = local.ensure_local_tensor_network_plan(circuit, training=True)
    assert rebound.path is first.path
    assert rebound.nodes[2].tensor is not first.nodes[2].tensor
    assert local.ensure_local_tensor_network_plan(circuit).path is not first.path
    value = build_tensor_network_expectation(rebound, z=[1]).contract().real.sum()
    torch.testing.assert_close(value, theta.cos())
    torch.testing.assert_close(torch.autograd.grad(value, theta)[0], -theta.sin())

    circuit.x(1)
    changed = local.ensure_local_tensor_network_plan(circuit, training=True)
    assert len(changed.nodes) == len(first.nodes) + 1
    value = build_tensor_network_expectation(changed, z=[1]).contract().real.sum()
    torch.testing.assert_close(value, -theta.cos())
    torch.testing.assert_close(torch.autograd.grad(value, theta)[0], theta.sin())


def test_training_rebuilds_when_the_cached_batch_axis_differs() -> None:
    from flagquantum.simulation.tensor_network.models import CompiledTNProgram

    circuit = fq.Circuit(2, device="cpu", dtype=torch.complex128)
    circuit.cx(0, 1)
    expected = local.ensure_local_tensor_network_plan(circuit, training=True)
    key = ("tensor_network", 1)
    program = circuit._backend_programs[key]
    assert isinstance(program, CompiledTNProgram)
    last = program.path[-1]
    stale = replace(last, shape=(1, *last.shape), labels=(0, *last.labels))
    cached = replace(program, path=(*program.path[:-1], stale))
    circuit._backend_programs[key] = cached
    fresh = local.ensure_local_tensor_network_plan(circuit, training=True)
    assert fresh.path == expected.path
    assert circuit._backend_programs[key] is cached


def test_wide_training_prefix_rebinds_fresh_differentiable_views() -> None:
    from flagquantum.simulation.tensor_network.observables import _bind_expectation

    circuit = fq.Circuit(4, device="cpu", dtype=torch.complex128)
    theta = torch.tensor(0.31, dtype=torch.float64, requires_grad=True)
    circuit.rx(0, theta=theta)
    for _ in range(1024):
        circuit.cx(0, 1)
    previous = None
    for _ in range(2):
        ket = local.ensure_local_tensor_network_plan(circuit, training=True)
        private = _bind_expectation(ket, x=(), y=(), z=[0], share_constants=True)
        public = build_tensor_network_expectation(ket, z=[0])
        assert private.path == public.path
        bra = private.nodes[len(ket.nodes) + 4].tensor
        torch.testing.assert_close(bra, ket.nodes[4].tensor.conj())
        if previous is not None:
            assert private.path[4] is previous.path[4]
            assert not torch.equal(bra, previous.nodes[len(ket.nodes) + 4].tensor)
        gradient = torch.autograd.grad(bra.imag.sum(), theta)[0]
        torch.testing.assert_close(gradient, (theta / 2).cos())
        previous = private
        with torch.no_grad():
            theta.add_(0.2)
