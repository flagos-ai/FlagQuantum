from __future__ import annotations

import json
import os
from types import MappingProxyType
from unittest.mock import patch

import torch
import torch.distributed as dist

import flagquantum as fq
import flagquantum.runtime.executors.mps.records as fqxm
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term
from flagquantum.runtime.executors.mps import (
    reverse_observables,
    state,
    training_engine,
)
from flagquantum.runtime.executors.mps.reverse import (
    execute_torch_distributed_mps_reverse,
)
from flagquantum.runtime.executors.mps.reverse_observables import (
    mps_expectation_and_adjoints,
    mps_heisenberg_energy_and_adjoints,
)
from flagquantum.runtime.executors.mps.state import (
    RankOwnedMPSState,
    initial_mps_ownership,
)
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.observables import mps_heisenberg_local_scan


def _check_asymmetric_scan(device: torch.device) -> None:
    """Compare every local VJP with one serial sweep on a small test chain."""
    rank, world = dist.get_rank(), dist.get_world_size()
    bonds = (1, 2, 3, 5, 4, 6, 3, 2, 1)
    n = len(bonds) - 1
    ownership = initial_mps_ownership(n, world)
    generator = torch.Generator().manual_seed(927)
    tensors = tuple(
        (
            torch.randn(
                2,
                bonds[i],
                2,
                bonds[i + 1],
                dtype=torch.complex128,
                generator=generator,
            )
            / (2 * bonds[i]) ** 0.5
        )
        .to(device)
        .requires_grad_()
        for i in range(n)
    )
    coefficients = tuple(
        torch.randn(size, dtype=torch.float64, generator=generator).to(device)
        for size in (n, n - 1, n - 1, n - 1)
    )
    identity = tensors[0].new_ones((2, 1, 1))
    inputs = (identity,) + tuple(torch.zeros_like(identity) for _ in range(4))
    serial = mps_heisenberg_local_scan(inputs, tensors, range(n), coefficients)
    expected = serial[-1].real.mean()
    expected_grads = torch.autograd.grad(expected, tensors)
    state = RankOwnedMPSState(
        n_qubits=n,
        bsz=2,
        rank=rank,
        world_size=world,
        config=MPSConfig(),
        local_tensors={i: tensors[i].detach() for i in reversed(ownership[rank])},
        ownership=ownership,
    )
    value, adjoints = mps_heisenberg_energy_and_adjoints(state, coefficients)
    torch.testing.assert_close(value, expected.detach(), rtol=1e-10, atol=1e-11)
    assert set(adjoints) == set(ownership[rank])
    for wire, gradient in adjoints.items():
        torch.testing.assert_close(
            gradient, expected_grads[wire], rtol=1e-10, atol=1e-11
        )

    # Compare the reduced scan at an asymmetric cut, including a batch mean.
    field_terms = (coefficients[0],) + tuple(
        torch.zeros_like(c) for c in coefficients[1:]
    )
    expected_field = mps_heisenberg_local_scan(inputs, tensors, range(n), field_terms)[
        -1
    ].real.mean()
    field_grads = torch.autograd.grad(expected_field, tensors)
    # Exercise both schedules on Gloo as well as accelerator runners.
    for direct in (False, True):
        with (
            patch.object(
                reverse_observables, "_use_direct_field_pullback", return_value=direct
            ),
            patch.object(
                reverse_observables,
                "send_static_reverse_tensor",
                wraps=reverse_observables.send_static_reverse_tensor,
            ) as send,
        ):
            field_value, field_adjoints = mps_heisenberg_energy_and_adjoints(
                state, field_terms, fields_only=True
            )
        center = reverse_observables._center_rank(state)
        outer = rank - 1 if rank <= center else rank + 1
        returned = [
            c.kwargs["destination"]
            for c in send.call_args_list
            if c.kwargs["sequence"] >= 2_800_000
        ]
        expected_returns = [center + 1] if rank == center and world > 1 else []
        if 0 <= outer < world:
            expected_returns.append(outer)
        assert returned == expected_returns
        torch.testing.assert_close(
            field_value, expected_field.detach(), rtol=1e-10, atol=1e-11
        )
        for site in ownership[rank]:
            torch.testing.assert_close(
                field_adjoints[site], field_grads[site], rtol=1e-10, atol=1e-11
            )

    # Local requests retain every exchange. With shared requests, only
    # paths from the join to a selected site need channel gradients.
    for shared, selected in (
        (False, set()),
        (False, {0, 6, 7}),
        (False, {ownership[rank][0]}),
        (True, set()),
        (True, {1}),
        (True, {6}),
        (True, {3, 4}),
        (True, {0, 7}),
    ):
        for fields, direct in ((False, False), (True, False), (True, True)):
            with (
                patch.object(
                    reverse_observables,
                    "_use_direct_field_pullback",
                    return_value=direct,
                ),
                patch.object(
                    reverse_observables,
                    "send_static_reverse_tensor",
                    wraps=reverse_observables.send_static_reverse_tensor,
                ) as send,
            ):
                energy, subset = mps_heisenberg_energy_and_adjoints(
                    state,
                    field_terms if fields else coefficients,
                    fields_only=fields,
                    adjoint_qubits=selected,
                    _shared_requests=shared,
                )
            returned = [
                c.kwargs["destination"]
                for c in send.call_args_list
                if c.kwargs["sequence"] >= 2_800_000
            ]
            destinations = []
            for remote, sites in enumerate(ownership):
                if shared and selected.isdisjoint(sites):
                    continue
                if rank == center and remote > center:
                    destinations.append(center + 1)
                if (remote < rank <= center) or (remote > rank > center):
                    destinations.append(outer)
            assert sorted(returned) == sorted(set(destinations))
            reference = expected_field if fields else expected
            derivatives = field_grads if fields else expected_grads
            torch.testing.assert_close(
                energy, reference.detach(), rtol=1e-10, atol=1e-11
            )
            assert set(subset) == selected.intersection(ownership[rank])
            for q, grad in subset.items():
                torch.testing.assert_close(grad, derivatives[q], rtol=1e-10, atol=1e-11)

    # A dense reference makes the Pauli test independent of both scan orders.
    psi = tensors[0].flatten(1, 2)
    for site in tensors[1:]:
        psi = torch.bmm(psi, site.flatten(2)).reshape(2, -1, site.shape[-1])
    psi = psi.squeeze(-1)
    matrices = {
        "i": psi.new_tensor([[1, 0], [0, 1]]),
        "x": psi.new_tensor([[0, 1], [1, 0]]),
        "y": psi.new_tensor([[0, -1j], [1j, 0]]),
        "z": psi.new_tensor([[1, 0], [0, -1]]),
    }
    observable = {0: "x", 3: "y", 7: "z"}
    operator = psi.new_ones(1, 1)
    for i in range(n):
        operator = torch.kron(operator, matrices[observable.get(i, "i")])
    means = (psi.conj() * (psi @ operator.T)).sum(1).real
    requested = (0, 2, 3, 7)
    for target in (None, 0.15, means.new_tensor([-0.1, 0.27])):
        loss = means.mean() if target is None else (means - target).square().mean()
        grads = torch.autograd.grad(loss, tensors, retain_graph=True)
        value, adjoints = mps_expectation_and_adjoints(
            state, observable, target, adjoint_qubits=requested
        )
        torch.testing.assert_close(value, loss.detach(), rtol=1e-10, atol=1e-11)
        assert set(adjoints) == set(requested).intersection(ownership[rank])
        for wire, gradient in adjoints.items():
            torch.testing.assert_close(gradient, grads[wire], rtol=1e-10, atol=1e-11)


def _circuit(theta: torch.Tensor) -> fq.Circuit:
    circuit = fq.Circuit(4, device=theta.device)
    for wire in range(4):
        circuit.ry(wire, theta)
    for wire in range(3):
        circuit.rxx(wire, wire + 1, theta=0.5 * theta)
    return circuit


def _statevector_circuit(theta: torch.Tensor) -> fq.Circuit:
    circuit = fq.Circuit(4, device=theta.device)
    circuit.x(1).x(3)
    for wire in range(4):
        circuit.ry(wire, theta)
    for wire in range(3):
        circuit.rxx(wire, wire + 1, theta=0.5 * theta)
    return circuit


def _initial(device: torch.device) -> dict[int, torch.Tensor]:
    rank, world = dist.get_rank(), dist.get_world_size()
    first, last = rank * 4 // world, (rank + 1) * 4 // world
    tensors = {}
    for wire in range(first, last):
        tensor = torch.zeros(1, 1, 2, 1, dtype=torch.complex64, device=device)
        tensor[0, 0, wire % 2, 0] = 1
        tensors[wire] = tensor
    return tensors


def _terms():
    values = []
    for left in range(3):
        values.extend(
            (
                ({left: "x", left + 1: "x"}, 0.7),
                ({left: "y", left + 1: "y"}, -0.4),
                ({left: "z", left + 1: "z"}, 1.2),
            )
        )
    values.extend(({wire: "z"}, 0.13 * (wire + 1)) for wire in range(4))
    return tuple(values)


def _check_near_product_rotations(device: torch.device) -> None:
    """Check a nearly rank-deficient rotation circuit against dense autograd."""
    n = 8
    theta = torch.tensor(
        4.45e-5, device=device, dtype=torch.float64, requires_grad=True
    )
    phi = torch.tensor(7.49e-5, device=device, dtype=torch.float64, requires_grad=True)
    circuit = fq.Circuit(n, device=device, dtype=torch.complex128)
    for layer in range(4):
        start = layer % 2
        for site in range(n):
            circuit.ry(site, theta if site % 2 == start else phi)
        for site in range(start, n - 1, 2):
            circuit.rxx(site, site + 1, phi if start == 0 else theta)
        for site in range(1 - start, n - 1, 2):
            circuit.rzz(site, site + 1, theta if start == 0 else phi)
    terms = [({site: "z"}, -1 / n) for site in range(n)]
    reference = (
        Hamiltonian([pauli_term(c, op) for op, c in terms]).expectation(circuit).sum()
    )
    expected = torch.autograd.grad(reference, (theta, phi))
    result = execute_torch_distributed_mps_reverse(
        circuit, hamiltonian_terms=terms, device=device, dtype=torch.complex128
    )
    assert result.dirty_bonds
    assert result.planned_canonicalization_bonds == ()
    assert result.discarded_weight == 0
    result.backward()
    torch.testing.assert_close(result.value, reference, rtol=1e-10, atol=1e-11)
    for actual, target in zip((theta.grad, phi.grad), expected, strict=True):
        torch.testing.assert_close(actual, target, rtol=1e-9, atol=1e-11)
    full = execute_torch_distributed_mps_reverse(
        circuit,
        hamiltonian_terms=terms,
        device=device,
        dtype=torch.complex128,
        canonicalization_policy="full",
    )
    assert full.planned_canonicalization_bonds == tuple(range(n - 1))
    if dist.get_world_size() > 1:
        try:
            execute_torch_distributed_mps_reverse(
                circuit,
                hamiltonian_terms=terms if dist.get_rank() == 0 else None,
                device=device,
                dtype=torch.complex128,
            )
        except fqxm.MPSReverseContractError as error:
            assert "tape mismatch in Hamiltonian scan" in str(error)
        else:
            raise AssertionError("ranks disagreed on the final QR sweep")


def main() -> None:
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = (
        torch.device("cuda", local_rank) if backend == "nccl" else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(backend)
    _check_asymmetric_scan(device)
    # Two-site gates change the working layout. Each training step must
    # start with the original shapes, even after a split across a rank cut.
    cached = None

    for dynamic in (False, True):
        initial = _initial(device)
        supplied = (
            MappingProxyType(initial) if dynamic and dist.get_rank() == 0 else initial
        )
        angle = torch.tensor(0.17, device=device, requires_grad=True)
        with patch.object(
            state,
            "_reconcile_initial_mps_shapes",
            wraps=state._reconcile_initial_mps_shapes,
        ) as reconcile:
            trained = training_engine.train_distributed_mps(
                _circuit(angle),
                steps=2,
                hamiltonian_terms=_terms(),
                device=device,
                initial_mps_tensors=supplied,
                max_bond=8,
                record_parameter_gradients=True,
            )
        assert reconcile.call_count == (
            2 if dynamic or dist.get_world_size() == 1 else 0
        )
        audit = (
            trained.checkpoint_contract_fingerprint,
            [
                (step.loss, step.parameter_gradients, step.parameter_values)
                for step in trained.steps
            ],
            angle.item(),
        )
        if dynamic:
            assert audit == cached
        else:
            cached = audit
    _check_near_product_rotations(device)
    # Only the last site's gate consumes an adjoint. A Z on the
    # opposite end also tests the identity channel across idle ranks.
    for extra_term in ([], [({2: "z", 3: "z"}, 0.5)]):
        angle = torch.tensor(0.31, device=device, requires_grad=True)
        sparse = fq.Circuit(8, device=device)
        sparse.ry(7, angle)
        result = execute_torch_distributed_mps_reverse(
            sparse,
            hamiltonian_terms=[({0: "z"}, 0.25), ({7: "z"}, 1.0), *extra_term],
            device=device,
        )
        result.backward()
        torch.testing.assert_close(
            result.value, angle.cos() + (0.75 if extra_term else 0.25)
        )
        torch.testing.assert_close(angle.grad, -angle.sin())
        if dist.get_rank() != dist.get_world_size() - 1:
            assert result.adjoint_tensor_bytes == 0
    # The internal Z-field tag must not disable pruning. A caller's
    # explicit identity override still requires a full return sweep.
    for override in (None, "custom"):
        circuit = fq.Circuit(8, device=device)
        circuit.ry(0, torch.tensor(0.27, device=device, requires_grad=True))
        with patch.object(
            reverse_observables,
            "send_static_reverse_tensor",
            wraps=reverse_observables.send_static_reverse_tensor,
        ) as send:
            execute_torch_distributed_mps_reverse(
                circuit,
                hamiltonian_terms=[({0: "z"}, 1.0)],
                device=device,
                tape_identity_override=override,
            )
        rightward = [
            c.kwargs["destination"]
            for c in send.call_args_list
            if c.kwargs["sequence"] >= 2_800_000
            and c.kwargs["destination"] > dist.get_rank()
        ]
        if override is None:
            assert not rightward
        elif dist.get_rank() == dist.get_world_size() - 2:
            assert rightward == [dist.get_world_size() - 1]
    theta = torch.tensor(0.17, device=device, requires_grad=True)
    fused = execute_torch_distributed_mps_reverse(
        _circuit(theta),
        hamiltonian_terms=_terms(),
        device=device,
        max_bond=8,
        initial_mps_tensors=_initial(device),
    )
    assert fused.objective_execution == "heisenberg_mpo_five_channel_scan"
    fused_value = fused.value.detach()
    fused.backward()
    fused_gradient = theta.grad.detach().clone()

    # A structurally present coupling must retain the full path even at zero.
    terms = [({0: "z"}, 0.25), ({0: "Z"}, -0.125), ({3: "z"}, -0.5)]
    field_results = []
    for extra in ([], [({0: "x", 1: "x"}, 0.0)]):
        angle = theta.detach().clone().requires_grad_()
        field = execute_torch_distributed_mps_reverse(
            _circuit(angle),
            hamiltonian_terms=terms + extra,
            device=device,
            max_bond=8,
            initial_mps_tensors=_initial(device),
        )
        assert field.objective_execution == (
            "heisenberg_mpo_five_channel_scan" if extra else "z_field_two_channel_scan"
        )
        field.backward()
        field_results.append((field.value.detach(), angle.grad))
    torch.testing.assert_close(*field_results, rtol=5e-5, atol=5e-5)

    if dist.get_world_size() > 1:
        mismatched = terms if dist.get_rank() == 0 else _terms()
        try:
            execute_torch_distributed_mps_reverse(
                _circuit(theta),
                hamiltonian_terms=mismatched,
                device=device,
                max_bond=8,
                initial_mps_tensors=_initial(device),
            )
        except fqxm.MPSReverseContractError as error:
            assert "tape mismatch" in str(error)
        else:
            raise AssertionError("different MPO widths must fail before exchange")

    checkpointed_parameter = torch.tensor(0.17, device=device, requires_grad=True)
    checkpointed = execute_torch_distributed_mps_reverse(
        _circuit(checkpointed_parameter),
        hamiltonian_terms=_terms(),
        device=device,
        max_bond=8,
        initial_mps_tensors=_initial(device),
        compile_site_kernels=device.type == "cuda",
        checkpoint_policy=fqxm.MPSReverseCheckpointPolicy(
            max_saved_bytes=1 << 30,
            save_two_site_factorizations=True,
        ),
    )
    checkpointed_value = checkpointed.value.detach()
    checkpointed.backward()
    checkpointed_gradient = checkpointed_parameter.grad.detach().clone()

    reference_value = torch.zeros_like(fused_value)
    reference_gradient = torch.zeros_like(fused_gradient)
    for observable, coefficient in _terms():
        parameter = torch.tensor(0.17, device=device, requires_grad=True)
        result = execute_torch_distributed_mps_reverse(
            _circuit(parameter),
            observable=observable,
            device=device,
            max_bond=8,
            initial_mps_tensors=_initial(device),
        )
        result.backward()
        reference_value += coefficient * result.value.detach()
        reference_gradient += coefficient * parameter.grad.detach()

    torch.testing.assert_close(fused_value, reference_value, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(fused_gradient, reference_gradient, rtol=5e-5, atol=5e-5)
    torch.testing.assert_close(checkpointed_value, fused_value, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(
        checkpointed_gradient, fused_gradient, rtol=5e-5, atol=5e-5
    )
    statevector_parameter = torch.tensor(0.17, device=device, requires_grad=True)
    statevector_hamiltonian = Hamiltonian(
        [pauli_term(coefficient, observable) for observable, coefficient in _terms()]
    )
    statevector_value = statevector_hamiltonian.expectation(
        _statevector_circuit(statevector_parameter)
    ).sum()
    statevector_value.backward()
    torch.testing.assert_close(
        fused_value, statevector_value.detach(), rtol=5e-5, atol=5e-5
    )
    torch.testing.assert_close(
        fused_gradient, statevector_parameter.grad, rtol=5e-5, atol=5e-5
    )
    print(
        json.dumps(
            {
                "rank": dist.get_rank(),
                "heisenberg_mpo_value_passed": True,
                "heisenberg_mpo_gradient_passed": True,
                "factorization_checkpoint_gradient_passed": True,
                "statevector_gradient_parity_passed": True,
                "objective_scan_pairs": fused.objective_scan_pairs,
                "forward_messages": fused.objective_scan_forward_messages,
                "reverse_messages": fused.objective_scan_reverse_messages,
            }
        ),
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
