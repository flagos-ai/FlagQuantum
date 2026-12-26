"""Observable contracts and parsers for distributed MPS reverse execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.profiler import record_function

from flagquantum.runtime.distributed.scope_state import _group_global_rank

from ....simulation.matrices import gate_entry
from ....simulation.mps.observables import (
    mps_heisenberg_local_scan,
    mps_local_observable_adjoint,
    transfer_mps_operator_environment,
    transfer_mps_operator_right_environment,
)
from ....simulation.mps.reverse import mps_vjp
from .reverse_transport import (
    receive_reverse_tensor,
    receive_static_reverse_tensor,
    send_reverse_tensor,
    send_static_reverse_tensor,
)
from .state import RankOwnedMPSState


@dataclass(frozen=True)
class SiteShardedZZScanResult:
    """Reusable value/objective result from one site-sharded Z/ZZ scan."""

    values: torch.Tensor
    loss: torch.Tensor | None
    adjoints: Mapping[int, torch.Tensor]
    forward_scans: int
    reverse_scans: int
    forward_messages: int
    reverse_messages: int


def mps_expectation_and_adjoints(
    state: RankOwnedMPSState,
    observable: Mapping[int, str],
    target: torch.Tensor | float | None = None,
    *,
    adjoint_qubits: Sequence[int] | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Evaluate one Pauli observable and its rank-local tensor adjoints."""

    reference = next(iter(state.local_tensors.values()))
    requested_adjoint_qubits = (
        set(state.local_tensors)
        if adjoint_qubits is None
        else {int(qubit) for qubit in adjoint_qubits}
    )
    local_adjoint_qubits = requested_adjoint_qubits.intersection(state.local_tensors)
    operators = {}
    for qubit, tensor in state.local_tensors.items():
        name = str(observable.get(qubit, "i")).lower()
        matrix = gate_entry(name)
        if not isinstance(matrix, torch.Tensor):
            raise ValueError(f"observable {name!r} requires a fixed gate matrix")
        operators[qubit] = matrix.to(device=tensor.device, dtype=tensor.dtype)
    left_envs: dict[int, torch.Tensor] = {}
    env: torch.Tensor | None = None
    with record_function("flagquantum::mps::left_environment_scan"):
        for owner in range(state.world_size):
            if state.rank == owner:
                if owner == 0:
                    env = torch.ones(
                        state.bsz,
                        1,
                        1,
                        dtype=reference.dtype,
                        device=reference.device,
                    )
                assert env is not None
                for qubit in state.ownership[owner]:
                    if qubit in local_adjoint_qubits:
                        left_envs[qubit] = env
                    tensor = state.local_tensors[qubit]
                    operator = operators[qubit]
                    env = transfer_mps_operator_environment(
                        env,
                        tensor,
                        operator,
                    )
            if owner < state.world_size - 1:
                sequence = 2_000_000 + owner
                if state.rank == owner:
                    assert env is not None
                    send_reverse_tensor(
                        env.unsqueeze(-1),
                        destination=owner + 1,
                        sequence=sequence,
                    )
                elif state.rank == owner + 1:
                    env = receive_reverse_tensor(
                        reference, source=owner, sequence=sequence
                    ).squeeze(-1)
    if state.rank == state.world_size - 1:
        assert env is not None
        expectation = torch.real(env[:, 0, 0]).detach().contiguous()
    else:
        expectation = torch.zeros(
            state.bsz, dtype=reference.real.dtype, device=reference.device
        )
    dist.broadcast(
        expectation,
        src=_group_global_rank(state.process_group, state.world_size - 1),
        group=state.process_group,
    )
    if target is None:
        value = expectation.mean()
        weights = torch.full_like(expectation, 1.0 / state.bsz)
    else:
        resolved_target = torch.as_tensor(
            target, dtype=expectation.dtype, device=expectation.device
        ).reshape(-1)
        if resolved_target.numel() == 1:
            resolved_target = resolved_target.expand_as(expectation)
        if resolved_target.shape != expectation.shape:
            raise ValueError(
                "observable target must be scalar or have one value per MPS batch item"
            )
        residual = expectation - resolved_target
        value = residual.square().mean()
        weights = 2.0 * residual / state.bsz

    right_envs: dict[int, torch.Tensor] = {}
    right: torch.Tensor | None = None
    with record_function("flagquantum::mps::right_environment_scan"):
        for owner in range(state.world_size - 1, -1, -1):
            if state.rank == owner:
                if owner == state.world_size - 1:
                    right = torch.ones(
                        state.bsz,
                        1,
                        1,
                        dtype=reference.dtype,
                        device=reference.device,
                    )
                assert right is not None
                for qubit in reversed(state.ownership[owner]):
                    if qubit in local_adjoint_qubits:
                        right_envs[qubit] = right
                    tensor = state.local_tensors[qubit]
                    operator = operators[qubit]
                    right = transfer_mps_operator_right_environment(
                        tensor,
                        operator,
                        right,
                    )
            if owner > 0:
                sequence = 2_100_000 + owner
                if state.rank == owner:
                    assert right is not None
                    send_reverse_tensor(
                        right.unsqueeze(-1),
                        destination=owner - 1,
                        sequence=sequence,
                    )
                elif state.rank == owner - 1:
                    right = receive_reverse_tensor(
                        reference, source=owner, sequence=sequence
                    ).squeeze(-1)

    adjoints = {}
    with record_function("flagquantum::mps::objective_adjoint"):
        for qubit in sorted(local_adjoint_qubits):
            tensor = state.local_tensors[qubit]
            operator = operators[qubit]
            adjoints[qubit] = mps_local_observable_adjoint(
                tensor,
                left_envs[qubit],
                right_envs[qubit],
                operator,
                weights,
                hermitian=True,
            )
    return value, adjoints


def mps_heisenberg_energy_and_adjoints(
    state: RankOwnedMPSState,
    coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Contract a nearest-neighbor Heisenberg MPO with five live channels."""

    field_z, coupling_x, coupling_y, coupling_z = coefficients
    reference = next(iter(state.local_tensors.values()))
    carry = None
    local_inputs = local_outputs = local_variables = None
    with record_function("flagquantum::mps::heisenberg_mpo_forward"):
        for owner in range(state.world_size):
            if state.rank == owner:
                if owner == 0:
                    identity = torch.ones(
                        state.bsz,
                        1,
                        1,
                        dtype=reference.dtype,
                        device=reference.device,
                    )
                    inputs = (identity,) + tuple(
                        torch.zeros_like(identity) for _ in range(4)
                    )
                else:
                    assert carry is not None
                    inputs = tuple(item.detach() for item in carry.unbind(0))
                inputs = tuple(item.requires_grad_(True) for item in inputs)
                variables = tuple(
                    state.local_tensors[qubit].detach().requires_grad_(True)
                    for qubit in state.ownership[owner]
                )
                outputs = mps_heisenberg_local_scan(
                    inputs,
                    variables,
                    state.ownership[owner],
                    coefficients,
                )
                local_inputs, local_outputs, local_variables = (
                    inputs,
                    outputs,
                    variables,
                )
            if owner < state.world_size - 1:
                sequence = 2_700_000 + owner
                if state.rank == owner:
                    stacked_outputs = torch.stack([item.detach() for item in outputs])
                    send_static_reverse_tensor(
                        stacked_outputs,
                        destination=owner + 1,
                        sequence=sequence,
                        shape=stacked_outputs.shape,
                    )
                elif state.rank == owner + 1:
                    first_qubit = state.ownership[state.rank][0]
                    left_dim = int(state.local_tensors[first_qubit].shape[1])
                    carry = receive_static_reverse_tensor(
                        reference,
                        source=owner,
                        sequence=sequence,
                        shape=(5, state.bsz, left_dim, left_dim),
                    )

    assert (
        local_inputs is not None
        and local_outputs is not None
        and local_variables is not None
    )
    output_grads = None
    with record_function("flagquantum::mps::heisenberg_mpo_reverse"):
        for owner in range(state.world_size - 1, -1, -1):
            if state.rank == owner:
                if owner == state.world_size - 1:
                    objective = torch.real(local_outputs[-1][:, 0, 0]).mean()
                    derivatives = mps_vjp(
                        (objective,),
                        local_inputs,
                        local_variables,
                        (torch.ones_like(objective),),
                    )
                    value = objective.detach()
                else:
                    assert output_grads is not None
                    derivatives = mps_vjp(
                        local_outputs,
                        local_inputs,
                        local_variables,
                        output_grads,
                    )
                input_grads = tuple(
                    torch.zeros_like(item) if gradient is None else gradient
                    for item, gradient in zip(
                        local_inputs, derivatives[: len(local_inputs)], strict=True
                    )
                )
                variable_grads = derivatives[len(local_inputs) :]
            if owner > 0:
                sequence = 2_800_000 + owner
                if state.rank == owner:
                    stacked_grads = torch.stack(input_grads)
                    send_static_reverse_tensor(
                        stacked_grads,
                        destination=owner - 1,
                        sequence=sequence,
                        shape=stacked_grads.shape,
                    )
                elif state.rank == owner - 1:
                    output_shape = (len(local_outputs), *local_outputs[0].shape)
                    received = receive_static_reverse_tensor(
                        reference,
                        source=owner,
                        sequence=sequence,
                        shape=output_shape,
                    )
                    output_grads = tuple(received.unbind(0))

    if state.rank != state.world_size - 1:
        value = torch.zeros((), dtype=reference.real.dtype, device=reference.device)
    dist.broadcast(
        value,
        src=_group_global_rank(state.process_group, state.world_size - 1),
        group=state.process_group,
    )
    adjoints = {
        qubit: torch.zeros_like(tensor) if gradient is None else gradient.detach()
        for qubit, tensor, gradient in zip(
            state.ownership[state.rank],
            state.local_tensors.values(),
            variable_grads,
            strict=True,
        )
    }
    return value, adjoints


def parse_mps_z_zz_terms(
    state: RankOwnedMPSState,
    terms: Sequence[tuple[Mapping[int, str], torch.Tensor | float]],
) -> tuple[tuple[tuple[int, ...], torch.Tensor], ...] | None:
    """Normalize supported local Z and adjacent ZZ objective terms."""

    parsed = []
    reference = next(iter(state.local_tensors.values())).real
    for observable, target in terms:
        qubits = tuple(
            sorted(
                int(qubit)
                for qubit, name in observable.items()
                if str(name).lower() != "i"
            )
        )
        if (
            not qubits
            or len(qubits) > 2
            or any(str(observable[qubit]).lower() != "z" for qubit in qubits)
        ):
            return None
        if len(qubits) == 2 and qubits[1] != qubits[0] + 1:
            return None
        value = torch.as_tensor(
            target, dtype=reference.dtype, device=reference.device
        ).reshape(-1)
        if value.numel() == 1:
            value = value.expand(state.bsz)
        if value.shape != (state.bsz,):
            raise ValueError(
                "Z/ZZ target must be scalar or have one value per batch item"
            )
        parsed.append((qubits, value))
    return tuple(parsed)


def parse_mps_heisenberg_terms(
    state: RankOwnedMPSState,
    terms: Sequence[tuple[Mapping[int, str], torch.Tensor | float]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Normalize Z fields and adjacent XX/YY/ZZ Hamiltonian couplings."""

    if not terms:
        raise ValueError("hamiltonian_terms must contain at least one term")
    reference = next(iter(state.local_tensors.values())).real
    field_z = torch.zeros(
        state.n_qubits, dtype=reference.dtype, device=reference.device
    )
    couplings = {
        axis: torch.zeros(
            max(0, state.n_qubits - 1),
            dtype=reference.dtype,
            device=reference.device,
        )
        for axis in ("x", "y", "z")
    }
    for observable, coefficient in terms:
        ops = tuple(
            sorted(
                (int(qubit), str(name).lower())
                for qubit, name in observable.items()
                if str(name).lower() != "i"
            )
        )
        value = torch.as_tensor(
            coefficient, dtype=reference.dtype, device=reference.device
        )
        if value.numel() != 1:
            return None
        if len(ops) == 1 and ops[0][1] == "z":
            qubit = ops[0][0]
            if qubit < 0 or qubit >= state.n_qubits:
                return None
            field_z[qubit] += value.reshape(())
            continue
        if (
            len(ops) == 2
            and ops[1][0] == ops[0][0] + 1
            and ops[0][1] == ops[1][1]
            and ops[0][1] in couplings
            and 0 <= ops[0][0] < state.n_qubits - 1
        ):
            couplings[ops[0][1]][ops[0][0]] += value.reshape(())
            continue
        return None
    return field_z, couplings["x"], couplings["y"], couplings["z"]


__all__ = (
    "SiteShardedZZScanResult",
    "mps_expectation_and_adjoints",
    "mps_heisenberg_energy_and_adjoints",
    "parse_mps_heisenberg_terms",
    "parse_mps_z_zz_terms",
)
