"""Sharded MPS forward execution and parameterized tensor construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.simulation.mps.jax.batched import (
    jax_mps_apply_one_batched as _apply_one_jax_mps_tensor,
)
from flagquantum.simulation.mps.jax.batched import (
    jax_mps_apply_two_batched as _apply_two_jax_mps_tensors,
)

from ....distributed.backend_policy import DistributedBackendPolicy
from ..array_conversions import (
    _gate_matrix_as_jax,
    _parameterized_gate_matrix_as_jax,
)
from ..backend_dispatch import plan_jax_distributed_quantum_backend
from ..runtime_environment import (
    _jax_array_nbytes,
    _jax_complex_dtype,
    _jnp_device_put,
    _require_torch,
    _resolve_jax_device,
    _resolve_local_world_size,
    _resolve_policy,
    _resolve_world_size,
    _torch_complex_dtype,
)
from .canonicalization import _jax_mps_boundary_protocol
from .result import JAXShardedMPSResult
from .shards import (
    _initialize_jax_mps_rank_tensors,
    _rank_shards_from_jax_mps_tensors,
)


def run_jax_sharded_mps(
    circuit_or_ir: Any,
    *,
    world_size: int | None = None,
    local_world_size: int | None = None,
    bsz: int = 1,
    complex_bytes: int | None = None,
    dtype: Any | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    distributed_backend_policy: DistributedBackendPolicy | None = None,
    distributed_profile: str | None = None,
    jax_backend: str | None = None,
    torch_backend: str | None = None,
    device: str | None = None,
    strict_sharded: bool = True,
) -> JAXShardedMPSResult:
    """Execute a JAX MPS site-sharded development backend.

    The executor keeps one logical MPS partitioned by contiguous site ranges.
    It supports one-site gates, adjacent two-site gates inside a rank, and
    adjacent two-site gates crossing a shard boundary. Unsupported gates fail
    closed so this path never silently falls back to dense statevector or a full
    replicated MPS.
    """

    from ...mps.distributed_state import _mps_shards
    from ...mps.planning import (
        _boundary_sync_record,
        _instruction_is_boundary_local,
        _instruction_is_site_local,
        _instruction_owner,
    )

    torch = _require_torch()
    policy = _resolve_policy(
        distributed_backend_policy=distributed_backend_policy,
        distributed_profile=distributed_profile,
        jax_backend=jax_backend,
        torch_backend=torch_backend,
    )
    resolved_world_size = _resolve_world_size(world_size, policy)
    resolved_local_world_size = _resolve_local_world_size(
        local_world_size,
        world_size=resolved_world_size,
        policy=policy,
    )
    if complex_bytes is None:
        complex_bytes = 16 if dtype == torch.complex128 else 8
    ir = ensure_circuit_ir(circuit_or_ir)
    jax_dtype = _jax_complex_dtype(complex_bytes)
    torch_dtype = _torch_complex_dtype(complex_bytes)
    jax_device = _resolve_jax_device(device)
    shard_plans = _mps_shards(ir.n_wires, resolved_world_size)
    rank_tensors = _initialize_jax_mps_rank_tensors(
        n_qubits=ir.n_wires,
        bsz=bsz,
        shard_plans=shard_plans,
        dtype=jax_dtype,
        device=jax_device,
    )
    jax_plan = plan_jax_distributed_quantum_backend(
        ir,
        mode="mps",
        world_size=resolved_world_size,
        local_world_size=resolved_local_world_size,
        bsz=bsz,
        complex_bytes=complex_bytes,
        max_bond=max_bond,
        distributed_backend_policy=policy,
    )

    owned_instruction_count = 0
    sharded_kernel_count = 0
    boundary_sync_count = 0
    boundary_transfer_bytes = 0
    unsupported_instruction_count = 0
    truncation_error = 0.0
    max_truncation_error = 0.0
    truncation_records: list[dict[str, Any]] = []
    boundary_protocols: list[dict[str, Any]] = []

    for instruction in ir:
        owner = _instruction_owner(instruction, shard_plans)
        site_local = _instruction_is_site_local(instruction, shard_plans)
        boundary_local = _instruction_is_boundary_local(instruction, shard_plans)
        if len(instruction.wires) == 1 and site_local:
            matrix, _ = _gate_matrix_as_jax(
                instruction, torch_dtype=torch_dtype, jax_dtype=jax_dtype
            )
            matrix = _jnp_device_put(matrix, jax_device)
            qubit = int(instruction.wires[0])
            rank_tensors[owner][qubit] = _apply_one_jax_mps_tensor(
                rank_tensors[owner][qubit], matrix
            )
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue
        if (
            site_local
            and len(instruction.wires) == 2
            and abs(int(instruction.wires[0]) - int(instruction.wires[1])) == 1
        ):
            matrix, _ = _gate_matrix_as_jax(
                instruction, torch_dtype=torch_dtype, jax_dtype=jax_dtype
            )
            matrix = _jnp_device_put(matrix, jax_device)
            first, second = int(instruction.wires[0]), int(instruction.wires[1])
            left_qubit = min(first, second)
            left, right, split_info = _apply_two_jax_mps_tensors(
                rank_tensors[owner][left_qubit],
                rank_tensors[owner][left_qubit + 1],
                matrix,
                max_bond=max_bond,
                cutoff=cutoff,
                reverse=first > second,
            )
            rank_tensors[owner][left_qubit] = left
            rank_tensors[owner][left_qubit + 1] = right
            step_error = float(split_info["discarded_weight"])
            truncation_error += step_error
            max_truncation_error = max(max_truncation_error, step_error)
            record = _jax_split_record(
                split_info, bond=left_qubit, max_bond=max_bond, cutoff=cutoff
            )
            if record is not None:
                truncation_records.append(record)
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue
        if boundary_local:
            matrix, _ = _gate_matrix_as_jax(
                instruction, torch_dtype=torch_dtype, jax_dtype=jax_dtype
            )
            matrix = _jnp_device_put(matrix, jax_device)
            first, second = int(instruction.wires[0]), int(instruction.wires[1])
            boundary = _boundary_sync_record(instruction, shard_plans)
            tensor_bytes = _jax_array_nbytes(
                rank_tensors[boundary.left_rank][boundary.left_qubit]
            )
            tensor_bytes += _jax_array_nbytes(
                rank_tensors[boundary.right_rank][boundary.right_qubit]
            )
            left, right, split_info = _apply_two_jax_mps_tensors(
                rank_tensors[boundary.left_rank][boundary.left_qubit],
                rank_tensors[boundary.right_rank][boundary.right_qubit],
                matrix,
                max_bond=max_bond,
                cutoff=cutoff,
                reverse=first > second,
            )
            rank_tensors[boundary.left_rank][boundary.left_qubit] = left
            rank_tensors[boundary.right_rank][boundary.right_qubit] = right
            step_error = float(split_info["discarded_weight"])
            truncation_error += step_error
            max_truncation_error = max(max_truncation_error, step_error)
            record = _jax_split_record(
                split_info, bond=boundary.left_qubit, max_bond=max_bond, cutoff=cutoff
            )
            if record is not None:
                truncation_records.append(record)
            protocol = _jax_mps_boundary_protocol(
                left_qubit=boundary.left_qubit,
                right_qubit=boundary.right_qubit,
                left_rank=boundary.left_rank,
                right_rank=boundary.right_rank,
                local_world_size=resolved_local_world_size,
                tensor_bytes=tensor_bytes,
            )
            boundary_protocols.append(protocol)
            boundary_transfer_bytes += int(protocol["estimated_transfer_bytes"])
            boundary_sync_count += 1
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue

        unsupported_instruction_count += 1
        message = (
            "JAX sharded MPS does not support this instruction without a full-MPS/statevector fallback. "
            "Supported gates are one-site gates, adjacent two-site gates within one shard, and adjacent "
            f"two-site gates across a shard boundary. Unsupported instruction {instruction.name!r} "
            f"on qubits {tuple(instruction.wires)}."
        )
        if strict_sharded:
            raise RuntimeError(message)
        raise RuntimeError(message)

    return JAXShardedMPSResult(
        rank_shards=_rank_shards_from_jax_mps_tensors(rank_tensors, shard_plans),
        shard_plans=tuple(shard_plans),
        jax_plan=jax_plan,
        backend_policy=policy,
        n_qubits=ir.n_wires,
        bsz=bsz,
        complex_bytes=complex_bytes,
        max_bond=max_bond,
        cutoff=float(cutoff),
        owned_instruction_count=owned_instruction_count,
        sharded_kernel_count=sharded_kernel_count,
        boundary_sync_count=boundary_sync_count,
        boundary_transfer_bytes=boundary_transfer_bytes,
        unsupported_instruction_count=unsupported_instruction_count,
        truncation_error=float(truncation_error),
        max_truncation_error=float(max_truncation_error),
        truncation_records=tuple(truncation_records),
        boundary_protocols=tuple(boundary_protocols),
    )


def _jax_parameterized_mps_rank_tensors(
    circuit: Any,
    *,
    n_qubits: int,
    bsz: int,
    shard_plans: Sequence[Any],
    complex_bytes: int,
    max_bond: int | None,
    cutoff: float,
    local_world_size: int,
    device: Any | None,
) -> tuple[
    dict[int, dict[int, Any]],
    int,
    int,
    int,
    int,
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    from ...mps.planning import (
        _boundary_sync_record,
        _instruction_is_boundary_local,
        _instruction_is_site_local,
        _instruction_owner,
    )

    jax_dtype = _jax_complex_dtype(complex_bytes)
    rank_tensors = _initialize_jax_mps_rank_tensors(
        n_qubits=int(n_qubits),
        bsz=int(bsz),
        shard_plans=shard_plans,
        dtype=jax_dtype,
        device=device,
    )
    owned_instruction_count = 0
    sharded_kernel_count = 0
    boundary_sync_count = 0
    boundary_transfer_bytes = 0
    truncation_records: list[dict[str, Any]] = []
    boundary_protocols: list[dict[str, Any]] = []

    for instruction in circuit.to_ir():
        owner = _instruction_owner(instruction, shard_plans)
        site_local = _instruction_is_site_local(instruction, shard_plans)
        boundary_local = _instruction_is_boundary_local(instruction, shard_plans)
        if len(instruction.wires) == 1 and site_local:
            matrix, _ = _parameterized_gate_matrix_as_jax(
                instruction, complex_bytes=complex_bytes
            )
            matrix = _jnp_device_put(matrix, device)
            qubit = int(instruction.wires[0])
            rank_tensors[owner][qubit] = _apply_one_jax_mps_tensor(
                rank_tensors[owner][qubit], matrix
            )
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue
        if (
            site_local
            and len(instruction.wires) == 2
            and abs(int(instruction.wires[0]) - int(instruction.wires[1])) == 1
        ):
            matrix, _ = _parameterized_gate_matrix_as_jax(
                instruction, complex_bytes=complex_bytes
            )
            matrix = _jnp_device_put(matrix, device)
            first, second = int(instruction.wires[0]), int(instruction.wires[1])
            left_qubit = min(first, second)
            left, right, split_info = _apply_two_jax_mps_tensors(
                rank_tensors[owner][left_qubit],
                rank_tensors[owner][left_qubit + 1],
                matrix,
                max_bond=max_bond,
                cutoff=cutoff,
                reverse=first > second,
            )
            rank_tensors[owner][left_qubit] = left
            rank_tensors[owner][left_qubit + 1] = right
            record = _jax_split_record(
                split_info, bond=left_qubit, max_bond=max_bond, cutoff=cutoff
            )
            if record is not None:
                truncation_records.append(record)
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue
        if boundary_local:
            matrix, _ = _parameterized_gate_matrix_as_jax(
                instruction, complex_bytes=complex_bytes
            )
            matrix = _jnp_device_put(matrix, device)
            first, second = int(instruction.wires[0]), int(instruction.wires[1])
            boundary = _boundary_sync_record(instruction, shard_plans)
            tensor_bytes = _jax_array_nbytes(
                rank_tensors[boundary.left_rank][boundary.left_qubit]
            )
            tensor_bytes += _jax_array_nbytes(
                rank_tensors[boundary.right_rank][boundary.right_qubit]
            )
            left, right, split_info = _apply_two_jax_mps_tensors(
                rank_tensors[boundary.left_rank][boundary.left_qubit],
                rank_tensors[boundary.right_rank][boundary.right_qubit],
                matrix,
                max_bond=max_bond,
                cutoff=cutoff,
                reverse=first > second,
            )
            rank_tensors[boundary.left_rank][boundary.left_qubit] = left
            rank_tensors[boundary.right_rank][boundary.right_qubit] = right
            record = _jax_split_record(
                split_info, bond=boundary.left_qubit, max_bond=max_bond, cutoff=cutoff
            )
            if record is not None:
                truncation_records.append(record)
            protocol = _jax_mps_boundary_protocol(
                left_qubit=boundary.left_qubit,
                right_qubit=boundary.right_qubit,
                left_rank=boundary.left_rank,
                right_rank=boundary.right_rank,
                local_world_size=local_world_size,
                tensor_bytes=tensor_bytes,
            )
            boundary_protocols.append(protocol)
            boundary_transfer_bytes += int(protocol["estimated_transfer_bytes"])
            boundary_sync_count += 1
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue
        raise RuntimeError(
            "JAX sharded MPS parameter reverse mode does not support this instruction without a "
            f"full-MPS/statevector fallback: {instruction.name!r} on qubits {tuple(instruction.wires)}."
        )
    return (
        rank_tensors,
        owned_instruction_count,
        sharded_kernel_count,
        boundary_sync_count,
        boundary_transfer_bytes,
        truncation_records,
        boundary_protocols,
    )


def _jax_split_record(
    split_info: Mapping[str, Any],
    *,
    bond: int,
    max_bond: int | None,
    cutoff: float,
) -> dict[str, Any] | None:
    if split_info.get("method") != "svd":
        return None
    return {
        "bond": int(bond),
        "kept_rank": int(split_info["rank"]),
        "original_rank": int(split_info["original_rank"]),
        "discarded_weight": float(split_info["discarded_weight"]),
        "max_bond": max_bond,
        "cutoff": float(cutoff),
        "source": "jax_sharded_mps_two_site",
    }
