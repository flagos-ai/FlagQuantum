"""Pure tensor operations shared by all MPS executor entry points."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch
from torch.profiler import record_function

from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.operators.schema import get_operator_schema

from ..gate_matrix import gate_matrix
from ..kernels.dispatch import _opt_in_environment_flag
from .bucket_graph import replay_bucket
from .controlled_projection import try_controlled_projection
from .edge_graph import try_edge_graph
from .factorization import _split_pair_matrix, _split_pair_matrix_bucket
from .models import MPSConfig, MpsSplitInfo
from .two_site_dispatch import (
    _apply_cataloged_mps_two_site,
    _mps_two_site_implementation,
)


def instruction_matrix_for_mps(
    instruction: Instruction,
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    return gate_matrix(instruction, bsz=bsz, device=device, dtype=dtype).to(
        device=device, dtype=dtype
    )


def apply_one_mps_tensor(tensor: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    matrix = matrix.to(device=tensor.device, dtype=tensor.dtype)
    if matrix.ndim == 2:
        return torch.einsum("pq,blqr->blpr", matrix, tensor)
    return torch.einsum("bpq,blqr->blpr", matrix, tensor)


def _apply_shard_gate(sites: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Apply one operator per shard sample, broadcasting over the left bond."""
    return (gate.unsqueeze(1) if gate.ndim == 3 else gate) @ sites


def _contract_shard_pair(
    left: torch.Tensor, right: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """Contract the middle bond before combining both physical indices."""
    batch, rows, _, middle = left.shape
    cols = right.shape[-1]
    theta = torch.bmm(
        left.reshape(batch, 2 * rows, middle),
        right.reshape(batch, middle, 2 * cols),
    )
    return _apply_shard_gate(theta.reshape(batch, rows, 4, cols), gate)


def _packed_site_matrices(
    instructions: Sequence[Instruction], reference: torch.Tensor
) -> torch.Tensor | None:
    """Stack already materialized 2-by-2 gates without per-gate conversion."""
    device, dtype = reference.device, reference.dtype
    matrices: list[torch.Tensor] = []
    for gate in instructions:
        matrix = gate.matrix
        if (
            type(matrix) is not torch.Tensor
            or matrix.shape != (2, 2)
            or matrix.device != device
            or matrix.dtype != dtype
            or matrix.layout != torch.strided
            or matrix.requires_grad
            or len(gate.wires) != 1
            or gate.metadata.get("is_channel")
        ):
            return None
        # A carried matrix does not make a registered channel a dense gate.
        schema = get_operator_schema(gate.name)
        if schema is not None and schema.channel:
            return None
        matrices.append(matrix)
    return torch.stack(matrices)


def _shard_gate_matrices(
    instructions: Sequence[Instruction],
    left: torch.Tensor,
    first_matrix: torch.Tensor | None,
) -> torch.Tensor:
    """Pack compatible site operators or share an unmodified native CX."""
    if (
        len(instructions[0].wires) == 1
        and first_matrix is None
        and left.is_cuda
        and left.dtype == torch.complex64
        and not torch.is_grad_enabled()
        and _opt_in_environment_flag("FQ_MPS_PACKED_SITES")
    ):
        packed = _packed_site_matrices(instructions, left)
        if packed is not None:
            return packed
    if instructions[0].name == "cx" and all(
        g.name == "cx"
        and len(g.wires) == 2
        and g.matrix is None
        and not g.params
        and not g.metadata
        and not getattr(g, "parameter_slots", ())
        for g in instructions
    ):
        shared = instruction_matrix_for_mps(
            instructions[0], bsz=1, device=left.device, dtype=left.dtype
        )
        if first_matrix is None or first_matrix is shared:
            return shared
    return torch.cat(
        [
            (
                first_matrix
                if i == 0 and first_matrix is not None
                else instruction_matrix_for_mps(
                    gate, bsz=1, device=left.device, dtype=left.dtype
                )
            ).reshape(1, 2 ** len(gate.wires), -1)
            for i, gate in enumerate(instructions)
        ]
    )


def _apply_rank_bucket(
    instructions: Sequence[Instruction],
    sites: Sequence[tuple[torch.Tensor, ...]],
    config: MPSConfig,
    *,
    first_matrix: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor] | tuple[torch.Tensor, torch.Tensor, MpsSplitInfo], ...]:
    """Apply disjoint equal-shape sites with one circuit sample per gate."""
    left = torch.cat([pair[0] for pair in sites])
    gates = _shard_gate_matrices(instructions, left, first_matrix)
    if len(sites[0]) == 1:
        return tuple((site,) for site in _apply_shard_gate(left, gates).split(1))
    right = torch.cat([pair[1] for pair in sites])
    count, rows, _, bond = left.shape
    cols = right.shape[-1]
    if max(rows, cols) <= 16 and _opt_in_environment_flag("FQ_MPS_BUCKET_GRAPHS"):
        replay = replay_bucket(left, right, gates, config, _contract_shard_pair)
        if replay is not None:
            return replay
    if rows == cols == 2 * bond and rows in (16, 32, 64):
        compact = try_controlled_projection(left, right, gates, config)
        if compact is not None:
            return compact
    if (
        min(rows, bond, cols) >= 16
        and (impl := _mps_two_site_implementation(left, gates, right)) is not None
    ):
        matrix = _apply_cataloged_mps_two_site(left, gates, right, implementation=impl)
    else:
        matrix = _contract_shard_pair(left, right, gates)
    matrices = matrix.reshape(count, 1, 2 * rows, 2 * cols)
    # Only independent spatial bonds can change solvers. Keep single
    # splits and structural cap reductions on the strict path.
    if (
        config.limit_shard_projection
        and config.allow_wide_projection
        and config.max_bond == 64
        and rows == cols == 64
        and count >= 6
        and matrices.is_cuda
        and matrices.dtype == torch.complex64
        and not torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
        and config.cutoff == 0
        and config.svd_driver == "gesvd"
    ):
        # Keep the odd bond on direct SVD and preserve spatial order.
        prefix = count // (2 if config.half_shard_projection else 6)
        projected = _split_pair_matrix_bucket(
            matrices[:prefix],
            left_dim=rows,
            right_dim=cols,
            config=replace(config, limit_shard_projection=False),
            balanced=True,
            sharded=True,
        )
        direct = _split_pair_matrix_bucket(
            matrices[prefix:],
            left_dim=rows,
            right_dim=cols,
            config=config,
            balanced=True,
            sharded=True,
        )
        return projected + direct
    return _split_pair_matrix_bucket(
        matrices,
        left_dim=rows,
        right_dim=cols,
        config=config,
        balanced=True,
        sharded=True,
    )


def apply_two_mps_tensors_with_info(
    left: torch.Tensor,
    right: torch.Tensor,
    matrix: torch.Tensor,
    config: MPSConfig,
    *,
    reverse: bool = False,
    balanced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]:
    with record_function("flagquantum::mps::two_site_split"):
        matrix = matrix.to(device=left.device, dtype=left.dtype)
        sharded = (
            balanced
            and left.is_cuda
            and _opt_in_environment_flag("FQ_TRITON_MPS_SHARDED")
            and not torch.is_grad_enabled()
            and left.dtype == torch.complex64
            and left.shape[0] == right.shape[0] == 1
            and not any(t.requires_grad for t in (left, right, matrix))
            and config.svd_driver == "gesvd"
            and config.cutoff == 0
            and config.max_bond is not None
            and 1 <= config.max_bond <= 64
        )
        if (
            sharded
            and not reverse
            and matrix.shape in ((4, 4), (1, 4, 4))
            and max(left.shape[1], left.shape[3], right.shape[3]) <= 64
        ):
            if _opt_in_environment_flag("FQ_MPS_EDGE_GRAPHS"):
                replay = try_edge_graph(
                    left, right, matrix, config, _contract_shard_pair
                )
                if replay is not None:
                    return replay
            if left.shape[1] == right.shape[3] == 2 * left.shape[3] and left.shape[
                1
            ] in (16, 32, 64):
                compact = try_controlled_projection(left, right, matrix, config)
                if compact is not None:
                    return compact[0]
            if (
                min(left.shape[1], left.shape[3], right.shape[3]) >= 16
                and (impl := _mps_two_site_implementation(left, matrix, right))
                is not None
            ):
                pair = _apply_cataloged_mps_two_site(
                    left, matrix, right, implementation=impl
                )
            else:
                pair = _contract_shard_pair(left, right, matrix).reshape(
                    1, 2 * left.shape[1], 2 * right.shape[3]
                )
            return _split_pair_matrix(
                pair,
                left_dim=left.shape[1],
                right_dim=right.shape[3],
                config=config,
                balanced=True,
                sharded=True,
            )
        theta = torch.einsum("blsm,bmtr->blstr", left, right)
        if reverse:
            theta = theta.transpose(2, 3)
        theta = theta.reshape(left.shape[0], left.shape[1], 4, right.shape[3])
        if matrix.ndim == 2:
            theta = torch.einsum("ij,bljr->blir", matrix, theta)
        else:
            theta = torch.einsum("bij,bljr->blir", matrix, theta)
        theta = theta.reshape(left.shape[0], left.shape[1], 2, 2, right.shape[3])
        if reverse:
            theta = theta.transpose(2, 3)
        bsz, left_dim, _, _, right_dim = theta.shape
        pair_matrix = theta.reshape(bsz, left_dim * 2, 2 * right_dim)
        return _split_pair_matrix(
            pair_matrix,
            left_dim=left_dim,
            right_dim=right_dim,
            config=config,
            balanced=balanced,
            sharded=sharded,
        )


def apply_two_mps_tensors(
    left: torch.Tensor,
    right: torch.Tensor,
    matrix: torch.Tensor,
    config: MPSConfig,
    *,
    reverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    left_tensor, right_tensor, split_info = apply_two_mps_tensors_with_info(
        left, right, matrix, config, reverse=reverse
    )
    return left_tensor, right_tensor, float(split_info["discarded_weight"])


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def apply_rank_local_mps_instruction(
    instruction: Instruction,
    tensors: Sequence[torch.Tensor],
    config: MPSConfig,
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    balanced: bool = False,
    shard_one_site: bool = False,
) -> tuple[tuple[torch.Tensor, ...], MpsSplitInfo | None]:
    """Apply one already-routed instruction to its rank-local site tensors."""

    if len(tensors) != len(instruction.wires):
        raise ValueError(
            "instruction wires and rank-local tensors must have equal arity"
        )
    matrix = instruction_matrix_for_mps(
        instruction,
        bsz=bsz,
        device=device,
        dtype=dtype,
    )
    if len(tensors) == 1:
        if shard_one_site and tensors[0].is_cuda and not torch.is_grad_enabled():
            return (_apply_shard_gate(tensors[0], matrix),), None
        return (apply_one_mps_tensor(tensors[0], matrix),), None
    if len(tensors) == 2:
        left, right, split_info = apply_two_mps_tensors_with_info(
            tensors[0],
            tensors[1],
            matrix,
            config,
            balanced=balanced,
            reverse=int(instruction.wires[0]) > int(instruction.wires[1]),
        )
        return (left, right), split_info
    raise ValueError("rank-local MPS execution supports only one- and two-site gates")


__all__ = (
    "apply_one_mps_tensor",
    "apply_rank_local_mps_instruction",
    "apply_two_mps_tensors",
    "apply_two_mps_tensors_with_info",
    "instruction_matrix_for_mps",
    "tensor_nbytes",
)
