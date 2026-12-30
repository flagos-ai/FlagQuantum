"""Pure batched numerics for compiled rank-local MPS layers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch

from flagquantum.core.ir.circuit import Instruction

from .. import matrices as gate_matrices
from ..gate_matrix import parameter_tensor
from .factorization import _split_pair_matrix, _split_pair_matrix_bucket
from .models import MPSConfig, MpsSplitInfo
from .rank_local import (
    apply_one_mps_tensor,
    apply_pauli_product_site,
    instruction_matrix_for_mps,
)
from .site_kernels import apply_ry_bucket, apply_two_site_gate_contraction_bucket

_ROTATIONS = {
    "rx": gate_matrices.rx_mat,
    "ry": gate_matrices.ry_mat,
    "rz": gate_matrices.rz_mat,
    "rxx": gate_matrices.rxx_mat,
    "ryy": gate_matrices.ryy_mat,
    "rzz": gate_matrices.rzz_mat,
}


def packed_rotation_matrices(
    instructions: Sequence[Instruction],
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Build one rotation batch, keeping the usual parameter conversions."""
    if len(instructions) < 2:
        return None
    first = instructions[0]
    builder = _ROTATIONS.get(first.name)
    if builder is None or gate_matrices.gate_entry(first.name) is not builder:
        return None
    if any(
        gate.name != first.name
        or gate.matrix is not None
        or gate.metadata.get("is_channel")
        for gate in instructions
    ):
        return None
    # Identity is scoped to this call. Values from a previous optimizer
    # step are never reused. Distinct views retain their own gradient edges.
    theta = first.params.get("theta")
    if isinstance(theta, torch.Tensor) and all(
        gate.params.get("theta") is theta for gate in instructions[1:]
    ):
        matrix = instruction_matrix_for_mps(first, bsz=bsz, device=device, dtype=dtype)
        return matrix.unsqueeze(0).expand(len(instructions), -1, -1, -1)
    angles = []
    for gate in instructions:
        angle = parameter_tensor(
            gate.name, gate.params, bsz=bsz, device=device, complex_dtype=dtype
        )
        if angle is None:
            return None
        angles.append(angle)
    matrices = builder(torch.cat(angles)).to(device=device, dtype=dtype)
    return matrices.reshape(len(instructions), bsz, *matrices.shape[1:])


def _scalar_angles(
    gates: Sequence[Instruction], reference: torch.Tensor
) -> torch.Tensor | None:
    """Pack scalar angles before device transfer, retaining their autograd edges."""
    dtype = torch.float64 if reference.dtype == torch.complex128 else torch.float32
    angles = [gate.params.get("theta") for gate in gates]
    first = angles[0]
    if type(first) is torch.Tensor and all(
        type(x) is torch.Tensor
        and x.ndim == 0
        and x.dtype == first.dtype
        and x.device == first.device
        for x in angles
    ):
        return torch.stack(cast(list[torch.Tensor], angles)).to(
            device=reference.device, dtype=dtype
        )
    if all(type(x) in (float, int) for x in angles):
        return torch.tensor(angles, device=reference.device, dtype=dtype)
    return None


def pack_owned_pair_rotations(
    instructions: Sequence[Instruction], indices: list[int], reference: torch.Tensor
) -> dict[int, torch.Tensor]:
    """Prepare at most 256 scalar rotations for a fixed owner in one forward."""
    if not 2 <= len(indices) <= 256:
        return {}
    groups: dict[str, list[int]] = {}
    for index in indices:
        gate = instructions[index]
        if (
            gate.name not in ("rxx", "ryy", "rzz")
            or gate.matrix is not None
            or gate.metadata
        ):
            return {}
        groups.setdefault(gate.name, []).append(index)
    packed: dict[int, torch.Tensor] = {}
    for name, members in groups.items():
        builder = _ROTATIONS[name]
        if len(members) < 2 or gate_matrices.gate_entry(name) is not builder:
            continue
        angles = _scalar_angles([instructions[i] for i in members], reference)
        if angles is not None:
            matrices = builder(angles).to(dtype=reference.dtype).unsqueeze(1)
            if name == "rzz":
                # A ZZ rotation is diagonal and symmetric in its two sites.
                # Store the physical phases broadcastable over both outer bonds.
                matrices = matrices.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
            packed.update(zip(members, matrices.unbind(), strict=True))
    return packed


def apply_local_product_run(
    instructions: Sequence[Instruction],
    local_tensors: dict[int, torch.Tensor],
    *,
    max_bytes: int,
) -> None:
    """Batch each owned side of disjoint product gates without remote sites."""
    groups: dict[tuple[str, bool, tuple[int, ...]], list[tuple[int, Instruction]]] = {}
    for gate in instructions:
        low = min(gate.wires)
        for wire in (low, low + 1):
            if wire in local_tensors:
                key = (gate.name, wire == low, tuple(local_tensors[wire].shape))
                groups.setdefault(key, []).append((wire, gate))
    for (_, left, _), entries in groups.items():
        sample = local_tensors[entries[0][0]]
        bsz = sample.shape[0]
        capacity = max(1, max_bytes // ((sample.numel() + bsz) * sample.element_size()))
        for start in range(0, len(entries), capacity):
            chunk = entries[start : start + capacity]
            if len(chunk) == 1:
                wire, gate = chunk[0]
                local_tensors[wire] = apply_pauli_product_site(
                    local_tensors[wire], gate, left=left
                )
                continue
            wires, gates = zip(*chunk, strict=True)
            angle = None
            if left:
                scalars = _scalar_angles(gates, sample)
                if scalars is not None:
                    angle = scalars[:, None].expand(-1, bsz)
                else:
                    rows = []
                    for gate in gates:
                        row = parameter_tensor(
                            gate.name,
                            gate.params,
                            bsz=bsz,
                            device=sample.device,
                            complex_dtype=sample.dtype,
                        )
                        if row is None:
                            raise ValueError(f"Gate {gate.name!r} requires parameters.")
                        rows.append(row)
                    angle = torch.cat(rows)
            packed = torch.cat([local_tensors[w] for w in wires])
            result = apply_pauli_product_site(
                packed, gates[0], left=left, packed_angle=angle
            )
            local_tensors.update(zip(wires, torch.split(result, bsz), strict=True))
            del packed, result


def _rotation_column(
    gates: Sequence[Instruction], reference: torch.Tensor
) -> torch.Tensor:
    name = gates[0].name
    builder = _ROTATIONS[name]
    bsz = reference.shape[0]
    if gate_matrices.gate_entry(name) is builder:
        values = _scalar_angles(gates, reference)
        if values is not None:
            return builder(values[:, None]).unsqueeze(1).expand(-1, bsz, -1, -1)
    return _packed_instruction_matrices(
        gates, bsz=bsz, device=reference.device, dtype=reference.dtype
    )


def _apply_mixed_rotation_shapes(
    groups: dict[tuple[tuple[int, ...], tuple[str, ...]], list[int]],
    sequences: dict[int, list[Instruction]],
    sites: dict[int, torch.Tensor],
    max_bytes: int,
    packed_singles: set[int],
) -> bool:
    """Build one column across equal gate sequences with unequal bonds."""
    sample = sites[next(iter(sequences))]
    signature = next(iter(groups))[1]
    size = 0
    for (_, names), indices in groups.items():
        first = sites[indices[0]]
        if (
            names != signature
            or first.shape[0] != sample.shape[0]
            or first.dtype != sample.dtype
            or first.device != sample.device
        ):
            return False
        size += (
            len(indices) * (first.numel() + 4 * first.shape[0]) * first.element_size()
        )
        if size > max_bytes:
            return False
    ordered = [q for indices in groups.values() for q in indices]
    # A singleton uses the same (batch, physical, left * right) contraction
    # as the one-site einsum. Keep that layout between successive columns.
    blocks = [
        (
            torch.stack([sites[q] for q in indices])
            if len(indices) > 1 or indices[0] in packed_singles
            else sites[indices[0]].transpose(1, 2).flatten(2)
        )
        for indices in groups.values()
    ]
    for column in zip(*(sequences[q] for q in ordered), strict=True):
        matrices = _rotation_column(column, sample)
        offset = 0
        for i, block in enumerate(blocks):
            if block.ndim == 3:
                blocks[i] = torch.bmm(matrices[offset], block)
                offset += 1
            else:
                end = offset + block.shape[0]
                blocks[i] = torch.matmul(matrices[offset:end].unsqueeze(2), block)
                offset = end
        del matrices, block
    for indices, result in zip(groups.values(), blocks, strict=True):
        if result.ndim == 3:
            q = indices[0]
            batch, left, physical, right = sites[q].shape
            sites[q] = result.reshape(batch, physical, left, right).transpose(1, 2)
        else:
            sites.update(zip(indices, result.unbind(0), strict=True))
    return True


def apply_local_rotation_run(
    instructions: Sequence[Instruction],
    local_tensors: dict[int, torch.Tensor],
    *,
    max_bytes: int,
    dimensions: Sequence[int] | None = None,
) -> tuple[int, bool]:
    """Execute independent local rotation sequences in bounded shape buckets."""
    by_wire: dict[int, list[Instruction]] = {}
    count = 0
    for gate in instructions:
        wire = int(gate.wires[0])
        if wire in local_tensors:
            by_wire.setdefault(wire, []).append(gate)
            count += 1
    groups: dict[tuple[tuple[int, ...], tuple[str, ...]], list[int]] = {}
    for wire, gates in by_wire.items():
        signature = (tuple(local_tensors[wire].shape), tuple(g.name for g in gates))
        groups.setdefault(signature, []).append(wire)
    # A group split across ranks can leave a single local site. Match the
    # unsharded contraction layout to avoid amplifying roundoff at later SVDs.
    packed_singles: set[int] = set()
    if dimensions is not None and any(len(g) == 1 for g in groups.values()):
        remote: dict[int, list[str]] = {}
        for gate in instructions:
            q = gate.wires[0]
            if q not in local_tensors:
                remote.setdefault(q, []).append(gate.name)
        for q, names in remote.items():
            shape = (1, dimensions[q], 2, dimensions[q + 1])
            peers = groups.get((shape, tuple(names)))
            if peers and len(peers) == 1:
                packed_singles.add(peers[0])
    if len(groups) > 1 and _apply_mixed_rotation_shapes(
        groups, by_wire, local_tensors, max_bytes, packed_singles
    ):
        return count, True
    batched = False
    for wires in groups.values():
        sample = local_tensors[wires[0]]
        capacity = max(
            1,
            max_bytes
            // ((sample.numel() + 4 * sample.shape[0]) * sample.element_size()),
        )
        for start in range(0, len(wires), capacity):
            chunk = wires[start : start + capacity]
            if len(chunk) == 1 and (chunk[0] not in packed_singles or capacity == 1):
                wire = chunk[0]
                tensor = local_tensors[wire]
                for gate in by_wire[wire]:
                    matrix = instruction_matrix_for_mps(
                        gate,
                        bsz=tensor.shape[0],
                        device=tensor.device,
                        dtype=tensor.dtype,
                    )
                    tensor = apply_one_mps_tensor(tensor, matrix)
                local_tensors[wire] = tensor
                continue
            batched = True
            packed = torch.stack([local_tensors[wire] for wire in chunk])
            for column in zip(*(by_wire[wire] for wire in chunk), strict=True):
                matrices = _rotation_column(column, sample)
                packed = torch.matmul(matrices.unsqueeze(2), packed)
                del matrices
            local_tensors.update(zip(chunk, packed.unbind(0), strict=True))
    return count, batched


def _packed_instruction_matrices(
    instructions: Sequence[Instruction],
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    rotations = packed_rotation_matrices(
        instructions, bsz=bsz, device=device, dtype=dtype
    )
    if rotations is not None:
        return rotations.contiguous()
    matrices = []
    for instruction in instructions:
        matrix = instruction_matrix_for_mps(
            instruction,
            bsz=bsz,
            device=device,
            dtype=dtype,
        )
        matrices.append(matrix.expand(bsz, -1, -1) if matrix.ndim == 2 else matrix)
    return torch.stack(matrices)


def apply_compiled_mps_one_site_bucket(
    instructions: Sequence[Instruction],
    tensors: Sequence[torch.Tensor],
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    compiled: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Apply one equal-shape bucket of independent one-site instructions."""

    if any(instruction.name != "ry" for instruction in instructions):
        raise ValueError("compiled one-site MPS buckets support only RY instructions")
    return apply_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=bsz,
        device=device,
        dtype=dtype,
        compile_ry=compiled,
    )


def apply_mps_one_site_bucket(
    instructions: Sequence[Instruction],
    tensors: Sequence[torch.Tensor],
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    compile_ry: bool,
) -> tuple[torch.Tensor, ...]:
    """Apply independent one-site instructions, compiling homogeneous RY buckets."""

    if not instructions or len(instructions) != len(tensors):
        raise ValueError(
            "one-site instructions and tensors must be non-empty and equal"
        )
    matrices = _packed_instruction_matrices(
        instructions,
        bsz=bsz,
        device=device,
        dtype=dtype,
    )
    if all(instruction.name == "ry" for instruction in instructions):
        packed = torch.stack(tuple(tensors))
        return tuple(apply_ry_bucket(packed, matrices, compiled=compile_ry).unbind(0))
    first = tensors[0]
    if not all(
        tensor.shape == first.shape
        and tensor.dtype == first.dtype
        and tensor.device == first.device
        for tensor in tensors[1:]
    ):
        # Preserve the helper's original per-site contract for callers that do
        # not pre-group tensors by shape, dtype, and device.
        return tuple(
            apply_one_mps_tensor(tensor, matrix)
            for tensor, matrix in zip(tensors, matrices.unbind(0), strict=True)
        )
    packed = torch.stack(tuple(tensors))
    matrices = matrices.to(device=packed.device, dtype=packed.dtype)
    # Each site tensor is [batch, left, physical, right]. Insert a singleton
    # before the physical matrix and broadcast over the left bond so one
    # matmul contracts every equal-shape site in the bucket.
    return tuple(torch.matmul(matrices.unsqueeze(2), packed).unbind(0))


def contract_mps_two_site_bucket(
    instructions: Sequence[Instruction],
    left_tensors: Sequence[torch.Tensor],
    right_tensors: Sequence[torch.Tensor],
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    compiled: bool,
) -> torch.Tensor:
    """Contract independent equal-shape two-site instructions without splitting."""

    size = len(instructions)
    if size == 0 or len(left_tensors) != size or len(right_tensors) != size:
        raise ValueError(
            "two-site instructions and tensor pairs must be non-empty and equal"
        )
    matrices = _packed_instruction_matrices(
        instructions,
        bsz=bsz,
        device=device,
        dtype=dtype,
    )
    return apply_two_site_gate_contraction_bucket(
        torch.stack(tuple(left_tensors)),
        torch.stack(tuple(right_tensors)),
        matrices,
        compiled=compiled,
    )


def apply_compiled_mps_two_site_bucket(
    instructions: Sequence[Instruction],
    left_tensors: Sequence[torch.Tensor],
    right_tensors: Sequence[torch.Tensor],
    config: MPSConfig,
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    isolate_factorizations: bool,
    svd_driver: str | None,
    compiled: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor, MpsSplitInfo], ...]:
    """Contract and factorize one equal-shape bucket of two-site instructions."""

    pairs = contract_mps_two_site_bucket(
        instructions,
        left_tensors,
        right_tensors,
        bsz=bsz,
        device=device,
        dtype=dtype,
        compiled=compiled,
    )
    if isolate_factorizations:
        return tuple(
            _split_pair_matrix(
                pair,
                left_dim=left_tensors[0].shape[1],
                right_dim=right_tensors[0].shape[-1],
                config=config,
            )
            for pair in pairs
        )
    return _split_pair_matrix_bucket(
        pairs,
        left_dim=left_tensors[0].shape[1],
        right_dim=right_tensors[0].shape[-1],
        config=config,
        svd_driver=svd_driver,
    )


__all__ = (
    "apply_compiled_mps_one_site_bucket",
    "apply_compiled_mps_two_site_bucket",
    "apply_mps_one_site_bucket",
    "apply_local_rotation_run",
    "contract_mps_two_site_bucket",
)
