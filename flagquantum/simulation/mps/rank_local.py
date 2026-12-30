"""Pure tensor operations shared by all MPS executor entry points."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from flagquantum.core.ir.circuit import Instruction

from ..gate_matrix import gate_matrix, parameter_tensor
from ._profiling import record_function
from .factorization import _project_through_frozen_subspace, _split_pair_matrix
from .models import MPSConfig, MpsSplitInfo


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


def _apply_shared_gate(tensor: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply one gate to all samples and exterior bonds in a single product."""
    batch, left, physical, right = tensor.shape
    columns = tensor.permute(2, 0, 1, 3).reshape(1, physical, batch * left * right)
    output = torch.bmm(matrix.unsqueeze(0), columns)
    return output.reshape(matrix.shape[0], batch, left, right).permute(1, 2, 0, 3)


def apply_one_mps_tensor(tensor: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    matrix = matrix.to(device=tensor.device, dtype=tensor.dtype)
    if matrix.ndim == 2:
        return _apply_shared_gate(tensor, matrix)
    return torch.einsum("bpq,blqr->blpr", matrix, tensor)


def apply_pauli_product_site(
    site: torch.Tensor,
    instruction: Instruction,
    *,
    left: bool,
    packed_angle: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply one side of a + b P⊗P, storing the term index on the bond."""
    name = instruction.name
    if name == "rxx":
        rotated = site.flip(2)
    elif name == "ryy":
        zero, one = site.unbind(2)
        rotated = torch.stack((-1j * one, 1j * zero), dim=2)
    elif name == "rzz":
        zero, one = site.unbind(2)
        rotated = torch.stack((zero, -one), dim=2)
    else:
        raise ValueError("expected an XX, YY or ZZ rotation")
    if not left:
        return torch.cat((site, rotated), dim=1)
    angle = (
        packed_angle
        if packed_angle is not None
        else parameter_tensor(
            name,
            instruction.params,
            bsz=site.shape[0],
            device=site.device,
            complex_dtype=site.dtype,
        )
    )
    if angle is None:
        raise ValueError(f"Gate {name!r} requires parameters.")
    half = angle * 0.5
    a, b = half.cos(), -1j * half.sin()
    return torch.cat(
        (a.reshape(-1, 1, 1, 1) * site, b.reshape(-1, 1, 1, 1) * rotated), dim=3
    )


def _contract_pair_matrix(
    left: torch.Tensor,
    right: torch.Tensor,
    matrix: torch.Tensor,
    *,
    reverse: bool,
) -> torch.Tensor:
    matrix = matrix.to(device=left.device, dtype=left.dtype)
    # Flatten only adjacent axes. A unit bond uses a broadcast product
    # in einsum, so keep that path and its gradient accumulation order.
    if (
        left.shape[-1] > 1
        and left.shape[0] == right.shape[0]
        and left.shape[-1] == right.shape[1]
    ):
        theta = torch.bmm(left.flatten(1, 2), right.flatten(2, 3)).reshape(
            left.shape[0], left.shape[1], 2, 2, right.shape[3]
        )
    else:
        theta = torch.einsum("blsm,bmtr->blstr", left, right)
    if matrix.shape == (1, 4, 1):
        # Packed ZZ phases commute with operand exchange. The physical
        # pair is contiguous in the contraction output, including batch one.
        batch, outer, _, _, last = theta.shape
        return (theta.reshape(batch, outer, 4, last) * matrix).reshape(
            batch, 2 * outer, 2 * last
        )
    if reverse:
        theta = theta.transpose(2, 3)
    theta = theta.reshape(left.shape[0], left.shape[1], 4, right.shape[3])
    if matrix.ndim == 2:
        theta = _apply_shared_gate(theta, matrix)
    else:
        theta = torch.einsum("bij,bljr->blir", matrix, theta)
    theta = theta.reshape(left.shape[0], left.shape[1], 2, 2, right.shape[3])
    if reverse:
        theta = theta.transpose(2, 3)
    bsz, left_dim, _, _, right_dim = theta.shape
    return theta.reshape(bsz, left_dim * 2, 2 * right_dim)


def replay_projected_pair(
    instruction: Instruction,
    inputs: Sequence[torch.Tensor],
    basis: torch.Tensor,
    config: MPSConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebuild the differentiable right factor using the actual forward basis."""
    left, right = inputs
    matrix = instruction_matrix_for_mps(
        instruction, bsz=left.shape[0], device=left.device, dtype=left.dtype
    )
    pair = _contract_pair_matrix(
        left,
        right,
        matrix,
        reverse=int(instruction.wires[0]) > int(instruction.wires[1]),
    )
    retained = basis.detach()
    projected = _project_through_frozen_subspace(
        retained.flatten(1, 2), pair, config=config
    )
    return retained, projected.reshape(
        left.shape[0], retained.shape[3], 2, right.shape[3]
    )


def apply_two_mps_tensors_with_info(
    left: torch.Tensor,
    right: torch.Tensor,
    matrix: torch.Tensor,
    config: MPSConfig,
    *,
    reverse: bool = False,
    weights_left: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]:
    with record_function("flagquantum::mps::two_site_split"):
        pair_matrix = _contract_pair_matrix(left, right, matrix, reverse=reverse)
        left_dim, right_dim = left.shape[1], right.shape[3]
        if weights_left:
            # Factor M.T = Q R so M = R.T Q.T has orthonormal rows
            # on the right, including for complex-valued sites.
            basis, weighted, info = _split_pair_matrix(
                pair_matrix.transpose(1, 2),
                left_dim=right_dim,
                right_dim=left_dim,
                config=config,
            )
            batch = pair_matrix.shape[0]
            return (
                weighted.flatten(2)
                .transpose(1, 2)
                .contiguous()
                .reshape(batch, left_dim, 2, -1),
                basis.flatten(1, 2)
                .transpose(1, 2)
                .contiguous()
                .reshape(batch, -1, 2, right_dim),
                info,
            )
        return _split_pair_matrix(
            pair_matrix,
            left_dim=left_dim,
            right_dim=right_dim,
            config=config,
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


def identity_gauge_site(reference: torch.Tensor, *, left: bool) -> torch.Tensor:
    """Reconstruct the gauge of a complete untruncated axis."""
    outer = reference.shape[1 if left else -1]
    rank = 2 * outer
    shape = (1, outer, 2, rank) if left else (1, rank, 2, outer)
    return torch.eye(rank, device=reference.device, dtype=reference.dtype).reshape(
        shape
    )


def identity_gauge_weight(
    instruction: Instruction,
    left: torch.Tensor,
    right: torch.Tensor,
    matrix: torch.Tensor | None,
) -> torch.Tensor:
    """Return only the weighted site when the peer constructs the identity."""
    if matrix is None:
        matrix = instruction_matrix_for_mps(
            instruction, bsz=1, device=left.device, dtype=left.dtype
        )
    pair = _contract_pair_matrix(
        left, right, matrix, reverse=instruction.wires[0] > instruction.wires[1]
    )
    _, rows, cols = pair.shape
    if rows <= cols:
        return pair.reshape(1, rows, 2, cols // 2)
    return pair.reshape(1, rows // 2, 2, cols)


def apply_rank_local_mps_instruction(
    instruction: Instruction,
    tensors: Sequence[torch.Tensor],
    config: MPSConfig,
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    matrix: torch.Tensor | None = None,
    identity: bool = False,
    weights_left: bool = False,
) -> tuple[tuple[torch.Tensor, ...], MpsSplitInfo | None]:
    """Apply one already-routed instruction to its rank-local site tensors."""

    if len(tensors) != len(instruction.wires):
        raise ValueError(
            "instruction wires and rank-local tensors must have equal arity"
        )
    if matrix is None:
        matrix = instruction_matrix_for_mps(
            instruction,
            bsz=bsz,
            device=device,
            dtype=dtype,
        )
    if len(tensors) == 1:
        return (apply_one_mps_tensor(tensors[0], matrix),), None
    if identity and len(tensors) == 2:
        pair = _contract_pair_matrix(
            tensors[0],
            tensors[1],
            matrix,
            reverse=instruction.wires[0] > instruction.wires[1],
        )
        batch, rows, cols = pair.shape
        rank = min(rows, cols)
        if (
            batch != 1
            or pair.requires_grad
            or config.cutoff
            or (config.max_bond is not None and rank > config.max_bond)
        ):
            raise ValueError("identity gauges require a single exact inference split")
        # The smaller axis spans the whole thin bond. Its identity and
        # the contracted pair give an exact split without a basis change.
        eye = torch.eye(rank, dtype=pair.dtype, device=pair.device)
        a, b = (eye, pair) if rows <= cols else (pair, eye)
        return (a.reshape(1, rows // 2, 2, rank), b.reshape(1, rank, 2, cols // 2)), {
            "method": "identity_left_gauge" if rows <= cols else "identity_right_gauge",
            "rank": rank,
            "original_rank": rank,
            "discarded_weight": 0.0,
        }
    if len(tensors) == 2:
        left, right, split_info = apply_two_mps_tensors_with_info(
            tensors[0],
            tensors[1],
            matrix,
            config,
            weights_left=weights_left,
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
    "identity_gauge_site",
    "identity_gauge_weight",
    "tensor_nbytes",
)
