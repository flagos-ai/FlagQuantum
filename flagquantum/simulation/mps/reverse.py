"""Rank-local numerical primitives for MPS reverse mode."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from flagquantum.core.ir.circuit import Instruction

from ..gate_matrix import parameter_tensor
from .factorization import _split_pair_matrix, _split_pair_matrix_bucket
from .models import MPSConfig, MpsSplitInfo


def factor_mps_reverse_pair(
    pair_matrix: torch.Tensor,
    *,
    left_dim: int,
    right_dim: int,
    config: MPSConfig,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    MpsSplitInfo,
]:
    """Create the differentiable pair leaf and its MPS factorization."""

    with torch.enable_grad():
        pair_leaf = pair_matrix.detach().requires_grad_(True)
        left, right, info = _split_pair_matrix(
            pair_leaf,
            left_dim=left_dim,
            right_dim=right_dim,
            config=config,
        )
    return pair_leaf, left, right, info.copy()


def factor_mps_reverse_pair_bucket(
    pair_matrices: torch.Tensor,
    *,
    left_dim: int,
    right_dim: int,
    config: MPSConfig,
    batched_truncated_split: bool,
) -> tuple[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        MpsSplitInfo,
    ],
    ...,
]:
    """Factor a bucket while preserving the selected reverse gradient path."""

    if pair_matrices.ndim != 4 or int(pair_matrices.shape[0]) < 1:
        raise ValueError(
            "reverse factorization bucket must have shape [pairs,batch,rows,columns]"
        )
    if not batched_truncated_split:
        return tuple(
            factor_mps_reverse_pair(
                pair,
                left_dim=left_dim,
                right_dim=right_dim,
                config=config,
            )
            for pair in pair_matrices
        )

    splits = _split_pair_matrix_bucket(
        pair_matrices.detach(),
        left_dim=left_dim,
        right_dim=right_dim,
        config=config,
    )
    outputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, MpsSplitInfo]] = []
    for pair, (batched_left, _, raw_info) in zip(pair_matrices, splits, strict=True):
        after_left = batched_left.detach()
        retained_rank = int(after_left.shape[-1])
        retained_u = after_left.reshape(int(pair.shape[0]), left_dim * 2, retained_rank)
        with torch.enable_grad():
            pair_leaf = pair.detach().requires_grad_(True)
            after_right = torch.matmul(
                torch.conj(retained_u).transpose(-2, -1), pair_leaf
            ).reshape(int(pair.shape[0]), retained_rank, 2, right_dim)
        info: MpsSplitInfo = {
            **raw_info,
            "gradient_method": "projected_stop_subspace",
        }
        outputs.append((pair_leaf, after_left, after_right, info))
    return tuple(outputs)


def project_mps_adjoint(
    value: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Project a stale truncated-bond adjoint onto the current tensor shape."""

    if tuple(value.shape) == tuple(target.shape):
        return value
    if value.ndim != target.ndim or value.shape[0] != target.shape[0]:
        raise ValueError(
            "MPS reverse adjoint rank/batch mismatch: "
            f"adjoint={tuple(value.shape)} output={tuple(target.shape)}"
        )
    projected = torch.zeros_like(target)
    slices = tuple(
        slice(0, min(int(source), int(destination)))
        for source, destination in zip(value.shape, target.shape, strict=True)
    )
    projected[slices] = value[slices]
    return projected


def mps_rxx_saved_vjp(
    instructions: Sequence[Instruction],
    inputs: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    pairs: Sequence[torch.Tensor],
    pair_adjoints: Sequence[torch.Tensor],
) -> tuple[torch.Tensor | None, ...] | None:
    """Differentiate saved RXX outputs without replaying the bond contraction."""
    if not parameters or any(
        gate.name != "rxx" or gate.matrix is not None for gate in instructions
    ):
        return None
    first = pairs[0]
    batch, rows, cols = first.shape
    angles = []
    for gate in instructions:
        angle = parameter_tensor(
            "rxx",
            gate.params,
            bsz=batch,
            device=first.device,
            complex_dtype=first.dtype,
        )
        if angle is None:
            return None
        angles.append(angle)
    theta = torch.stack(angles)
    if not theta.requires_grad:
        return None

    def pack(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        return tensors[0] if len(tensors) == 1 else torch.cat(tuple(tensors), dim=0)

    with torch.no_grad():
        # Y = exp(-i theta XX/2) L R. XX reverses the four physical
        # indices while leaving the two external bonds in place.
        shape = (-1, rows // 2, 4, cols // 2)
        grad = pack(pair_adjoints).reshape(shape)
        output = pack(pairs).reshape(shape)
        angle_grad = (grad.conj() * output.flip(2)).imag.sum((1, 2, 3)) * 0.5
        half = theta.reshape(-1, 1, 1, 1) * 0.5
        contracted = (half.cos() * grad + (1j * half.sin()) * grad.flip(2)).reshape(
            -1, rows, cols
        )
        left = pack(inputs[::2]).reshape(-1, rows, inputs[0].shape[-1])
        right = pack(inputs[1::2]).reshape(-1, inputs[1].shape[1], cols)
        dl = torch.bmm(contracted, right.mH).reshape(-1, *inputs[0].shape)
        dr = torch.bmm(left.mH, contracted).reshape(-1, *inputs[1].shape)
    # Preserve shared parameters, differentiable expressions and broadcast
    # reductions through the same parameter conversion as forward execution.
    parameter_grads = torch.autograd.grad(
        theta,
        tuple(parameters),
        grad_outputs=angle_grad.reshape_as(theta),
        allow_unused=True,
        retain_graph=True,
    )
    return (
        tuple(t for pair in zip(dl.unbind(), dr.unbind(), strict=True) for t in pair)
        + parameter_grads
    )


def mps_vjp(
    outputs: Sequence[torch.Tensor],
    inputs: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    output_adjoints: Sequence[torch.Tensor],
) -> tuple[torch.Tensor | None, ...]:
    """Evaluate one rank-local MPS vector-Jacobian product."""

    if len(outputs) != len(output_adjoints):
        raise ValueError("MPS outputs and output adjoints must have equal arity")
    differentiable = tuple(
        (output, project_mps_adjoint(adjoint, output))
        for output, adjoint in zip(outputs, output_adjoints, strict=True)
        if output.requires_grad
    )
    if not differentiable:
        raise ValueError("MPS VJP has no differentiable output")
    return torch.autograd.grad(
        tuple(item[0] for item in differentiable),
        tuple(inputs) + tuple(parameters),
        grad_outputs=tuple(item[1] for item in differentiable),
        allow_unused=True,
        retain_graph=True,
    )


__all__ = (
    "factor_mps_reverse_pair",
    "factor_mps_reverse_pair_bucket",
    "mps_rxx_saved_vjp",
    "mps_vjp",
    "project_mps_adjoint",
)
