"""Local density evolution with ordered row and column targets."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from flagquantum.core.operators.embedding import _validate_qubits
from flagquantum.simulation.density_matrix.dispatch import (
    _density_bmm,
    _local_density_launcher,
)


def _local_operator(
    rho: torch.Tensor, matrix: torch.Tensor, width: int
) -> torch.Tensor:
    matrix = torch.as_tensor(matrix, dtype=rho.dtype, device=rho.device)
    if matrix.ndim not in (2, 3) or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError("operator matrix must be square")
    if matrix.shape[-1] != width:
        raise ValueError("operator dimension does not match the target qubits")
    if matrix.ndim == 3 and matrix.shape[0] not in (1, rho.shape[0]):
        raise ValueError("operator and density matrix batch sizes do not match")
    return matrix.expand(rho.shape[0], -1, -1)


def _local_density(
    rho: torch.Tensor,
    operators: Sequence[torch.Tensor],
    qubits: Sequence[int],
    n_qubits: int,
    *,
    channel: bool,
    reuse: bool = False,
) -> torch.Tensor:
    """Pack targets once per channel and share spectator axes across Kraus terms."""
    targets: tuple[int, ...]
    if (
        type(qubits) is tuple
        and len(qubits) == 1
        and type(qubits[0]) is int
        and 0 <= qubits[0] < n_qubits
    ):
        targets = qubits
    else:
        targets = _validate_qubits(qubits, n_qubits)
        if len(set(targets)) != len(targets):
            raise ValueError("density operator targets must be unique")
    dimension = 1 << n_qubits
    if rho.ndim != 3 or rho.shape[1:] != (dimension, dimension):
        raise ValueError("density matrix dimension does not match n_qubits")
    batch = rho.shape[0]
    width = 1 << len(targets)
    if (
        rho.is_cuda
        and rho.dtype in (torch.complex64, torch.complex128)
        and width in (2, 4)
        and 1 <= len(operators) <= (4 if width == 2 else 2)
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    ):
        needs_backward = torch.is_grad_enabled() and (
            rho.requires_grad
            or any(getattr(m, "requires_grad", False) for m in operators)
        )
        launch = _local_density_launcher(
            rho.device.type,
            "complex128" if rho.dtype == torch.complex128 else "complex64",
            needs_backward,
        )
        if launch is not None:
            result = launch(rho, tuple(operators), targets, reuse=reuse)
            if result is not None:
                return result
    rest = tuple(q for q in range(n_qubits) if q not in targets)
    # [batch, target rows, target columns, spectators]
    order = (0,) + tuple(
        offset + q
        for group in (targets, rest)
        for offset in (1, 1 + n_qubits)
        for q in group
    )
    shape = (batch,) + (2,) * (2 * n_qubits)
    axes = rho.reshape(shape).permute(order)
    packed = axes.reshape(batch, width, width, 4 ** len(rest))
    total = None
    finite = None
    for matrix in operators:
        op = _local_operator(rho, matrix, width)
        sparse = channel and _constant_sparse(op)
        if sparse and finite is None:
            finite = bool(torch.all(torch.isfinite(packed)))
        term = (
            _sparse_product(packed, op)
            if sparse and finite
            else _dense_product(packed, op)
        )
        total = term if total is None else total + term
    assert total is not None
    inverse = tuple(order.index(i) for i in range(len(order)))
    return total.reshape(shape).permute(inverse).reshape_as(rho)


def _constant_sparse(op: torch.Tensor) -> bool:
    """Trainable zeros need dense derivatives, even for a diagonal operator."""
    return (
        op.device.type == "cpu"
        and op.dtype in (torch.complex64, torch.complex128)
        and not op.requires_grad
        and bool(torch.all(torch.count_nonzero(op, dim=-1) <= 1))
        and bool(torch.all(torch.isfinite(op)))
    )


def _sparse_product(packed: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
    indices = op.abs().argmax(dim=-1)
    coefficients = op.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
    # One gather selects both target indices for each spectator block.
    pairs = indices.unsqueeze(2) * op.shape[-1] + indices.unsqueeze(1)
    blocks = packed.flatten(1, 2)
    selected = blocks.gather(
        1, pairs.flatten(1).unsqueeze(-1).expand_as(blocks)
    ).reshape_as(packed)
    # Matrix-first multiplication on both axes preserves source rounding.
    left = coefficients[:, :, None, None] * selected
    return coefficients.conj()[:, None, :, None] * left


def _dense_product(packed: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
    """Contract target rows and columns in O(2**k * 4**n) per batch row."""
    left = _density_bmm(op, packed.flatten(2))
    if packed.shape[-1] == 1:
        # Full-width operators retain the original complex product order.
        return _density_bmm(left, op.mH).reshape_as(packed)
    columns = left.reshape_as(packed).transpose(1, 2).flatten(2)
    return _density_bmm(op.conj(), columns).reshape_as(packed).transpose(1, 2)
