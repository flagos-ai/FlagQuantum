"""First-order reverse mode for probabilities in packed Hermitian storage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from torch.autograd.function import once_differentiable

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.simulation.density_matrix.dispatch import _packed_density_launcher

from .replay import _freeze, _Rotation, _rotation_matrices, _validate_static

_Step = tuple[tuple[int, ...], torch.Tensor, int | None]


def _inner(a: torch.Tensor, b: torch.Tensor, diag: torch.Tensor) -> torch.Tensor:
    """Full real Frobenius product, counting off-diagonal entries twice."""
    x = torch.view_as_real(a).flatten()
    y = torch.view_as_real(b).flatten()
    sums = [
        torch.dot(i, j)
        for i, j in zip(torch.split(x, 1 << 26), torch.split(y, 1 << 26), strict=True)
    ]
    return 2 * torch.stack(sums).sum() - torch.dot(a[diag].real, b[diag].real)


class _PackedProbabilities(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        angles: torch.Tensor,
        steps: tuple[_Step, ...],
        names: tuple[str, ...],
        n: int,
    ) -> torch.Tensor:
        launch = _packed_density_launcher(requires_backward=True)
        if launch is None:
            raise RuntimeError("packed gradients require the CUDA Triton kernel")
        dim = 1 << n
        data = torch.zeros(
            dim * (dim + 1) // 2, device=angles.device, dtype=torch.complex64
        )
        data[0].fill_(1)
        for wires, ops, _ in steps:
            launch(data, ops, wires, n)
        indices = torch.arange(dim, device=angles.device)
        diag = indices * (indices + 3) // 2
        ctx.save_for_backward(angles, diag)
        ctx.program = (steps, names, n, launch)
        return data[diag].real.contiguous()

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, upstream: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        angles, diag = ctx.saved_tensors
        steps, names, n, launch = ctx.program
        dim = 1 << n
        effect = torch.zeros(
            dim * (dim + 1) // 2, device=angles.device, dtype=torch.complex64
        )
        effect[diag] = upstream.to(torch.complex64)
        scratch = torch.empty_like(effect)
        shifted = _rotation_matrices(
            angles[:, None] + angles.new_tensor([torch.pi / 2, -torch.pi / 2]), names
        )
        gradient = torch.empty_like(angles)
        for pos in reversed(range(len(steps))):
            wires, ops, slot = steps[pos]
            if slot is not None:
                # Recreate just this gate's input. The shifted difference is
                # the derivative of a Pauli rotation channel at fixed input.
                scratch.zero_()
                scratch[0].fill_(1)
                for targets, matrices, _ in steps[:pos]:
                    launch(scratch, matrices, targets, n)
                launch(scratch, shifted[slot].contiguous(), wires, n, difference=True)
                gradient[slot] = _inner(effect, scratch, diag)
                if not any(s is not None for _, _, s in steps[:pos]):
                    break
            launch(effect, ops.mH.resolve_conj().contiguous(), wires, n)
        return gradient, None, None, None


def packed_probabilities(
    ir: CircuitIR, angles: torch.Tensor, *, parameter_indices: Sequence[int]
) -> torch.Tensor:
    """Return differentiable probabilities for a static circuit with RX/RY/RZ slots.

    Backward uses two triangles and recomputes prefixes. It supports first
    derivatives of the angle vector only. Other gates and channels are fixed.
    """
    _, slots, names = _validate_static(ir, angles.device, 1, parameter_indices)
    if not slots or angles.shape != (len(slots),) or angles.dtype != torch.float32:
        raise ValueError("expected one CUDA float32 angle per parameter slot")
    if not 1 <= ir.n_wires <= 16:
        raise ValueError("packed training supports 1 to 16 wires")
    entries = _freeze(ir, angles.device, 1, slots)
    with torch.no_grad():
        rotations = _rotation_matrices(angles[:, None], names)
        steps: list[_Step] = []
        for entry in entries:
            if isinstance(entry, _Rotation):
                steps.append(
                    (entry.wire, rotations[entry.slot].contiguous(), entry.slot)
                )
            else:
                assert isinstance(entry, tuple)
                _, wires, gates = entry
                if len(wires) not in (1, 2) or len(gates) > (
                    4 if len(wires) == 1 else 2
                ):
                    raise ValueError("unsupported packed training operation")
                width = 1 << len(wires)
                steps.append(
                    (wires, torch.stack([m.reshape(width, width) for m in gates]), None)
                )
    return cast(
        torch.Tensor,
        _PackedProbabilities.apply(  # type: ignore[no-untyped-call]
            angles, tuple(steps), names, ir.n_wires
        ),
    )
