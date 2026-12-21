"""Catalog dispatch for exact local MPS rotation training."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from ..gate_matrix import _PARAMETER_BATCH_WINDOW
from ..kernels.catalog import KernelRequest
from ..kernels.dispatch import _load_cataloged_tensor_kernel, _select_cataloged_kernel
from ..matrices import ry_mat, rz_mat
from .training_policy import cuda_stream_is_capturing

if TYPE_CHECKING:
    from ...core.ir.circuit import Instruction
    from .models import CompiledMPSProgram
    from .state import MPSState


@lru_cache(maxsize=1)
def _training_launcher() -> Callable[..., torch.Tensor]:
    request = KernelRequest(
        semantic_id="mps.gates.ry_rz.local",
        device="cuda",
        dtype="float32",
        layout="mps_rotation_angles",
        direction="forward",
        addressing=("local",),
        providers=("triton",),
    )
    selected = _select_cataloged_kernel(
        request, preferred_id="FQKI-TRITON-MPS-012-A", requires_backward=True
    )
    if selected is None:
        raise RuntimeError("No cataloged differentiable MPS rotation kernel")
    return _load_cataloged_tensor_kernel(selected)


def _bound_angle(
    gate: Instruction, bindings: tuple[torch.Tensor, ...] | None
) -> object:
    slots = getattr(gate, "parameter_slots", ())
    if bindings is not None and slots:
        if slots[0] < 0:
            return None
        return bindings[slots[0]]
    return gate.params.get("theta")


def _training_rotations(
    instructions: tuple[Instruction, ...],
    program: CompiledMPSProgram,
    mps: MPSState,
    mode: str,
    parameter_bindings: tuple[torch.Tensor, ...] | None = None,
) -> dict[int, torch.Tensor]:
    """Reuse each angle's autograd edge, including shared and broadcast angles."""
    config = mps.config
    if (
        mps.device.type != "cuda"
        or mps.dtype != torch.complex64
        or not torch.is_grad_enabled()
        or (
            config.truncated_gradient != "projected_stop_subspace"
            and (
                config.cutoff > 0
                or (
                    config.max_bond is not None
                    and int(config.max_bond).bit_length() <= mps.n_qubits // 2
                )
            )
        )
        or _PARAMETER_BATCH_WINDOW.get() is not None
        or cuda_stream_is_capturing(mps.device)
    ):
        return {}
    indices = []
    columns: list[torch.Tensor] = []
    for op in program.operations:
        if op.kind != "fused_one" or len(op.instruction_indices) != 2:
            continue
        first, second = op.instruction_indices
        y, z = instructions[first], instructions[second]
        if (y.name, z.name) != ("ry", "rz") or any(
            g.matrix is not None
            or g.metadata
            or len(getattr(g, "parameter_slots", ())) > 1
            or len(g.params) != 1
            for g in (y, z)
        ):
            continue
        # Compiled Module instructions bind fresh tensors on each execution.
        a, b = (_bound_angle(g, parameter_bindings) for g in (y, z))
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            continue
        if not all(
            t.device == mps.device
            and t.dtype == torch.float32
            and t.ndim <= 1
            and t.numel() in (1, mps.bsz)
            for t in (a, b)
        ):
            continue
        if not (a.requires_grad or b.requires_grad):
            continue
        indices.append(first)
        columns.extend(
            t if t.shape == (mps.bsz,) else t.expand(mps.bsz) for t in (a, b)
        )
    if not indices or len(columns) * mps.bsz >= 2**29:
        return {}
    angles = torch.stack(columns).view(-1, 2, mps.bsz).transpose(1, 2)
    with torch.profiler.record_function("flagquantum::mps::training_rotations"):
        if mode == "torch":
            # Preserve the primitive operations and VJP order for optimizers
            # that amplify rounding differences in near-zero gradients.
            rows = angles.reshape(-1, 2)
            matrices = torch.bmm(rz_mat(rows[:, 1:]), ry_mat(rows[:, :1])).reshape(
                -1, mps.bsz, 2, 2
            )
        else:
            matrices = _training_launcher()(angles)
    return dict(zip(indices, matrices.unbind(), strict=True))
