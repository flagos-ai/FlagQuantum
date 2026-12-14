"""Apply wide CPU CX sequences with one reusable temporary buffer."""

from collections.abc import Sequence

import torch

from .cpu_workspace import CPUStateWorkspace


def try_apply_buffered_cpu_cx_sequence(
    state: torch.Tensor,
    controls: Sequence[int],
    targets: Sequence[int],
    n_qubits: int,
    *,
    workspace: CPUStateWorkspace | None = None,
) -> torch.Tensor | None:
    """Swap the target halves of each control-one slice in an owned copy."""
    if (
        n_qubits < 20
        or len(controls) < 2
        or state.device.type != "cpu"
        or type(state) is not torch.Tensor
        or not state.is_contiguous()
        or state.requires_grad
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad.unpack_dual(state).tangent is not None  # type: ignore[no-untyped-call]
    ):
        return None

    output = state.clone() if workspace is None else state
    tensor = output.view((state.shape[0],) + (2,) * n_qubits)
    # Fixing the control and target bits leaves one quarter of the state.
    shape = (state.shape[0],) + (2,) * (n_qubits - 2)
    if workspace is None:
        scratch = torch.empty(shape, dtype=state.dtype, device=state.device)
    else:
        scratch = workspace.scratch(state).view(-1)[: state.numel() // 4].view(shape)
    for control, target in zip(controls, targets, strict=True):
        controlled = tensor.select(control + 1, 1)
        target_axis = target + 1 - int(target > control)
        low = controlled.select(target_axis, 0)
        high = controlled.select(target_axis, 1)
        scratch.copy_(low)
        low.copy_(high)
        high.copy_(scratch)
    return output
