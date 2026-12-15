"""Fuse a uniform zero-state prefix and a reversible Boolean network."""

from collections.abc import Sequence
from importlib.util import find_spec
from os import getenv

import torch

from flagquantum.core.ir.circuit import Instruction


def uniform_permutation_indices(
    instructions: Sequence[Instruction],
    n: int,
    device: torch.device,
    max_support: int,
) -> torch.Tensor | None:
    """Propagate distinct occupied indices without allocating the dense state.

    The caller must establish a single zero input. Distinct leading H gates
    give equal positive amplitudes. Each subsequent permutation preserves
    both amplitudes and uniqueness, so the final writes cannot collide.
    """
    if not 1 <= n <= 50:
        return None
    inputs: list[int] = []
    network: list[tuple[int, int]] = []
    arities = {"h": 1, "x": 1, "cx": 2, "ccx": 3}
    for op in instructions:
        if (
            op.matrix is not None
            or op.params
            or op.metadata
            or arities.get(op.name) != len(op.wires)
            or len(set(op.wires)) != len(op.wires)
            or any(type(w) is not int or not 0 <= w < n for w in op.wires)
        ):
            return None
        target = 1 << (n - 1 - op.wires[-1])
        if op.name == "h":
            if network or target in inputs or len(inputs) >= min(n - 1, 16):
                return None
            inputs.append(target)
        else:
            controls = sum(1 << (n - 1 - w) for w in op.wires[:-1])
            network.append((controls, target))
    if not inputs or not network:
        return None
    if (1 << len(inputs)) > max_support:
        raise ValueError("uniform support exceeds max_support")
    labels = torch.arange(1 << len(inputs), device=device, dtype=torch.int64)
    indices = torch.zeros_like(labels)
    for bit, mask in enumerate(inputs):
        indices.bitwise_or_(((labels >> bit) & 1) * mask)
    return apply_network(indices, network)


def apply_network(
    indices: torch.Tensor, network: Sequence[tuple[int, int]]
) -> torch.Tensor:
    """Apply a verified sequence to owned, distinct basis indices."""
    if (
        indices.is_cuda
        and 16 <= len(network) <= 100000
        and getenv("FLAGQUANTUM_SPARSE_TRITON", "1") == "1"
        and find_spec("triton") is not None
    ):
        from flagquantum.simulation.kernels.catalog import (
            KernelRequest,
            match_kernel_implementations,
        )
        from flagquantum.simulation.kernels.dispatch import (
            _load_cataloged_tensor_kernel,
            _require_cataloged_kernel,
        )

        match = match_kernel_implementations(
            KernelRequest(
                semantic_id="statevector.permute.sparse_labels.local",
                device="cuda",
                dtype="int64",
                layout="basis_labels",
                direction="forward",
                addressing=("local",),
                providers=("triton",),
            )
        )
        impl = _require_cataloged_kernel(
            match,
            implementation_id="FQKI-TRITON-SV-024-A",
            description="sparse basis permutation",
        )
        masks = torch.tensor(network, dtype=torch.int64, device="cpu", pin_memory=True)
        return _load_cataloged_tensor_kernel(impl)(
            indices, masks.to(indices.device, non_blocking=True)
        )
    for controls, target in network:
        if controls:
            enabled = (indices & controls) == controls
            indices.bitwise_xor_(enabled.to(torch.int64) * target)
        else:
            indices.bitwise_xor_(target)
    return indices


def uniform_permutation_state(
    instructions: Sequence[Instruction],
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Scatter the support once for a caller requesting the full state."""
    if n > 32 or dtype not in (torch.complex64, torch.complex128):
        return None
    indices = uniform_permutation_indices(instructions, n, device, 1 << 16)
    if indices is None:
        return None
    output = torch.zeros(1 << n, device=device, dtype=dtype)
    output.index_fill_(0, indices, indices.numel() ** -0.5)
    return output.unsqueeze(0)
