"""Fail-closed access to FlagTree-owned kernel extensions."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from inspect import signature
from typing import Any, cast

import torch

from .provenance import triton_compiler_provenance

_TLE_BACKEND_ALIASES = {"cuda": "nvidia", "npu": "ascend"}


def _active_flagtree_tle_backend(tle: Any) -> str:
    backend = getattr(tle, "BACKEND", None)
    if not isinstance(backend, str) or not backend.strip():
        backends = getattr(tle, "backends", None)
        backend = getattr(backends, "BACKEND", None)
    if not isinstance(backend, str) or not backend.strip():
        raise RuntimeError("active FlagTree TLE backend is unavailable")
    normalized = backend.strip().lower()
    return _TLE_BACKEND_ALIASES.get(normalized, normalized)


@lru_cache(maxsize=None)
def require_flagtree_tle_primitive(primitive: str, *, backend: str) -> str:
    """Require one TLE primitive and return its FlagTree registry backend.

    FlagTree's runtime target calls the NVIDIA backend ``cuda`` and Ascend
    ``npu``, while its TLE language is selected for ``nvidia`` and ``ascend``.
    FlagTree 0.8 routes primitives internally, so verify the compiler target
    before calling its single-argument validator. Older builds either accept
    an explicit backend or expose a backend marker and language functions.
    """

    distribution, version, integration_path, status = triton_compiler_provenance()
    if (
        distribution != "flagtree"
        or integration_path != "flagtree"
        or status != "resolved"
    ):
        identity = distribution or "missing"
        raise RuntimeError(
            "FlagTree TLE requires the flagtree distribution to own the "
            f"triton namespace; found {identity!r}"
        )

    registry_backend = _TLE_BACKEND_ALIASES.get(backend, backend)
    try:
        tle: Any = import_module("triton.experimental.tle")
        require_tle = getattr(tle, "require_tle", None)
        if require_tle is not None and not callable(require_tle):
            raise RuntimeError("FlagTree TLE require_tle is not callable")
        if require_tle is not None and len(signature(require_tle).parameters) != 1:
            require_tle(registry_backend, primitive)
            return registry_backend

        if require_tle is None:
            active_backend = _active_flagtree_tle_backend(tle)
        else:
            runtime: Any = import_module("triton.runtime")
            target = str(runtime.driver.active.get_current_target().backend)
            active_backend = _TLE_BACKEND_ALIASES.get(target, target)
        if active_backend != registry_backend:
            raise RuntimeError(
                f"active FlagTree TLE backend {active_backend!r} does not "
                f"match requested backend {registry_backend!r}"
            )
        if require_tle is not None:
            require_tle(primitive)
        else:
            language: Any = import_module("triton.experimental.tle.language")
            if not callable(getattr(language, primitive, None)):
                raise RuntimeError(
                    f"triton.experimental.tle.language has no callable {primitive!r}"
                )
    except (
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        AttributeError,
    ) as exc:
        raise RuntimeError(
            f"FlagTree {version or 'unknown'} does not provide TLE primitive "
            f"{primitive!r} for backend {registry_backend!r}: {exc}"
        ) from exc
    return registry_backend


def require_flagos_tle(device: str) -> str:
    """Resolve the concrete active compiler target behind a FlagOS request."""
    from flagquantum.errors import CapabilityError

    try:
        module: Any = getattr(torch, "flagos")
        with module.device(device):
            runtime: Any = import_module("triton.runtime")
            target = str(runtime.driver.active.get_current_target().backend)
            return require_flagtree_tle_primitive("load", backend=target)
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
        raise CapabilityError(f"FlagOS TLE kernels are unavailable: {exc}") from exc


def apply_complex64_local_1q_tle(
    state: torch.Tensor,
    matrix: torch.Tensor,
    *,
    bit_position: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a local one-qubit matrix with FlagTree's TLE async vector loads."""

    amplitude_count = state.shape[1] if state.ndim == 2 else 0
    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
        or amplitude_count == 0
        or amplitude_count & (amplitude_count - 1)
    ):
        raise ValueError(
            "FlagTree TLE local 1q requires contiguous CUDA complex64 [B, 2**n]"
        )
    if matrix.shape != (2, 2):
        raise ValueError("FlagTree TLE local 1q requires a 2x2 matrix")
    if not 0 <= bit_position < amplitude_count.bit_length() - 1:
        raise ValueError("bit_position is outside the local state address")

    matrix = matrix.to(device=state.device, dtype=state.dtype).contiguous()
    output = torch.empty_like(state) if output is None else output
    if (
        output.shape != state.shape
        or output.dtype != state.dtype
        or output.device != state.device
        or not output.is_contiguous()
    ):
        raise ValueError("FlagTree TLE local 1q output must match the input state")

    require_flagtree_tle_primitive("load", backend=state.device.type)
    kernel: Any = import_module(
        ".triton.extensions.tle.statevector.gates",
        package=__package__,
    )
    return cast(
        torch.Tensor,
        kernel.launch_complex64_local_1q_tle(
            state,
            matrix,
            bit_position=bit_position,
            output=output,
        ),
    )


def apply_complex64_transpose_1q_tle_inplace(
    state: torch.Tensor,
    received: torch.Tensor,
    matrix: torch.Tensor,
    *,
    bit_position: int,
    exchanged_bit_value: int,
) -> torch.Tensor:
    """Fuse a received half-shard transpose and 1q gate with TLE loads."""

    amplitude_count = state.shape[1] if state.ndim == 2 else 0
    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
        or amplitude_count == 0
        or amplitude_count & (amplitude_count - 1)
        or received.device != state.device
        or received.dtype != state.dtype
        or received.shape != (state.shape[0], amplitude_count // 2)
        or not received.is_contiguous()
    ):
        raise ValueError(
            "FlagTree TLE transpose 1q requires matching contiguous CUDA "
            "complex64 state and half-shard tensors"
        )
    if matrix.shape != (2, 2) or exchanged_bit_value not in {0, 1}:
        raise ValueError(
            "FlagTree TLE transpose 1q requires a 2x2 matrix and bit value"
        )
    if not 0 <= bit_position < amplitude_count.bit_length() - 1:
        raise ValueError("bit_position is outside the local state address")

    matrix = matrix.to(device=state.device, dtype=state.dtype).contiguous()
    require_flagtree_tle_primitive("load", backend=state.device.type)
    kernel: Any = import_module(
        ".triton.extensions.tle.statevector.gates",
        package=__package__,
    )
    return cast(
        torch.Tensor,
        kernel.launch_complex64_transpose_1q_tle(
            state,
            received,
            matrix,
            bit_position=bit_position,
            exchanged_bit_value=exchanged_bit_value,
        ),
    )


def fused_complex64_sharded_1q_vjp_adjoint_tle(
    local_before: torch.Tensor,
    remote_before: torch.Tensor,
    local_adjoint: torch.Tensor,
    remote_adjoint: torch.Tensor,
    matrix: torch.Tensor,
    derivative_matrix: torch.Tensor,
    *,
    rank_basis: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate one rank's sharded 1q VJP with FlagTree TLE vector loads."""

    tensors = (local_before, remote_before, local_adjoint, remote_adjoint)
    if (
        local_before.device.type != "cuda"
        or local_before.dtype != torch.complex64
        or local_before.ndim != 2
        or local_before.numel() == 0
        or any(tensor.device != local_before.device for tensor in tensors)
        or any(tensor.dtype != local_before.dtype for tensor in tensors)
        or any(tensor.shape != local_before.shape for tensor in tensors)
        or any(not tensor.is_contiguous() for tensor in tensors)
        or rank_basis not in {0, 1}
    ):
        raise ValueError(
            "FlagTree TLE sharded VJP requires matching nonempty contiguous "
            "CUDA complex64 chunks and a binary rank basis"
        )
    if matrix.shape != (2, 2) or derivative_matrix.shape != (2, 2):
        raise ValueError("FlagTree TLE sharded VJP requires two 2x2 matrices")

    matrix = matrix.to(device=local_before.device, dtype=torch.complex64).contiguous()
    derivative_matrix = derivative_matrix.to(
        device=local_before.device,
        dtype=torch.complex64,
    ).contiguous()
    require_flagtree_tle_primitive("load", backend=local_before.device.type)
    kernel: Any = import_module(
        ".triton.extensions.tle.statevector.adjoint",
        package=__package__,
    )
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        kernel.launch_complex64_sharded_1q_vjp_adjoint_tle(
            local_before,
            remote_before,
            local_adjoint,
            remote_adjoint,
            matrix,
            derivative_matrix,
            rank_basis=rank_basis,
        ),
    )


def pack_complex64_control_one_tle(
    state: torch.Tensor,
    *,
    bit_position: int,
    compressed_start: int,
    compressed_end: int,
) -> torch.Tensor:
    """Pack one control subspace with FlagTree TLE async state loads."""

    amplitude_count = state.shape[1] if state.ndim == 2 else 0
    compressed_count = amplitude_count // 2
    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
        or amplitude_count == 0
        or amplitude_count & (amplitude_count - 1)
    ):
        raise ValueError(
            "FlagTree TLE control pack requires contiguous CUDA complex64 [B, 2**n]"
        )
    if not 0 <= bit_position < amplitude_count.bit_length() - 1:
        raise ValueError("bit_position is outside the local state address")
    if not 0 <= compressed_start < compressed_end <= compressed_count:
        raise ValueError("compressed range is outside the control subspace")

    require_flagtree_tle_primitive("load", backend=state.device.type)
    kernel: Any = import_module(
        ".triton.extensions.tle.statevector.transport",
        package=__package__,
    )
    return cast(
        torch.Tensor,
        kernel.launch_complex64_control_one_pack_tle(
            state,
            bit_position=bit_position,
            compressed_start=compressed_start,
            compressed_end=compressed_end,
        ),
    )


def unpack_complex64_control_one_tle(
    packed: torch.Tensor,
    output: torch.Tensor,
    *,
    bit_position: int,
    compressed_start: int,
) -> None:
    """Scatter one control subspace with FlagTree TLE async packed loads."""

    output_amplitudes = output.shape[1] if output.ndim == 2 else 0
    if (
        packed.device.type != "cuda"
        or packed.dtype != torch.complex64
        or packed.ndim != 2
        or not packed.is_contiguous()
        or packed.shape[1] == 0
        or output.device != packed.device
        or output.dtype != packed.dtype
        or output.ndim != 2
        or not output.is_contiguous()
        or output.shape[0] != packed.shape[0]
        or output_amplitudes == 0
        or output_amplitudes & (output_amplitudes - 1)
    ):
        raise ValueError(
            "FlagTree TLE control unpack requires matching contiguous CUDA "
            "complex64 tensors"
        )
    if not 0 <= bit_position < output_amplitudes.bit_length() - 1:
        raise ValueError("bit_position is outside the local output address")
    compressed_end = compressed_start + packed.shape[1]
    if not 0 <= compressed_start < compressed_end <= output_amplitudes // 2:
        raise ValueError("compressed range is outside the control subspace")

    require_flagtree_tle_primitive("load", backend=packed.device.type)
    kernel: Any = import_module(
        ".triton.extensions.tle.statevector.transport",
        package=__package__,
    )
    kernel.launch_complex64_control_one_unpack_tle(
        packed,
        output,
        bit_position=bit_position,
        compressed_start=compressed_start,
    )


__all__ = (
    "apply_complex64_local_1q_tle",
    "apply_complex64_transpose_1q_tle_inplace",
    "fused_complex64_sharded_1q_vjp_adjoint_tle",
    "pack_complex64_control_one_tle",
    "require_flagtree_tle_primitive",
    "unpack_complex64_control_one_tle",
)
