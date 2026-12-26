"""Shared fail-closed authorization for cataloged simulation kernels."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from typing import ParamSpec, TypeVar, cast

import torch

from flagquantum.simulation.kernels.catalog import (
    KERNEL_DEVICES,
    KernelImplementation,
    KernelMatchResult,
    KernelRequest,
    match_kernel_implementations,
)

_DISABLED_FLAG_VALUES = frozenset({"0", "false", "off", "no"})
_ENVIRONMENT_FLAG_CACHE: ContextVar[dict[tuple[str, str], bool] | None] = ContextVar(
    "simulation_environment_flag_cache",
    default=None,
)
_CallResult = TypeVar("_CallResult")
_CallParameters = ParamSpec("_CallParameters")


@contextmanager
def _scope_environment_flags() -> Iterator[None]:
    """Keep opt-in environment reads stable during one execution call."""

    if _ENVIRONMENT_FLAG_CACHE.get() is not None:
        yield
        return
    token = _ENVIRONMENT_FLAG_CACHE.set({})
    try:
        yield
    finally:
        _ENVIRONMENT_FLAG_CACHE.reset(token)


def _scope_environment_flags_for_call(
    operation: Callable[_CallParameters, _CallResult],
) -> Callable[_CallParameters, _CallResult]:
    @wraps(operation)
    def scoped(
        *args: _CallParameters.args, **kwargs: _CallParameters.kwargs
    ) -> _CallResult:
        with _scope_environment_flags():
            return operation(*args, **kwargs)

    return scoped


def _opt_in_environment_flag(name: str, default: str = "0") -> bool:
    """Return whether environment variable ``name`` enables its route.

    The four spellings that mean "off" are stated here once, because two
    routes that parsed their own variable could disagree about what "off"
    means while both reporting the same metadata field.
    """

    cache = _ENVIRONMENT_FLAG_CACHE.get()
    key = (name, default)
    if cache is not None and key in cache:
        return cache[key]
    enabled = os.getenv(name, default).strip().lower() not in _DISABLED_FLAG_VALUES
    if cache is not None:
        cache[key] = enabled
    return enabled


def _find_cataloged_kernel(
    match: KernelMatchResult, implementation_id: str
) -> KernelImplementation | None:
    """Find the evidenced implementation selected by caller policy."""
    return next(
        (
            item.implementation
            for item in match.candidates
            if item.implementation.implementation_id == implementation_id
        ),
        None,
    )


def _require_cataloged_kernel(
    match: KernelMatchResult,
    *,
    implementation_id: str,
    description: str,
) -> KernelImplementation:
    """Return one exact implementation or report why it is unauthorized."""

    if (candidate := _find_cataloged_kernel(match, implementation_id)) is not None:
        return candidate

    rejection = next(
        (
            item
            for item in match.rejections
            if item.implementation.implementation_id == implementation_id
        ),
        None,
    )
    mismatch_codes = (
        tuple(mismatch.code for mismatch in rejection.mismatches)
        if rejection is not None
        else ("implementation_not_registered",)
    )
    raise RuntimeError(
        f"{description} is not authorized by the kernel catalog: "
        + ", ".join(mismatch_codes)
    )


def _load_cataloged_kernel(
    implementation: KernelImplementation,
) -> Callable[..., object]:
    """Load the registered launcher after catalog authorization."""
    launcher: object = getattr(
        import_module(implementation.module), implementation.symbol
    )
    if not callable(launcher):
        raise TypeError(f"kernel {implementation.implementation_id} is not callable")
    return launcher


def _load_cataloged_tensor_kernel(
    implementation: KernelImplementation,
) -> Callable[..., torch.Tensor]:
    """Load a launcher with the tensor-returning contract of its caller."""
    return cast(Callable[..., torch.Tensor], _load_cataloged_kernel(implementation))


def _operand_kernel_axis(operands: Sequence[torch.Tensor]) -> tuple[str, str] | None:
    """Return the shared ``(device_type, dtype)`` of a tensor group.

    A group that spans two devices or two precisions has no single catalog
    request to make, and a device outside the declared axis cannot reach a
    cataloged implementation at all. Both cases return ``None`` instead of
    guessing, so a caller's route question has one spelling everywhere. An empty
    group is one more case of the same rule rather than a separate guard: it has
    no device for the group to agree on either.
    """

    if len({operand.device for operand in operands}) != 1:
        return None
    device_type = operands[0].device.type
    if device_type not in KERNEL_DEVICES:
        return None
    dtypes = {str(operand.dtype).removeprefix("torch.") for operand in operands}
    if len(dtypes) != 1:
        return None
    return device_type, dtypes.pop()


def _find_cataloged_operand_kernel(
    operands: Sequence[torch.Tensor],
    match: Callable[..., KernelMatchResult],
    implementation_id: str,
) -> KernelImplementation | None:
    """Match homogeneous operands against one route's catalog entry."""
    axis = _operand_kernel_axis(operands)
    if axis is None:
        return None
    device_type, dtype = axis
    return _find_cataloged_kernel(
        match(device_type=device_type, dtype=dtype), implementation_id
    )


def _select_cataloged_kernel(
    request: KernelRequest, *, preferred_id: str, requires_backward: bool = False
) -> KernelImplementation | None:
    """Prefer the current implementation among compatible catalog entries."""
    candidates = tuple(
        item.implementation
        for item in match_kernel_implementations(request).candidates
        if not requires_backward or "backward" in item.implementation.directions
    )
    preferred = next(
        (item for item in candidates if item.implementation_id == preferred_id), None
    )
    if preferred is not None:
        return preferred
    return candidates[0] if candidates else None


def _catalog_declares_kernel(
    semantic_id: str,
    *,
    device_type: str,
    dtype: str,
    layout: str,
) -> bool:
    """Return whether an evidenced implementation covers this device and layout.

    The catalog is the authority for which execution devices can run a fused
    route, so a caller asks this question instead of matching on a device
    literal. The provider is deliberately not pinned: the question is whether
    *any* evidenced implementation covers the device and precision, so a record
    added for another provider changes the answer without editing the caller.
    Local addressing and the forward direction are the shape every dense
    contraction route in this package declares.
    """

    if device_type not in KERNEL_DEVICES:
        return False
    return match_kernel_implementations(
        KernelRequest(
            semantic_id=semantic_id,
            device=device_type,
            dtype=dtype,
            layout=layout,
            direction="forward",
            addressing=("local",),
        )
    ).matched


__all__ = (
    "_catalog_declares_kernel",
    "_operand_kernel_axis",
    "_opt_in_environment_flag",
    "_require_cataloged_kernel",
)
