"""Materialize local state specifications and validate product factors."""

from __future__ import annotations

import math
from typing import Any

import torch

from flagquantum.states import LocalState, basis

from .problem import _normalize_initial_state


def materialize(
    spec: LocalState, dim: int, *, dtype: torch.dtype | None, device: str | torch.device
) -> torch.Tensor:
    dtype = dtype or torch.complex128
    if (
        type(dim) is not int
        or dim < 2
        or dtype not in (torch.complex64, torch.complex128)
    ):
        raise ValueError("expected dim >= 2 and complex64 or complex128")
    v, kind = spec.value, spec.kind
    if kind == "spin":
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or not ((dim - 1) / 2 - v).is_integer()
        ):
            raise ValueError("invalid magnetic projection m")
        v = int((dim - 1) / 2 - v)
    if kind in ("basis", "spin"):
        if type(v) is not int or not 0 <= v < dim:
            raise ValueError(f"basis index must be in [0, {dim})")
        ket = torch.zeros(dim, dtype=dtype, device=device)
        ket[v] = 1
        return ket
    if kind in ("plus", "minus"):
        if dim != 2:
            raise ValueError("plus and minus require dim=2")
        return torch.tensor(
            [1, 1 if kind == "plus" else -1], dtype=dtype, device=device
        ) / math.sqrt(2)
    if kind == "maximally_mixed":
        return torch.eye(dim, dtype=dtype, device=device) / dim
    if kind not in ("coherent", "thermal") or isinstance(v, bool):
        raise ValueError("invalid local state")
    z = torch.as_tensor(v, dtype=dtype, device=device)
    if z.ndim or not torch.isfinite(z):
        raise ValueError(f"{kind} requires a finite scalar")
    if kind == "thermal":
        if z.imag != 0 or z.real < 0:
            raise ValueError("nbar must be real and nonnegative")
        q = z.real / (1 + z.real)
        weights = torch.cat((q.new_ones(1), q.expand(dim - 1))).cumprod(0)
        return (weights / weights.sum()).diag().to(dtype)
    # Scale before exponentiating so large amplitudes survive a small cutoff.
    n = torch.arange(dim, device=device, dtype=z.real.dtype)
    if z.detach().abs() <= 1:
        ket = torch.cat((z.new_ones(1), z / n[1:].sqrt())).cumprod(0)
    else:
        logs = n * z.abs().log() - 0.5 * torch.lgamma(n + 1)
        ket = torch.polar((logs - logs.max()).exp(), n * z.angle())
    return torch.div(ket, torch.linalg.vector_norm(ket))


def product_density(
    values: tuple[Any, ...],
    dims: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Check each site separately, including norms before tensoring."""
    if len(values) != len(dims):
        raise ValueError("supply one state per subsystem")
    result = torch.ones((1, 1), device=device, dtype=dtype)
    for value, d in zip(values, dims, strict=True):
        if type(value) is int:
            value = basis(value)
        if isinstance(value, LocalState):
            value = value.to_tensor(d, dtype=dtype, device=device)
        if not isinstance(value, torch.Tensor) or value.shape not in ((d,), (d, d)):
            raise ValueError(
                f"expected a local ket ({d},) or density matrix ({d}, {d})"
            )
        tol = (
            1e-5
            if value.dtype in (torch.float32, torch.complex64)
            or dtype == torch.complex64
            else 1e-10
        )
        rho = _normalize_initial_state(
            value, dim=d, device=device, dtype=dtype, tolerance=tol, qubit_space=d == 2
        )
        result = torch.kron(result, (rho / rho.trace().real).contiguous())
    return result
