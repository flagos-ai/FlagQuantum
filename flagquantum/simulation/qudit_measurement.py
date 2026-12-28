"""Exact local contractions and ordered partial traces on product spaces."""

from __future__ import annotations

import math
from typing import Any

import torch

from flagquantum.core.ir.mixed import scalar
from flagquantum.core.operators.local import Factor, as_local
from flagquantum.errors import ValidationError

from .entropy import entropy_from_density_matrix
from .qudit import _rows


def _check_matrix(matrix: Any, d: int) -> None:
    if (
        not isinstance(matrix, torch.Tensor)
        or matrix.layout != torch.strided
        or matrix.device.type != "cpu"
        or matrix.shape != (d, d)
        or matrix.dtype == torch.bool
    ):
        raise ValidationError(
            "Expected a square dense CPU matrix matching the subsystem dimension"
        )
    with torch.no_grad():
        if not torch.isfinite(matrix).all() or not torch.allclose(matrix, matrix.mH):
            raise ValidationError("Observable must be finite and Hermitian")


def validate_observable(obs: Any, dims: tuple[int, ...]) -> int:
    """Check dimensions before simulation and report the largest matrix order."""
    if isinstance(obs, torch.Tensor):
        d = math.prod(dims)
        _check_matrix(obs, d)
        return d
    largest = 1
    for term in as_local(obs).terms:
        scalar(term.weight)
        for f in term.factors:
            if type(f.target) is not int or not 0 <= f.target < len(dims):
                raise ValidationError("Observable target outside circuit")
            d = dims[f.target]
            largest = max(largest, d)
            k, args = f.kind, f.args
            if k in ("sx", "sy", "sz", "number") and not args:
                continue
            if k in ("x", "y", "z") and d == 2 and not args:
                continue
            if k == "hermitian" and len(args) == 1:
                _check_matrix(args[0], d)
                continue
            if (
                k == "weyl"
                and len(args) == 3
                and all(type(x) is int for x in args[:2])
                and args[2] in ("real", "imag")
            ):
                continue
            if (
                len(args) == 1
                and type(args[0]) is int
                and (
                    (k == "projector" and 0 <= args[0] < d)
                    or (k == "gell_mann" and 1 <= args[0] < d * d)
                )
            ):
                continue
            raise ValidationError(f"Invalid {k} observable for dimension {d}")
    return largest


def _matrix(f: Factor, d: int, dtype: torch.dtype) -> torch.Tensor:
    k, args = f.kind, f.args
    if k == "hermitian":
        return args[0].to(dtype)
    levels = torch.arange(d, dtype=torch.float64, device="cpu")
    if k == "number":
        return levels.diag().to(dtype)
    if k == "projector":
        return (levels == args[0]).to(dtype).diag()
    if k == "weyl":
        a, b, part = args
        w = torch.exp((2j * math.pi * (b % d) / d) * levels).diag().roll(a % d, 0)
        return ((w + w.mH) / 2 if part == "real" else (w - w.mH) / (2j)).to(dtype)
    if k == "gell_mann":
        j = math.isqrt(args[0])
        offset = args[0] - j * j
        m = torch.zeros((d, d), dtype=dtype, device="cpu")
        if offset == 2 * j:
            m.diagonal()[:j] = 1
            m[j, j] = -j
            return m * math.sqrt(2 / (j * (j + 1)))
        i = offset // 2
        m[i, j], m[j, i] = (-1j, 1j) if offset % 2 else (1, 1)
        return m
    scale = 2 if len(k) == 1 else 1
    if k.endswith("z"):
        return (scale * ((d - 1) / 2 - levels)).diag().to(dtype)
    p = levels[1:]
    plus = (p * (d - p)).sqrt().diag(1)
    spin = (plus + plus.T) / 2 if k.endswith("x") else (plus - plus.T) / (2j)
    return (scale * spin).to(dtype)


def expectation(state: torch.Tensor, obs: Any) -> torch.Tensor:
    psi = state.reshape(-1)
    if isinstance(obs, torch.Tensor):
        return torch.vdot(psi, obs.to(state.dtype) @ psi).real.reshape(1)
    total = psi.real.new_zeros(1)
    for term in as_local(obs).terms:
        out = state
        for f in term.factors:
            front = out.movedim(f.target, 0)
            d = front.shape[0]
            product = _matrix(f, d, state.dtype) @ front.reshape(d, -1)
            out = product.reshape(front.shape).movedim(0, f.target)
        total = total + term.weight * torch.vdot(psi, out.reshape(-1)).real
    return total


def reduced(
    state: torch.Tensor, axes: tuple[int, ...], entropy: bool, base: float | None
) -> torch.Tensor:
    rows = _rows(state, axes)
    if entropy and rows.size(0) > rows.size(1):
        rows = rows.mH
    rho = (rows @ rows.mH).unsqueeze(0)
    return entropy_from_density_matrix(rho, log_base=base) if entropy else rho


def histogram(
    samples: torch.Tensor, dims: tuple[int, ...], axes: tuple[int, ...]
) -> list[dict[int, int]]:
    ids = samples.new_zeros(samples.shape[1])
    for i in axes:
        ids = ids * dims[i] + samples[0, :, i]
    keys, counts = torch.unique(ids, return_counts=True)
    return [dict(zip(keys.tolist(), counts.tolist(), strict=True))]
