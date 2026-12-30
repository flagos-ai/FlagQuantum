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
        or matrix.device.type not in ("cpu", "cuda")
        or matrix.shape != (d, d)
        or matrix.dtype == torch.bool
    ):
        raise ValidationError(
            "Expected a square dense matrix matching the subsystem dimension"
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
            k, args = f.kind, f.args
            # Keep the conservative v2 bound for sealed single-state plans.
            largest = max(largest, d)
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


def _matrix(
    f: Factor, d: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    k, args = f.kind, f.args
    if k == "hermitian":
        matrix: torch.Tensor = args[0]
        return matrix.to(device=device, dtype=dtype)
    levels = torch.arange(d, dtype=torch.float64, device=device)
    if k == "number":
        return levels.diag().to(dtype)
    if k == "projector":
        return levels.eq(args[0]).to(dtype).diag()
    if k == "weyl":
        a, b, part = args
        w = torch.exp((2j * math.pi * (b % d) / d) * levels).diag().roll(a % d, 0)
        return ((w + w.mH) / 2 if part == "real" else (w - w.mH) / (2j)).to(dtype)
    if k == "gell_mann":
        j = math.isqrt(args[0])
        offset = args[0] - j * j
        m = torch.zeros((d, d), dtype=dtype, device=device)
        if offset == 2 * j:
            m.diagonal()[:j] = 1
            m[j, j] = -j
            return m * math.sqrt(2 / (j * (j + 1)))
        i = offset // 2
        m[i, j] = m.new_tensor(-1j if offset % 2 else 1)
        m[j, i] = m[i, j].conj()
        return m
    scale = 2 if len(k) == 1 else 1
    if k.endswith("z"):
        return (scale * ((d - 1) / 2 - levels)).diag().to(dtype)
    p = levels[1:]
    plus = (p * (d - p)).sqrt().diag(1)
    spin = (plus + plus.T) / 2 if k.endswith("x") else (plus - plus.T) / (2j)
    return (scale * spin).to(dtype)


def expectation(
    state: torch.Tensor, obs: Any, *, density: bool = False
) -> torch.Tensor:
    psi = (
        state.reshape(state.size(0), -1, state.size(-1))
        if density
        else state.flatten(1)
    )
    if isinstance(obs, torch.Tensor):
        if density:
            return (psi * obs.to(state).T).sum((1, 2)).real
        transformed = psi @ obs.to(state).T
        return (psi.conj() * transformed).sum(-1).real
    total = psi.real.new_zeros(psi.size(0))
    for term in as_local(obs).terms:
        out = state
        for f in term.factors:
            if not isinstance(f.target, int):
                raise ValidationError("Unbound register index")
            front = out.movedim(f.target + 1, -1)
            d = front.size(-1)
            if f.kind in ("number", "sz", "z", "projector"):
                levels = torch.arange(d, device=state.device, dtype=state.real.dtype)
                if f.kind == "projector":
                    levels = levels == f.args[0]
                elif f.kind != "number":
                    levels = ((d - 1) / 2 - levels) * (2 if f.kind == "z" else 1)
                product = front * levels
            else:
                product = front @ _matrix(f, d, state.dtype, state.device).T
            out = product.movedim(-1, f.target + 1)
        weight = (
            term.weight.to(state.device)
            if isinstance(term.weight, torch.Tensor)
            else term.weight
        )
        if density:
            value = out.reshape_as(psi).diagonal(dim1=1, dim2=2).sum(-1).real
        else:
            value = (psi.conj() * out.flatten(1)).sum(-1).real
        total = total + weight * value
    return total


def reduced(
    state: torch.Tensor, axes: tuple[int, ...], entropy: bool, base: float | None
) -> torch.Tensor:
    rows = _rows(state, axes)
    if entropy and rows.size(1) > rows.size(2):
        rows = rows.mH
    rho = rows @ rows.mH
    return entropy_from_density_matrix(rho, log_base=base) if entropy else rho


def histogram(
    samples: torch.Tensor, dims: tuple[int, ...], axes: tuple[int, ...]
) -> list[dict[int, int]]:
    if math.prod(dims[i] for i in axes) > 2**63:
        # Network samples may address a basis beyond signed int64.
        from collections import Counter

        result = []
        for rows in samples[:, :, list(axes)].tolist():
            counts: Counter[int] = Counter()
            for digits in rows:
                key = 0
                for i, digit in zip(axes, digits, strict=True):
                    key = key * dims[i] + digit
                counts[key] += 1
            result.append(dict(counts))
        return result
    ids = samples.new_zeros(samples.shape[:2])
    for i in axes:
        ids = ids * dims[i] + samples[:, :, i]
    outputs = []
    for row in ids:
        keys, frequencies = torch.unique(row, return_counts=True)
        outputs.append(dict(zip(keys.tolist(), frequencies.tolist(), strict=True)))
    return outputs
