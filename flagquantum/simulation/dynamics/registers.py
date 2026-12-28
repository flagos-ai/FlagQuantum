"""Bind physical register operands and reduce time-first trajectories."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from flagquantum._register import RegisterLayout
from flagquantum.core.ir.state_space import ProductStateSpace
from flagquantum.core.operators.local import LocalObservable, as_local
from flagquantum.core.operators.observable import Observable, _PauliTerm

from .problem import _normalize_observables


def product_input(
    value: Any, layout: RegisterLayout, device: torch.device, dtype: torch.dtype
) -> Any:
    if isinstance(value, Mapping):
        value = layout.occupations(value)
    elif not (layout.registers and isinstance(value, tuple)):
        return value
    space = ProductStateSpace(layout.dimensions)
    state = torch.zeros(space.dimension, device=device, dtype=dtype)
    state[space.basis_index(value)] = 1
    return state


def _spin(kind: str, d: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # PR #1666 uses the descending magnetic basis. Pauli matrices are 2S.
    levels = torch.arange(d, dtype=torch.float64, device=device)
    scale = 2 if len(kind) == 1 else 1
    if kind.endswith("z"):
        return (scale * ((d - 1) / 2 - levels)).diag().to(dtype)
    p = levels[1:]
    plus = (p * (d - p)).sqrt().diag(1)
    spin = (plus + plus.T) / 2 if kind.endswith("x") else (plus - plus.T) / (2j)
    return (scale * spin).to(dtype)


def bind(value: Any, layout: RegisterLayout, rho: torch.Tensor) -> Any:
    dims = layout.dimensions
    qubits = all(d == 2 for d in dims)
    if isinstance(value, Observable) and qubits:
        return value
    if not isinstance(value, (LocalObservable, Observable)):
        return value
    terms = as_local(value).terms
    bound = []
    for term in terms:
        factors = {}
        for factor in term.factors:
            i = layout.index(factor.target)
            if i in factors:
                raise ValueError("overlapping subsystem operands")
            if factor.kind not in ("x", "y", "z", "sx", "sy", "sz"):
                raise ValueError("unsupported local operator")
            if len(factor.kind) == 1 and dims[i] != 2:
                raise ValueError(
                    "Pauli operators require dim=2. Use Sx, Sy or Sz for a spin"
                )
            factors[i] = factor.kind
        bound.append((term.weight, factors))
    if qubits and all(not isinstance(w, torch.Tensor) for w, _ in bound):
        return Observable(
            tuple(
                _PauliTerm(
                    float(w) * 0.5 ** sum(k.startswith("s") for k in factors.values()),
                    tuple((i, k[-1]) for i, k in sorted(factors.items())),
                )
                for w, factors in bound
            )
        )
    result = rho.new_zeros((rho.size(-1), rho.size(-1)))
    for weight, factors in bound:
        product = rho.new_ones((1, 1))
        for i, d in enumerate(dims):
            op = (
                _spin(factors[i], d, rho.device, rho.dtype)
                if i in factors
                else torch.eye(d, device=rho.device, dtype=rho.dtype)
            )
            product = torch.kron(product, op.contiguous())
        result = (
            result
            + torch.as_tensor(weight, dtype=rho.dtype, device=rho.device) * product
        )
    return result


def measurements(
    values: Mapping[str, Any] | None, layout: RegisterLayout, rho: torch.Tensor
) -> dict[str, torch.Tensor]:
    return _normalize_observables(
        {name: bind(op, layout, rho) for name, op in (values or {}).items()},
        dim=rho.size(-1),
        dtype=rho.dtype,
        device=rho.device,
        qubit_space=all(d == 2 for d in layout.dimensions),
        dimensions=layout.dimensions,
    )


def expectation(
    rho: torch.Tensor, layout: RegisterLayout, operator: Any
) -> torch.Tensor:
    matrix = measurements({"value": operator}, layout, rho)["value"]
    return torch.einsum("...ij,ji->...", rho, matrix).real


def reduced(rho: torch.Tensor, layout: RegisterLayout, target: object) -> torch.Tensor:
    axes = layout.select(target)
    batch = rho.reshape(-1, *rho.shape[-2:])
    if all(d == 2 for d in layout.dimensions):
        from flagquantum.simulation.density_matrix import reduced_density_matrix

        state = reduced_density_matrix(batch, axes)
    else:
        state = trace_out(batch, layout.dimensions, axes)
    return state.reshape(*rho.shape[:-2], *state.shape[-2:])


def trace_out(
    rho: torch.Tensor, dims: tuple[int, ...], axes: tuple[int, ...]
) -> torch.Tensor:
    """Keep requested ket and bra axes in caller order and trace spectators."""
    if axes == tuple(range(len(dims))):
        return rho
    order = axes + tuple(i for i in range(len(dims)) if i not in axes)
    k = math.prod(dims[i] for i in axes)
    rest = rho.size(1) // k
    ket = tuple(i + 1 for i in order)
    bra = tuple(i + len(dims) for i in ket)
    arranged = rho.reshape(rho.size(0), *dims, *dims).permute(0, *ket, *bra)
    return (
        arranged.reshape(rho.size(0), k, rest, k, rest).diagonal(dim1=2, dim2=4).sum(-1)
    )
