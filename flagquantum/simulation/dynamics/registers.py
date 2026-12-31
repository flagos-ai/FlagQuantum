"""Bind physical register operands and reduce time-first trajectories."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import torch

from flagquantum.core._register import RegisterLayout
from flagquantum.core.ir.state_space import ProductStateSpace
from flagquantum.core.operators.fermion import FermionOperator
from flagquantum.core.operators.local import Factor, LocalObservable, Term, as_local
from flagquantum.core.operators.observable import Observable, _PauliTerm

from .problem import (
    CollapseOperator,
    _as_complex_matrix,
    _normalize_collapse_operators,
    _normalize_observables,
    _observable_matrix,
)
from .states import product_density


def product_input(
    value: Any, layout: RegisterLayout, device: torch.device, dtype: torch.dtype
) -> Any:
    if isinstance(value, Mapping):
        value = layout.occupations(value)
    elif not (layout.registers and isinstance(value, tuple)):
        return value
    if any(type(x) is not int for x in value):
        return product_density(value, layout.dimensions, device, dtype)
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
    if kind in ("sp", "sm"):
        return (plus if kind == "sp" else plus.T).to(dtype)
    spin = (plus + plus.T) / 2 if kind.endswith("x") else (plus - plus.T) / (2j)
    return (scale * spin).to(dtype)


def bind(value: Any, layout: RegisterLayout, rho: torch.Tensor) -> Any:
    dims = layout.dimensions
    qubits = all(d == 2 for d in dims)
    if isinstance(value, FermionOperator):
        # Use the same Jordan-Wigner strings as named register operands.
        # Keep complex weights for non-Hermitian exchange operators.
        value = LocalObservable(
            tuple(
                Term(
                    t.coefficient,
                    tuple(Factor(i, "fermion_create") for i in t.creations)
                    + tuple(Factor(i, "fermion_annihilate") for i in t.annihilations),
                )
                for t in value.terms
            )
            or (Term(0j, ()),)
        )
    if isinstance(value, Observable) and qubits:
        return value
    if not isinstance(value, (LocalObservable, Observable)):
        return value
    terms = as_local(value).terms
    bound = []
    for term in terms:
        # An index and a register may resolve to the same physical axis.
        if any(layout.index(a) == layout.index(b) for a, b in term.disjoint):
            raise ValueError("Tensor products require disjoint subsystems")
        factors: list[tuple[int, str]] = []
        for factor in term.factors:
            i = layout.index(factor.target)
            kind = factor.kind
            if kind in ("x", "y", "z") and dims[i] != 2:
                raise ValueError(
                    "Pauli operators require dim=2. Use Sx, Sy or Sz for a spin"
                )
            if kind.startswith("fermion_"):
                if dims[i] != 2:
                    raise ValueError("fermion operators require dim=2")
                if kind != "fermion_number":
                    factors.extend((j, "z") for j in range(i) if dims[j] == 2)
            factors.append((i, kind))
        bound.append((term.weight, factors))
    if qubits and all(
        type(w) in (int, float)
        and len(dict(f)) == len(f)
        and all(k in ("x", "y", "z", "sx", "sy", "sz") for _, k in f)
        for w, f in bound
    ):
        return Observable(
            tuple(
                _PauliTerm(
                    float(cast(float, w))
                    * 0.5 ** sum(k.startswith("s") for _, k in factors),
                    tuple((i, k[-1]) for i, k in sorted(factors)),
                )
                for w, factors in bound
            )
        )
    result = rho.new_zeros((rho.size(-1), rho.size(-1)))
    cache = {}
    for weight, factors in bound:
        ops: dict[int, torch.Tensor] = {}
        for i, kind in factors:
            key = (dims[i], kind)
            if key not in cache:
                cache[key] = _matrix(kind, dims[i], rho)
            op = cache[key]
            ops[i] = ops[i] @ op if i in ops else op
        product = rho.new_ones((1, 1))
        for i, d in enumerate(dims):
            op = (
                ops[i] if i in ops else torch.eye(d, device=rho.device, dtype=rho.dtype)
            )
            product = torch.kron(product, op.contiguous())
        result = (
            result
            + torch.as_tensor(weight, dtype=rho.dtype, device=rho.device) * product
        )
    return result


def _matrix(kind: str, d: int, rho: torch.Tensor) -> torch.Tensor:
    from flagquantum.core.operators import boson, fermion

    if kind.startswith("boson_"):
        native: boson.BosonOperator = getattr(boson, kind.removeprefix("boson_"))(0)
        return native.to_matrix({0: d}).to(rho)
    if kind == "fermion_number":
        return rho.new_tensor([0, 1]).diag()
    if kind in ("fermion_create", "fermion_annihilate"):
        image = fermion._jordan_wigner_factor(0, kind == "fermion_create")
        return sum(
            (
                c * _spin(word[0][1], 2, rho.device, rho.dtype)
                for word, c in image.items()
            ),
            rho.new_zeros((2, 2)),
        )
    if kind not in ("x", "y", "z", "sx", "sy", "sz", "sp", "sm"):
        raise ValueError("unsupported local operator")
    return _spin(kind, d, rho.device, rho.dtype)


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


def purity(rho: torch.Tensor) -> torch.Tensor:
    """Trace of the square on each time and batch slice."""
    return torch.einsum("...ij,...ji->...", rho, rho).real


def entropy(rho: torch.Tensor, log_base: float | None) -> torch.Tensor:
    from flagquantum.simulation.entropy import entropy_from_probabilities

    tol = 1e-5 if rho.dtype == torch.complex64 else 1e-10
    traces = rho.diagonal(dim1=-2, dim2=-1).sum(-1)
    if not torch.allclose(rho, rho.mH, atol=tol, rtol=0) or not torch.allclose(
        traces, torch.ones_like(traces), atol=tol, rtol=0
    ):
        raise ValueError("entropy requires Hermitian states of unit trace")
    spectrum = torch.linalg.eigvalsh(rho)
    if (spectrum < -tol).any():
        raise ValueError(
            "entropy requires positive semidefinite states. Check convergence"
        )
    return entropy_from_probabilities(spectrum.clamp_min(0), log_base=log_base)


def collapse_operators(
    values: tuple[Any, ...], layout: RegisterLayout, rho: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Bind jump amplitudes without imposing Hermiticity on ladder operators."""
    result: list[torch.Tensor] = []
    dims = layout.dimensions
    for raw in values:
        if isinstance(raw, (CollapseOperator, Mapping)):
            result.extend(
                _normalize_collapse_operators(
                    [raw],
                    n_wires=len(dims),
                    dim=rho.size(-1),
                    device=rho.device,
                    dtype=rho.dtype,
                    dimensions=dims,
                    qubit_space=all(d == 2 for d in dims),
                )
            )
            continue
        result.append(operator_matrix(raw, layout, rho, field="collapse_ops"))
    return tuple(result)


def operator_matrix(
    raw: Any, layout: RegisterLayout, rho: torch.Tensor, *, field: str
) -> torch.Tensor:
    """Materialize a general system operator, including non-Hermitian ladders."""
    dims = layout.dimensions
    value = bind(raw, layout, rho)
    if isinstance(value, Observable):
        matrix = _observable_matrix(
            value,
            n_wires=len(dims),
            dtype=rho.dtype,
            device=rho.device,
            field=field,
        )
    else:
        matrix = _as_complex_matrix(
            value,
            name=field,
            dim=rho.size(-1),
            dtype=rho.dtype,
            device=rho.device,
            dimensions=dims,
        )
    return matrix
