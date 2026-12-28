"""Exact batched density evolution on an ordered tensor product."""

from __future__ import annotations

import math

import torch

from flagquantum.core.ir.mixed import CHANNELS, MixedCircuitIR, MixedGate

from .qudit import QuditCircuit, _rows


def _left(
    circuit: QuditCircuit,
    rho: torch.Tensor,
    gate: MixedGate,
    matrix: torch.Tensor | None,
) -> torch.Tensor:
    """Apply one local operator on the ket axes, keeping bra axes as columns."""
    dims = circuit.dimensions
    state = rho.reshape(rho.size(0), *dims, -1)
    axes = tuple(i + 1 for i in gate.targets)
    front = tuple(range(1, len(axes) + 1))
    moved = state.movedim(axes, front)
    rows = moved.reshape(rho.size(0), math.prod(dims[i] for i in gate.targets), -1)
    out = circuit._apply(gate, rows) if matrix is None else matrix @ rows
    return out.reshape(moved.shape).movedim(front, axes).reshape_as(rho)


def _sandwich(
    circuit: QuditCircuit,
    rho: torch.Tensor,
    gate: MixedGate,
    matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    ket = _left(circuit, rho, gate, matrix)
    return _left(circuit, ket.mH, gate, matrix).mH


def _local_noise(
    rho: torch.Tensor, dims: tuple[int, ...], gate: MixedGate
) -> torch.Tensor:
    """Operate on local blocks without constructing a full Kraus basis."""
    i = gate.targets[0]
    d = dims[i]
    axes = (1 + i, 1 + len(dims) + i)
    state = rho.reshape(rho.size(0), *dims, *dims)
    moved = state.movedim(axes, (1, 2))
    blocks = moved.reshape(rho.size(0), d, d, -1)
    key = "gamma" if gate.name == "amplitude_damping" else "probability"
    p = torch.as_tensor(
        gate.params[key], device=rho.device, dtype=rho.real.dtype
    ).reshape(-1, 1, 1, 1)
    if gate.name == "amplitude_damping":
        source, dest = gate.params.get("levels", (1, 0))
        # A no-jump contraction and a population transfer from source to dest.
        indices = torch.arange(d, device=rho.device)
        is_source = indices == source
        both = is_source[:, None] & is_source[None, :]
        one = is_source[:, None] ^ is_source[None, :]
        scale = torch.where(one[..., None], (1 - p).sqrt(), 1 - p * both[..., None])
        transfer = indices == dest
        target = transfer[:, None] & transfer[None, :]
        out: torch.Tensor = (
            scale * blocks
            + p * target[..., None] * blocks[:, source, source][:, None, None, :]
        )
    elif gate.name == "bit_flip":
        out = (1 - p) * blocks + p * blocks.flip((1, 2))
    else:
        eye = torch.eye(d, device=rho.device, dtype=rho.real.dtype)[..., None]
        if gate.name == "depolarizing":
            # Uniform non-identity Weyl error, consistent with qubit Pauli p/3.
            mix = p * (d * d / (d * d - 1))
            trace = blocks.diagonal(dim1=1, dim2=2).sum(-1)
            out = (1 - mix) * blocks + mix * eye * trace[:, None, None, :] / d
        else:
            strength = 2 * p if gate.name == "phase_flip" else p
            out = blocks * (1 - strength * (1 - eye))
    return out.reshape(moved.shape).movedim((1, 2), axes).reshape_as(rho)


def evolve(circuit: QuditCircuit, ir: MixedCircuitIR) -> torch.Tensor:
    """Return (batch,D,D) without materializing a global superoperator."""
    b, d = ir.shape
    x = ir.initial_state
    if x is None:
        rho = torch.zeros((b, d, d), dtype=circuit.dtype, device=circuit.device)
        rho[:, 0, 0] = 1
    else:
        x = x.to(device=circuit.device, dtype=circuit.dtype)
        if ir.density_input:
            rho = x.expand(b, d, d).clone()
        else:
            psi = x.expand(b, d)
            rho = psi[:, :, None] * psi[:, None, :].conj()
    for gate in ir.instructions:
        if gate.name == "kraus":
            operators = iter(gate.params["operators"])
            updated = _sandwich(circuit, rho, gate, next(operators).to(rho))
            for op in operators:
                updated = updated + _sandwich(circuit, rho, gate, op.to(rho))
            rho = updated
        elif gate.name in CHANNELS:
            rho = _local_noise(rho, ir.dimensions, gate)
        elif gate.name == "swap":
            i, j = gate.targets
            n = len(ir.dimensions)
            rho = (
                rho.reshape(b, *ir.dimensions, *ir.dimensions)
                .transpose(i + 1, j + 1)
                .transpose(n + i + 1, n + j + 1)
                .reshape(b, d, d)
            )
        else:
            rho = _sandwich(circuit, rho, gate)
    return rho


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


def probabilities(
    rho: torch.Tensor, dims: tuple[int, ...], axes: tuple[int, ...]
) -> torch.Tensor:
    values = rho.diagonal(dim1=1, dim2=2).real.clamp_min(0)
    return _rows(values.reshape(rho.size(0), *dims), axes).sum(-1)
