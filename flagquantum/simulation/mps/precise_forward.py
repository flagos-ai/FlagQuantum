"""Opt-in balanced forward with double working sites and a single final cast."""

from __future__ import annotations

from dataclasses import replace

import torch

from flagquantum.core.ir.circuit import Instruction

from ..matrices import rx_mat, ry_mat, rz_mat
from .state import MPSState, _balanced_forward

_ROTATIONS = {"rx": rx_mat, "ry": ry_mat, "rz": rz_mat}


def _eligible(gate: Instruction, device: torch.device, n: int) -> bool:
    if gate.metadata or getattr(gate, "parameter_slots", ()):
        return False
    if any(not 0 <= q < n for q in gate.wires):
        return False
    if gate.name == "cx":
        return (
            len(gate.wires) == 2
            and gate.wires[1] == gate.wires[0] + 1
            and gate.matrix is None
            and not gate.params
        )
    if len(gate.wires) != 1:
        return False
    if gate.name == "prebuilt":
        matrix = gate.matrix
        return (
            not gate.params
            and isinstance(matrix, torch.Tensor)
            and matrix.dtype == torch.complex64
            and matrix.device == device
            and matrix.layout == torch.strided
            and matrix.shape == (2, 2)
            and not matrix.requires_grad
        )
    return (
        gate.name in _ROTATIONS
        and gate.matrix is None
        and len(gate.params) == 1
        and type(gate.params.get("theta")) is float
    )


def _apply_layer(state: MPSState, gates: tuple[Instruction, ...]) -> None:
    buckets: dict[tuple[str, torch.Size], list[Instruction]] = {}
    for gate in gates:
        site = state.tensors[gate.wires[0]]
        buckets.setdefault((gate.name, site.shape), []).append(gate)
    for (name, _), group in buckets.items():
        if name == "prebuilt":
            matrices = torch.stack([g.matrix for g in group])
        else:
            # Preserve the requested complex64 gate values. Only the evolving
            # state and its contractions use higher working precision.
            angles = torch.tensor(
                [g.params["theta"] for g in group],
                device=state.device,
                dtype=torch.float32,
            )
            matrices = _ROTATIONS[name](angles[:, None])
        wires = [g.wires[0] for g in group]
        sites = torch.cat([state.tensors[q] for q in wires])
        output = torch.einsum("bij,bljr->blir", matrices.cdouble(), sites)
        for q, site in zip(wires, output.split(1), strict=True):
            state.tensors[q] = site
        state.spatial_one_site_bucket_count += 1
        state.spatial_one_site_bucketed_gate_count += len(group)


def precise_forward(
    initial: MPSState, gates: tuple[Instruction, ...]
) -> MPSState | None:
    """Run adjacent CX and local layers from a fresh product state."""
    device = initial.device
    n = initial.n_qubits
    if (
        not gates
        or initial.bsz != 1
        or initial.dtype != torch.complex64
        or initial.config.max_bond not in range(1, 17)
        or not initial._structural_rank
        or not _balanced_forward(initial.config, initial._cap_may_bind)
        or torch.is_inference_mode_enabled()
        or device.type not in {"cpu", "cuda"}
        or (device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        or any(width != 1 for width in initial.bond_dims)
        or not all(_eligible(g, device, n) for g in gates)
    ):
        return None
    # Matrices have at most 32 rows and columns. Use the batched Jacobi
    # solver with the usual checked gesvd fallback in factorization.py.
    config = replace(initial.config, svd_driver="gesvdj")
    sites = torch.cat(initial.tensors).cdouble()
    state = MPSState(list(sites.split(1)), config=config)
    state._structural_rank = True
    cx = state._fixed_gate_matrix("cx")
    start = 0
    while start < len(gates):
        pair = gates[start].name == "cx"
        seen: set[int] = set()
        end = start
        while end < len(gates):
            gate = gates[end]
            if (gate.name == "cx") != pair or not seen.isdisjoint(gate.wires):
                break
            seen.update(gate.wires)
            end += 1
        layer = gates[start:end]
        if pair:
            state.apply_two_bucket([cx] * len(layer), [g.wires[0] for g in layer])
        else:
            _apply_layer(state, layer)
        start = end
    # Combine equal shapes to avoid launching a conversion per wire.
    groups: dict[torch.Size, list[int]] = {}
    for q, site in enumerate(state.tensors):
        groups.setdefault(site.shape, []).append(q)
    for wires in groups.values():
        values = torch.cat([state.tensors[q] for q in wires]).cfloat()
        for q, site in zip(wires, values.split(1), strict=True):
            state.tensors[q] = site
    state._structural_rank = False
    state.config = initial.config
    return state
