"""Opt-in balanced forward with double working sites and a single final cast."""

from __future__ import annotations

from dataclasses import replace

import torch

from flagquantum.core.ir.circuit import Instruction

from ..kernels.dispatch import _opt_in_environment_flag
from ..matrices import rx_mat, ry_mat, rz_mat
from .controlled import controlled_bond_bound, expand_controlled_site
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


def _expand_layer(state: MPSState, gates: tuple[Instruction, ...]) -> None:
    """Expand disjoint CX endpoints together without crossing a dependency."""
    buckets: dict[tuple[bool, torch.Size], list[int]] = {}
    for gate in gates:
        for index, q in enumerate(gate.wires):
            buckets.setdefault((index == 0, state.tensors[q].shape), []).append(q)
    for (control, _), wires in buckets.items():
        sites = torch.cat([state.tensors[q] for q in wires])
        values = expand_controlled_site(sites, control=control, left=control, gate="cx")
        for q, site in zip(wires, values.split(1), strict=True):
            state.tensors[q] = site
    state.controlled_expansion_count += len(gates)
    state.eager_two_site_regions += len(gates)


def _apply_layer(
    state: MPSState, gates: tuple[Instruction, ...], *, exact: bool
) -> None:
    buckets: dict[tuple[str, torch.Size], list[Instruction]] = {}
    for gate in gates:
        site = state.tensors[gate.wires[0]]
        buckets.setdefault((gate.name, site.shape), []).append(gate)
    for (name, _), group in buckets.items():
        if name == "prebuilt":
            matrices = torch.stack([g.matrix for g in group])
        else:
            # The exact route keeps Python float angles in double precision.
            # The capped route preserves the existing complex64 gate values.
            angles = torch.tensor(
                [g.params["theta"] for g in group],
                device=state.device,
                dtype=torch.float64 if exact else torch.float32,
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
        or initial.config.max_bond not in range(1, 65)
        or initial.config.cutoff != 0
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or device.type not in {"cpu", "cuda"}
        or (device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        or any(width != 1 for width in initial.bond_dims)
        or not all(_eligible(g, device, n) for g in gates)
    ):
        return None
    exact = (
        _opt_in_environment_flag("FQ_MPS_CONTROLLED_EXPANSION")
        and controlled_bond_bound(gates, initial.config.max_bond) is not None
    )
    if not exact and (
        initial.config.max_bond > 16
        or not initial._structural_rank
        or not _balanced_forward(initial.config, initial._cap_may_bind)
    ):
        return None
    # Only the capped route needs SVD, with at most 32 rows and columns.
    # Use the batched Jacobi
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
        if pair and exact:
            _expand_layer(state, layer)
        elif pair:
            state.apply_two_bucket([cx] * len(layer), [g.wires[0] for g in layer])
        else:
            _apply_layer(state, layer, exact=exact)
        start = end
    if exact:
        state.orthogonalize_left()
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
