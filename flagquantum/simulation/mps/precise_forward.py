"""Opt-in balanced forward with double working sites and a single final cast."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import torch

from flagquantum.core.ir.circuit import Instruction

from ..kernels.dispatch import _opt_in_environment_flag
from ..matrices import rx_mat, ry_mat, rz_mat
from .controlled import controlled_bond_bound, expand_controlled_site
from .state import MPSState, _balanced_forward

_ROTATIONS = {"rx": rx_mat, "ry": ry_mat, "rz": rz_mat}


def _eligible(gate: Instruction, device: torch.device, n: int) -> bool:
    if gate.metadata or getattr(gate, "parameter_slots", {}):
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


def wide_exact_bound(
    gates: tuple[Instruction, ...], device: torch.device, n: int, cap: int
) -> int | None:
    """Bound one complex128 working chain to 128 MiB, excluding temporaries."""
    if (
        cap <= 64
        or not _opt_in_environment_flag("FQ_MPS_WIDE_EXACT")
        or not _opt_in_environment_flag("FQ_MPS_CONTROLLED_EXPANSION")
        or not all(_eligible(g, device, n) for g in gates)
    ):
        return None
    width = controlled_bond_bound(gates, cap, expansion_limit=256)
    if width is None or n * width**2 > 1 << 22:
        return None
    return width


def _expand_layer(
    state: MPSState, gates: tuple[Instruction, ...], *, disjoint: bool = False
) -> None:
    """Batch local CX factors by their position on each wire.

    Expansion appends matching branch indices to two independent tensors.
    Only endpoints on the same wire have a data dependency. Their order
    must agree even across repeated cuts, until the next local gate.
    """
    levels: list[list[tuple[int, bool]]] = []
    if disjoint:
        levels.append([(q, i == 0) for g in gates for i, q in enumerate(g.wires)])
    else:
        depth: dict[int, int] = {}
        for gate in gates:
            for index, q in enumerate(gate.wires):
                level = depth.get(q, 0)
                if level == len(levels):
                    levels.append([])
                levels[level].append((q, index == 0))
                depth[q] = level + 1
    for endpoints in levels:
        buckets: dict[tuple[bool, torch.Size], list[int]] = {}
        for q, control in endpoints:
            buckets.setdefault((control, state.tensors[q].shape), []).append(q)
        for (control, _), wires in buckets.items():
            sites = torch.cat([state.tensors[q] for q in wires])
            values = expand_controlled_site(
                sites, control=control, left=control, gate="cx"
            )
            for q, site in zip(wires, torch.split(values, 1), strict=True):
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
            matrices = torch.stack(cast(list[torch.Tensor], [g.matrix for g in group]))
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
        output = torch.einsum("bij,bljr->blir", matrices.to(torch.complex128), sites)
        for q, site in zip(wires, torch.split(output, 1), strict=True):
            state.tensors[q] = site
        state.spatial_one_site_bucket_count += 1
        state.spatial_one_site_bucketed_gate_count += len(group)


def _width_two_prefix(state: MPSState) -> bool:
    """Canonicalize a uniform width-two chain, committing only checked factors."""
    sites = state.tensors
    if len(sites) < 3 or any(width != 2 for width in state.bond_dims):
        return False

    # Pad the missing left leg with zeros. Each site's transfer maps the
    # flattened left Gram matrix to the right Gram matrix. A parallel scan
    # composes the maps in circuit order with logarithmic dependency depth.
    first = torch.cat((sites[0], torch.zeros_like(sites[0])), dim=1)
    x = torch.cat([first, *sites[1:-1]])
    maps = torch.einsum("nlpr,nkps->nlkrs", x.conj(), x).reshape(-1, 4, 4)
    stride = 1
    while stride < len(maps):
        tail = torch.bmm(maps[:-stride], maps[stride:])
        maps = torch.cat((maps[:stride], tail))
        stride *= 2
    gram = maps[:, 0].reshape(-1, 2, 2)

    # A zero diagonal of a positive semidefinite Gram matrix also implies
    # a zero off-diagonal. Handle that exact case without regularization.
    a = gram[:, 0, 0].real.sqrt()
    divisor = torch.where(a == 0, 1, a)
    b = torch.where(a == 0, 0, gram[:, 0, 1] / divisor)
    c = (gram[:, 1, 1].real - b.abs().square()).sqrt()
    upper = torch.stack((a, b, torch.zeros_like(b), c), dim=-1).reshape(-1, 2, 2)
    weighted = torch.cat((x[:1].reshape(1, 2, 4), upper[:-1] @ x[1:].reshape(-1, 2, 4)))
    weighted = weighted.reshape(-1, 4, 2)
    left = weighted[:, :, 0] / divisor[:, None]
    right = (weighted[:, :, 1] - left * b[:, None]) / torch.where(c == 0, 1, c)[:, None]

    # A zero row of the triangular transfer leaves one isometry column
    # free. Complete it in the physical subspace of the first two rows,
    # so the padded first site still has zero rows on its missing leg.
    def complete(column: torch.Tensor) -> torch.Tensor:
        u, v = column[:, 0].conj(), column[:, 1].conj()
        norm = (u.abs().square() + v.abs().square()).sqrt()
        divisor = torch.where(norm == 0, 1, norm)
        zero = torch.zeros_like(u)
        return torch.stack(
            (
                torch.where(norm == 0, 1, -v / divisor),
                u / divisor,
                zero,
                zero,
            ),
            dim=-1,
        )

    left = torch.where((a == 0)[:, None], complete(right), left)
    right = torch.where((c == 0)[:, None], complete(left), right)
    q = torch.stack((left, right), dim=-1)
    eye = torch.eye(2, dtype=x.dtype, device=x.device)
    defect = (q.mH @ q - eye).abs().amax()
    residual = (q @ upper - weighted).abs().amax(dim=(1, 2))
    scale = weighted.abs().amax(dim=(1, 2))
    last = upper[-1:] @ sites[-1].reshape(1, 2, 2)
    if not bool(
        (defect < 1e-9) & (residual <= 1e-12 * scale).all() & torch.isfinite(last).all()
    ):
        return False

    canonical = q.reshape(-1, 2, 2, 2)
    state.tensors = [
        canonical[:1, :1],
        *torch.split(canonical[1:], 1),
        last.reshape(1, 2, 2, 1),
    ]
    state.orthogonality_center = state.n_qubits - 1
    state._canonical_center_valid = True
    return True


def precise_forward(
    initial: MPSState, gates: tuple[Instruction, ...], *, width_two_only: bool = False
) -> MPSState | None:
    """Run adjacent CX and local layers from a fresh product state."""
    cap = initial.config.max_bond
    device = initial.device
    n = initial.n_qubits
    if (
        not gates
        or initial.bsz != 1
        or initial.dtype != torch.complex64
        or cap is None
        or cap not in range(1, 257)
        or initial.config.cutoff != 0
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or device.type not in {"cpu", "cuda"}
        or (device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        or any(width != 1 for width in initial.bond_dims)
        or (width_two_only and controlled_bond_bound(gates, 2) != 2)
        or not all(_eligible(g, device, n) for g in gates)
    ):
        return None
    if width_two_only:
        # With forward adjacent CX, one doubling per cut gives exactly
        # n-1 pairs and no repeated cut. Do not opt into a capped solve.
        if (
            cap < 2
            or not _opt_in_environment_flag("FQ_MPS_CONTROLLED_EXPANSION")
            or sum(g.name == "cx" for g in gates) != n - 1
        ):
            return None
        exact = True
    elif cap > 64:
        if wide_exact_bound(gates, device, n, cap) is None:
            return None
        exact = True
    else:
        exact = (
            _opt_in_environment_flag("FQ_MPS_CONTROLLED_EXPANSION")
            and controlled_bond_bound(gates, cap) is not None
        )
    if not exact and (
        cap > 16
        or not initial._structural_rank
        or not _balanced_forward(initial.config, initial._cap_may_bind)
    ):
        return None
    # Only the capped route needs SVD, with at most 32 rows and columns.
    # Use the batched Jacobi
    # solver with the usual checked gesvd fallback in factorization.py.
    config = replace(initial.config, svd_driver="gesvdj")
    sites = torch.cat(initial.tensors).to(torch.complex128)
    state = MPSState(list(torch.split(sites, 1)), config=config)
    state._structural_rank = True
    cx = state._fixed_gate_matrix("cx")
    start = 0
    while start < len(gates):
        pair = gates[start].name == "cx"
        seen: set[int] = set()
        end = start
        while end < len(gates):
            gate = gates[end]
            if (gate.name == "cx") != pair:
                break
            if not (pair and exact) and not seen.isdisjoint(gate.wires):
                break
            seen.update(gate.wires)
            end += 1
        layer = gates[start:end]
        if pair and exact:
            _expand_layer(state, layer, disjoint=len(seen) == 2 * len(layer))
        elif pair:
            state.apply_two_bucket([cx] * len(layer), [g.wires[0] for g in layer])
        else:
            _apply_layer(state, layer, exact=exact)
        start = end
    if exact and not (
        n >= 64
        and device.type == "cuda"
        and _opt_in_environment_flag("FQ_MPS_WIDTH_TWO_PREFIX", "1")
        and _width_two_prefix(state)
    ):
        state.orthogonalize_left()
    # Combine equal shapes to avoid launching a conversion per wire.
    groups: dict[torch.Size, list[int]] = {}
    for q, site in enumerate(state.tensors):
        groups.setdefault(site.shape, []).append(q)
    for wires in groups.values():
        values = torch.cat([state.tensors[q] for q in wires]).to(torch.complex64)
        for q, site in zip(wires, torch.split(values, 1), strict=True):
            state.tensors[q] = site
    state._structural_rank = False
    state.config = initial.config
    return state
