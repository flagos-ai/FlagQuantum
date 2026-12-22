"""Run uniform layers of independent one-site gates through exact permutations."""

from __future__ import annotations

from cmath import isfinite
from typing import TYPE_CHECKING

import torch

from flagquantum.core.ir.circuit import Instruction

from ..kernels.dispatch import _opt_in_environment_flag

if TYPE_CHECKING:
    from .state import MPSState

_SWAP = [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
_COL0 = [1, 0, 0, 0]
_COL1 = [0, 1, 0, 0]
_COL2 = [0, 0, 1, 0]


def try_product_layers(
    gates: tuple[Instruction, ...], state: MPSState, *, fuse: bool
) -> bool:
    """Prove all pairs before writing. Never cache a carried operator's value."""
    n = state.n_qubits
    if (
        torch.is_grad_enabled()
        or state.bsz != 1
        or (
            state.dtype != torch.complex64
            and not (
                state.dtype == torch.complex128
                and _opt_in_environment_flag("FQ_MPS_DOUBLE_PRODUCT_LAYERS")
            )
        )
        or state.config.cutoff != 0
        or (state.config.max_bond is not None and state.config.max_bond < 1)
        or not 10 <= n <= 64
        or not n < len(gates) <= 256
        or any(width != 1 for width in state.bond_dims)
    ):
        return False

    device, dtype = state.device, state.dtype
    pairs: list[torch.Tensor] = []
    single: list[torch.Tensor] = []
    for g in gates:
        matrix = g.matrix
        arity = len(g.wires)
        if (
            g.name != "prebuilt"
            or arity not in (1, 2)
            or g.metadata
            or g.params
            or getattr(g, "parameter_slots", {})
            or type(matrix) is not torch.Tensor
            or matrix.requires_grad
            or matrix.device != device
            or matrix.dtype != dtype
            or matrix.layout != torch.strided
            or matrix.shape != (2**arity, 2**arity)
        ):
            return False
        if arity == 2:
            if g.wires[0] == g.wires[1]:
                return False
            pairs.append(matrix)
        else:
            single.append(matrix)
    if not pairs or len(gates) - len(pairs) < n:
        return False

    # One bounded host read covers swaps, both identity-on-support tests
    # and the actual initial product factors, including nonzero inputs.
    sites = torch.cat(state.tensors).reshape(n, 2, 1)
    finite = torch.isfinite(torch.stack(single)).all().reshape(1)
    values = torch.cat((sites.flatten(), torch.stack(pairs).flatten(), finite)).tolist()
    if not values.pop() or not all(map(isfinite, values[: 2 * n])):
        return False
    zero = [v == 0 for v in values[1 : 2 * n : 2]]
    order = list(range(n))
    paths: list[list[list[torch.Tensor]]] = [[] for _ in order]
    singles = iter(single)
    pos = 2 * n
    last = -1
    skipped = remote = False
    for g in gates:
        wire = g.wires[0]
        state._validate_qubit(wire)
        a = order[wire]
        if len(g.wires) == 1:
            matrix = next(singles)
            zero[a] = False
            if fuse and last == wire:
                paths[a][-1].append(matrix)
            else:
                paths[a].append([matrix])
            last = wire
            continue
        last = -1
        other = g.wires[1]
        state._validate_qubit(other)
        remote |= abs(wire - other) > 1
        b = order[other]
        op = values[pos : pos + 16]
        pos += 16
        if op == _SWAP:
            order[wire], order[other] = b, a
        elif not (
            op[::4] == _COL0
            and ((zero[a] and op[1::4] == _COL1) or (zero[b] and op[2::4] == _COL2))
            and all(map(isfinite, op))
        ):
            return False
        else:
            skipped = True

    # Keep local-only controlled circuits on their usual split path.
    if skipped and not remote:
        return False
    depth = len(paths[0])
    if depth == 0 or any(len(path) != depth for path in paths):
        return False
    layers = []
    for layer in zip(*paths, strict=True):
        for group in layer:
            gate = group[0]
            for following in group[1:]:
                gate = following @ gate
            layers.append(gate)
    for block in torch.stack(layers).view(depth, n, 2, 2).unbind():
        sites = torch.bmm(block, sites)
    result = sites.reshape(n, 1, 1, 2, 1).unbind()
    state.tensors[:] = [result[i] for i in order]
    state.eager_two_site_regions += len(pairs)
    state._canonical_center_valid = False
    state.orthogonality_center = None
    return True
