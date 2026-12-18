"""Device-side matrix binding for a fixed scalar Triton program."""

from __future__ import annotations

from collections.abc import Callable

import torch

from flagquantum.core.ir.circuit import CircuitIR

from ...kernels.triton.statevector import runtime_tile_aot as aot
from ...kernels.triton.statevector.aot import launch as cuda_launch
from ...kernels.triton.statevector.aot.catalog import WideArtifactKind
from ...matrices import cphase_mat, rx_mat, rxx_mat, ry_mat, rz_mat, rzz_mat, u3_mat
from . import cut
from .dense import _can_precompose
from .layers import _matrix

_BUILDERS = {
    "u3": u3_mat,
    "rx": rx_mat,
    "ry": ry_mat,
    "rz": rz_mat,
    "rxx": rxx_mat,
    "rzz": rzz_mat,
    "cphase": cphase_mat,
}
Slots = tuple[tuple[int, str], ...]
Evolution = Callable[[list[torch.Tensor]], torch.Tensor]


def parameter_slots(program: CircuitIR) -> Slots:
    """Describe a flat parameter vector in compiled instruction order."""
    if program.dtype != "complex64" or program.measurements:
        raise ValueError(
            "Expected an unbatched complex64 statevector program without measurements"
        )
    slots: list[tuple[int, str]] = []
    for index, item in enumerate(program.instructions):
        name = item.name
        if not _can_precompose(item) or name not in (*_BUILDERS, "h", "cx", "cz"):
            raise ValueError(f"Unsupported parameter graph instruction: {name}")
        keys = (
            ("theta", "phi", "lbd")
            if name == "u3"
            else ("theta",) if name in _BUILDERS else ()
        )
        if set(keys) != set(item.params):
            raise ValueError(f"Unexpected parameters for {name}")
        slots.extend((index, key) for key in keys)
    if not slots:
        raise ValueError("No dynamic parameters in the compiled program")
    return tuple(slots)


def matrix_binder(
    program: CircuitIR, slots: Slots, device: torch.device
) -> Callable[[torch.Tensor], list[torch.Tensor]]:
    """Keep constant gates and gathers alive for the lifetime of the graph."""
    indices: dict[str, list[int]] = {}
    for offset, (i, _) in enumerate(slots):
        indices.setdefault(program.instructions[i].name, []).append(offset)
    batches = {
        name: (
            None
            if len(offsets) == len(slots)
            else torch.tensor(offsets, device=device, dtype=torch.long)
        )
        for name, offsets in indices.items()
    }
    fixed = {}
    for item in program.instructions:
        if item.name not in _BUILDERS and item.name not in fixed:
            fixed[item.name] = _matrix((item.name, item.wires, ())).to(
                device=device,
                dtype=torch.complex64,
            )
    names = tuple(i.name for i in program.instructions)

    def bind(values: torch.Tensor) -> list[torch.Tensor]:
        groups = {}
        for name, index in batches.items():
            angles = values if index is None else values.index_select(0, index)
            angles = angles.view(-1, 3 if name == "u3" else 1)
            groups[name] = iter(_BUILDERS[name](angles).unbind())
        return [next(groups[name]) if name in groups else fixed[name] for name in names]

    return bind


def kron_pair(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (left[..., :, None, :, None] * right[..., None, :, None, :]).reshape(
        *left.shape[:-2], 4, 4
    )


def bind_factors(
    plan: cut._Layout,
    names: tuple[str, ...],
    ops: list[torch.Tensor],
    identity: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Follow the scalar layout without copying parameter data to the host."""
    ops = [*ops, identity]
    for i, prev in plan.unary:
        ops[i] = ops[i] @ ops[prev]
    matrices = [identity] * plan.size
    if plan.pairs:
        gates, left_indices, right_indices, dest_indices = zip(*plan.pairs, strict=True)

        def stack(indices: tuple[int, ...]) -> torch.Tensor:
            return torch.stack([ops[i] for i in indices])

        pairs = stack(gates) @ kron_pair(stack(left_indices), stack(right_indices))
        for index, value in zip(dest_indices, pairs.unbind(), strict=True):
            matrices[index] = value
    for i, left, right, dest in plan.branches:
        op = ops[i]
        if names[i] == "rxx":
            matrices[dest] = ops[left]
            matrices[dest + 1] = ops[left].flip(0)
            matrices[dest + 3] = op[:2, 2:] @ ops[right]
        else:
            matrices[dest] = ops[left] * identity[:, :1]
            matrices[dest + 1] = ops[left] * identity[:, 1:]
            matrices[dest + 3] = op[2:, 2:] @ ops[right]
        matrices[dest + 2] = op[:2, :2] @ ops[right]
    for i, dest in plan.singles:
        matrices[dest] = ops[i]
    for dest, index, single, reverse in plan.products:
        update = matrices[index]
        if single:
            update = kron_pair(update, identity)
        if reverse:
            update = update.view(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4)
        matrices[dest] = update @ matrices[dest]
    return tuple(m.contiguous() for m in matrices)


def factor_evolution(
    program: CircuitIR, device: torch.device, *, partition: cut._Partition | None = None
) -> Evolution:
    """Resolve kernels, partitions and permutations before stream capture."""
    n = program.n_wires
    instructions = program.instructions
    partition = partition or cut._choose_split(instructions, n) or cut._Partition(0)
    positions = partition.positions or tuple(range(n))
    structure = tuple(
        (i.name, tuple(positions[w] for w in i.wires)) for i in instructions
    )
    names = tuple(i.name for i in instructions)
    plan = cut._layout(n, structure, partition.split, partition.limit)
    prefix = tuple(s for s in plan.steps if s.side != cut._FULL)
    suffix = (
        cut._suffix(plan.steps[len(prefix) :], n, device)
        if len(prefix) < len(plan.steps)
        else ()
    )
    if suffix is None:
        raise ValueError("No calibrated Triton factor schedule")
    kinds: tuple[WideArtifactKind, ...] = tuple(
        dict.fromkeys(("matrix1", "matrix2", *(k for k, _, _ in suffix)))
    )
    functions = aot.wide_matrix_aot_functions(device, kinds)
    if functions is None:
        raise ValueError("Missing precompiled matrix kernels")
    permutation = None
    expansion = None
    if partition.positions:
        expansion = aot.product_expansion_aot_function(device)
        if expansion is None:
            raise ValueError("Missing precompiled permutation kernel")
        permutation = cut._permutation(positions, device)
    identity = torch.eye(2, device=device, dtype=torch.complex64)

    def evolve(ops: list[torch.Tensor]) -> torch.Tensor:
        matrices = bind_factors(plan, names, ops, identity)
        if partition.split:
            left, right = cut._evolve_factors(
                n, partition.split, prefix, matrices, functions, device
            )
            state = (left.T @ right).reshape(1, -1)
        else:
            state = torch.zeros((1, 1 << n), device=device, dtype=torch.complex64)
            state[0, :1].fill_(1)
        for kind, offsets, bits in suffix:
            state = cuda_launch.launch_wide_matrix_aot(
                functions[kind], kind, state, tuple(matrices[i] for i in offsets), bits
            )
        if expansion is not None and permutation is not None:
            state = cuda_launch.launch_product_expansion_aot(
                expansion, state, permutation, n
            )
        return state

    return evolve
