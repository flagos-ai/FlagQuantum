"""Capture-safe lowering for repeated phase layers and shared controls."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from ...kernels.triton.statevector.aot.catalog import WideArtifactKind

if TYPE_CHECKING:
    from ctypes import c_void_p

    from .dense import _GateKey

from flagquantum.core.ir.circuit import CircuitIR, Instruction

from ...kernels.triton.statevector import runtime_tile_aot as aot
from ...kernels.triton.statevector.aot import launch as cuda_launch
from . import cut, layers
from .binding import Evolution, factor_evolution, kron_pair

_RotationLayout = tuple[tuple[WideArtifactKind, tuple[int, ...]], ...]


def _rotations(n: int, qubits: Iterable[int]) -> _RotationLayout:
    # Use exactly the scalar planner's low-bit placement.

    layout = layers._rotation_steps(
        n, dict.fromkeys(qubits, torch.eye(2, device="cpu"))
    )
    return tuple((kind, bits) for kind, _, bits in layout)


def _rotate(
    state: torch.Tensor,
    n: int,
    layout: _RotationLayout,
    ops: dict[int, torch.Tensor],
    functions: dict[WideArtifactKind, c_void_p],
) -> torch.Tensor:
    for kind, bits in layout:
        gates = [ops[n - 1 - bit] for bit in bits]
        matrices = (
            (gates[0],)
            if len(gates) == 1
            else tuple(
                kron_pair(a, b) for a, b in zip(gates[::2], gates[1::2], strict=True)
            )
        )
        state = cuda_launch.launch_wide_matrix_aot(
            functions[kind], kind, state, matrices, bits
        )
    return state


def _phase_layer(
    n: int, edges: list[tuple[int, tuple[int, ...]]], device: torch.device
) -> Evolution | None:
    """Precompute sign maps and the fixed part of the parity kernel payload."""
    split = n // 2
    widths = (split, n - split)
    local: tuple[list[tuple[int, int, int]], ...] = ([], [])
    crossing: list[int] = []
    header = torch.zeros(98, dtype=torch.float32, device="cpu")
    header[2:96:6] = header[4:96:6] = 1
    header[96] = split
    for i, (a, b) in edges:
        a, b = n - 1 - a, n - 1 - b
        if (a < split) == (b < split):
            side = int(a >= split)
            local[side].append((i, a - side * split, b - side * split))
        else:
            if len(crossing) == 16:
                return None
            j = 6 * len(crossing)
            header[j], header[j + 1] = a, b
            crossing.append(i)
    base = header.to(device)
    blocks = []
    for width, items in zip(widths, local, strict=True):
        groups = []
        for start in range(0, len(items), 8):
            chunk = items[start : start + 8]
            block_edges = tuple((a, b) for _, a, b in chunk)
            codes = layers._parity_index(width, block_edges)
            groups.append(
                (
                    tuple(i for i, _, _ in chunk),
                    codes.to(device),
                )
            )
        blocks.append(
            (groups, torch.ones(1 << width, device=device, dtype=torch.complex64))
        )

    def payload(ops: list[torch.Tensor]) -> torch.Tensor:
        # The two diagonal entries are the even and odd phases.
        def phases(indices: Iterable[int]) -> torch.Tensor:
            return torch.stack([ops[i] for i in indices]).diagonal(dim1=1, dim2=2)[
                :, :2
            ]

        head = base.clone()
        if crossing:
            head[:96].view(16, 6)[: len(crossing), 2:] = torch.view_as_real(
                phases(crossing)
            ).reshape(-1, 4)
        chunks = [head]
        for groups, ones in blocks:
            table = ones
            for indices, codes in groups:
                first, *rest = phases(indices).unbind()
                product = first
                for factor in rest:
                    product = (product[:, None] * factor[None, :]).flatten()
                table = table * product.index_select(0, codes)
            chunks.append(torch.view_as_real(table).flatten())
        return torch.cat(chunks)

    return payload


_Groups = tuple[tuple[bool, tuple[int, ...]], ...]


def _compact_prefix(
    program: CircuitIR, groups: _Groups, device: torch.device
) -> tuple[int, Evolution | None]:
    """Contract complete phase and mixer groups before expanding the state."""
    n = program.n_wires
    items = program.instructions
    choice = cut._phase_prefix(n, tuple(i.wires for i in items[n:]), groups)
    if choice is None:
        return 0, None
    partition, stop, selected = choice
    subprogram = replace(program, instructions=tuple(items[i] for i in selected))
    try:
        evolve = factor_evolution(subprogram, device, partition=partition)
    except ValueError:
        # A permutation kernel may be unavailable on this installation.
        return 0, None
    return stop, lambda ops: evolve([ops[i] for i in selected])


def _ising(program: CircuitIR, device: torch.device) -> Evolution | None:
    n = program.n_wires
    items = program.instructions
    if {i.wires[0] for i in items[:n] if i.name == "h"} != set(range(n)):
        return None
    wires = tuple(i.wires for i in items[n:])
    groups = layers._parity_groups(n, wires)
    stop, prefix = _compact_prefix(program, groups, device)
    if stop == len(groups):
        return prefix
    steps: list[
        tuple[
            Evolution | None,
            _RotationLayout | None,
            list[tuple[int, tuple[int, ...]]] | None,
        ]
    ] = []
    kinds: set[WideArtifactKind] = {"parity-phases"}
    for phase, indices in groups[stop:]:
        group = [(i + n, wires[i]) for i in indices]
        if phase:
            payload = _phase_layer(n, group, device)
            if payload is None:
                return None
            steps.append((payload, None, None))
        else:
            layout = _rotations(n, [w for _, (w,) in group])
            kinds.update(k for k, _ in layout)
            steps.append((None, layout, group))
    functions = aot.wide_matrix_aot_functions(device, tuple(sorted(kinds)))
    if functions is None:
        return None

    def evolve(ops: list[torch.Tensor]) -> torch.Tensor:
        state = (
            prefix(ops)
            if prefix is not None
            else torch.full(
                (1, 1 << n), 2 ** (-n / 2), device=device, dtype=torch.complex64
            )
        )
        for payload, layout, group in steps:
            if payload is not None:
                state = cuda_launch.launch_wide_matrix_aot(
                    functions["parity-phases"],
                    "parity-phases",
                    state,
                    (payload(ops),),
                    (),
                )
            else:
                assert group is not None and layout is not None
                local: dict[int, torch.Tensor] = {}
                for i, (wire,) in group:
                    local[wire] = ops[i] @ local[wire] if wire in local else ops[i]
                state = _rotate(state, n, layout, local, functions)
        return state

    return evolve


def _prefix(
    items: tuple[Instruction, ...], control: int, n: int, device: torch.device
) -> tuple[int, Evolution]:
    """Project at most seven times. Keep the target factors on the device."""
    projected = False
    rank = 1
    stop = len(items)
    actions: list[tuple[int | None, int, int]] = []
    for index, item in enumerate(items):
        wires = item.wires
        if len(wires) == 1:
            if wires[0] == control:
                projected = False
            actions.append((index, wires[0], 0))
        else:
            if not projected:
                if rank == 128:
                    stop = index
                    break
                rank *= 2
                actions.append((None, control, rank))
                projected = True
            actions.append(
                (index, wires[1] if wires[0] == control else wires[0], rank // 2)
            )
    identity = torch.eye(2, device=device, dtype=torch.complex64)

    def product(vectors: list[torch.Tensor]) -> torch.Tensor:
        value = vectors[0]
        for v in vectors[1:]:
            value = (value[:, :, None] * v[:, None, :]).flatten(1)
        return value

    def evolve(ops: list[torch.Tensor]) -> torch.Tensor:
        vectors = [identity[:1]] * n
        for index, wire, half in actions:
            if index is None:
                vectors = [torch.cat((v, v)) for v in vectors]
                vectors[control] = vectors[control] * identity.repeat_interleave(
                    half // 2, dim=0
                )
            elif half:
                v = vectors[wire]
                vectors[wire] = torch.cat((v[:half], v[half:] @ ops[index][2:, 2:].T))
            else:
                vectors[wire] = vectors[wire] @ ops[index].T
        return (product(vectors[: n // 2]).T @ product(vectors[n // 2 :])).reshape(
            1, -1
        )

    return stop, evolve


def _star(program: CircuitIR, control: int, device: torch.device) -> Evolution | None:
    n = program.n_wires
    items = program.instructions
    stop, prefix = _prefix(items, control, n, device)
    identity = torch.eye(2, device=device, dtype=torch.complex64)
    h = torch.tensor([[1, 1], [1, -1]], device=device, dtype=torch.complex64) * (
        2**-0.5
    )
    # A CX is H-CZ-H on its leaf. Defer the second H until the next update.
    pending: dict[int, tuple[int, ...]] = {}
    before: dict[int, tuple[int, ...]] = {}
    phases: list[_GateKey] = []
    steps = []
    kinds: set[WideArtifactKind] = {"matrix1", "phase-rotation"}

    def flush(mixer: int | None) -> None:
        if len(before) % 2 and len(before) < n:
            before[next(w for w in range(n) if w not in before)] = ()
        layout = _rotations(n, before)
        kinds.update(k for k, _ in layout)
        table = layers._phase_tables(n, control, phases).to(device) if phases else None
        steps.append((layout, dict(before), table, mixer))
        before.clear()
        phases.clear()

    for i in range(stop, len(items)):
        item = items[i]
        wires = item.wires
        if len(wires) == 1:
            if wires[0] == control:
                flush(i)
            else:
                pending[wires[0]] = (*pending.get(wires[0], ()), i)
            continue
        leaf = wires[1] if wires[0] == control else wires[0]
        if leaf in before:
            flush(None)
        before[leaf] = pending.pop(leaf, ())
        if item.name == "cx":
            before[leaf] += (-1,)
            pending[leaf] = (-1,)
        phases.append(("cz", wires, ()))
    if phases:
        flush(None)
    tail = _rotations(n, pending)
    kinds.update(k for k, _ in tail)
    functions = aot.wide_matrix_aot_functions(device, tuple(sorted(kinds)))
    if functions is None:
        return None

    def evolve(ops: list[torch.Tensor]) -> torch.Tensor:
        def compose(groups: dict[int, tuple[int, ...]]) -> dict[int, torch.Tensor]:
            result = {}
            for wire, indices in groups.items():
                value = identity
                for i in indices:
                    op = h if i == -1 else ops[i]
                    value = op if value is identity else op @ value
                result[wire] = value
            return result

        state = prefix(ops)
        bit = n - 1 - control
        for layout, groups, table, index in steps:
            state = _rotate(state, n, layout, compose(groups), functions)
            mixer = identity if index is None else ops[index]
            if table is None:
                state = cuda_launch.launch_wide_matrix_aot(
                    functions["matrix1"], "matrix1", state, (mixer,), (bit,)
                )
            else:
                state = cuda_launch.launch_wide_matrix_aot(
                    functions["phase-rotation"],
                    "phase-rotation",
                    state,
                    (table, mixer),
                    (bit, (n - 1) // 2),
                )
        return _rotate(state, n, tail, compose(pending), functions)

    return evolve


def layer_evolution(program: CircuitIR, device: torch.device) -> Evolution | None:
    pairs = [i for i in program.instructions if len(i.wires) == 2]
    kinds = {i.name for i in pairs}
    if kinds == {"rzz"}:
        return _ising(program, device)
    if pairs and kinds <= {"cx", "cz"}:
        common = set(pairs[0].wires)
        for item in pairs:
            common.intersection_update(
                item.wires[:1] if item.name == "cx" else item.wires
            )
        if len(common) == 1:
            return _star(program, next(iter(common)), device)
    return None
