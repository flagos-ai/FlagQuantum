"""Conservative local register fusion between layout barriers."""

from __future__ import annotations

import os
from collections.abc import Container
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel
from flagquantum.simulation.statevector.operations import _compose_gate_matrices

from ...environment import get_bool
from ..planning.policy import is_matrix_gate

if TYPE_CHECKING:
    import torch

    from flagquantum.compute.local.pytorch import CUDAGraphReplay
    from flagquantum.core.ir.circuit import Instruction

    from ...forward_sweep import _ShardedForwardSweep
    from ...sweep_result import _ResultTemplate
    from ..planning.partition import Partition
    from .auto_cut import ProductSnapshot, Runs
    from .product_graph import _CutOrigin
    from .product_policy import ProductPolicy
    from .replay import Replay


@dataclass(frozen=True)
class LayerPlan:
    consumed: int
    word: tuple[tuple[int, ...], ...]
    matrices: tuple[torch.Tensor, ...]
    mixed: bool
    dense: tuple[tuple[int, ...], torch.Tensor] | None = None


@dataclass
class LayerCache:
    """Stream-local preparation. Graph buffers are private to replay."""

    plans: dict[tuple[int, bool, bool, bool], LayerPlan | None] = field(
        default_factory=dict
    )
    partitions: dict[tuple[int, int], Partition] = field(default_factory=dict)
    # Rank factors differ even for the same literal program and CUDA stream.
    phase_tables: dict[
        tuple[int, int, int], tuple[int, tuple[int, ...], torch.Tensor]
    ] = field(default_factory=dict)
    # At most one rank's factors per stream-local literal preparation.
    initial_product: tuple[int, int, int, torch.Tensor, torch.Tensor] | None = None
    product_policy: ProductPolicy | None = None
    cut_snapshot: ProductSnapshot | None = None
    paired_stages: tuple[tuple[int, int, int, int, int], ...] | None = None
    cut_runs: Runs | None = None
    window_sectors: tuple[int, int] | None = None
    cut_destination: torch.Tensor | None = None
    cut_replays: int = 0
    # Counts belong to the captured graph, never to an output shard.
    cut_accounting: tuple[CUDAGraphReplay | None, int, int] | None = None
    # Steady-state writer replay skips rediscovering the same captured plan on
    # every fresh sweep. The device capture query and stream fences still run.
    cut_fast_accounting: tuple[CUDAGraphReplay, torch.Tensor, int, int] | None = None
    cut_origin: _CutOrigin | None = None
    result_template: _ResultTemplate | None = None
    factor_graph: CUDAGraphReplay | None = None
    factor_output: torch.Tensor | None = None
    cut_writer_graph: CUDAGraphReplay | None = None
    cut_writer_capture_attempted: bool = False
    origin_scratch: tuple[torch.Tensor, torch.Tensor] | None = None
    factor_warmed: bool = False
    factor_capture_attempted: bool = False
    chain_coefficients: torch.Tensor | None = None
    replay: Replay | None = None
    variants: set[tuple[tuple[int, ...], ...]] = field(default_factory=set)


def layer_options(sweep: _ShardedForwardSweep) -> tuple[bool, bool]:
    if (
        not sweep.shard_fusion
        or not sweep._local_1q.accelerated
        or "FQ_STATEVECTOR_LOCAL_BLOCK_FUSION" in os.environ
    ):
        return False, False
    return (
        get_bool("FQ_STATEVECTOR_SHARD_LAYERS", True),
        get_bool("FQ_STATEVECTOR_SHARD_ROTATION_CX", True)
        and sweep._local_cx.accelerated
        and "FQ_STATEVECTOR_TRITON_CX_SEGMENT" not in os.environ,
    )


def layer_word(
    instructions: tuple[Instruction, ...],
    index: int,
    mapping: list[int],
    local_bits: int,
    swaps: Container[int],
    *,
    multilayer: bool,
    mixed: bool,
    dense: bool = False,
) -> tuple[tuple[int, ...], ...]:
    """Bound both lookahead and register pressure. Never split a long CX segment."""
    active: set[int] = set()
    word: list[tuple[int, ...]] = []
    rotations = 0
    cx = 0
    for cursor in range(index, min(index + 64, len(instructions))):
        if cursor != index and cursor in swaps:
            break
        gate = instructions[cursor]
        if not is_matrix_gate(gate):
            break
        # An offline matrix product has fixed kernel complexity regardless
        # of depth. Keep the unrolled JIT word bounded independently.
        if not dense and (cx or gate.name == "cx") and len(word) >= 12:
            break
        if gate.name == "cx":
            if not mixed or not word:
                break
            if (
                (cursor == index or instructions[cursor - 1].name != "cx")
                and cursor + 3 < len(instructions)
                and all(g.name == "cx" for g in instructions[cursor + 1 : cursor + 4])
            ):
                break
        elif len(gate.wires) != 1:
            break
        wires = tuple(local_bits - 1 - mapping[w] for w in gate.wires)
        if min(wires) < 0 or len(active.union(wires)) > 4:
            break
        if len(wires) == 1:
            if not multilayer and (cx or wires[0] in active):
                break
            rotations += 1
        else:
            cx += 1
        active.update(wires)
        word.append(wires)
    if len(active) < 2 or not rotations:
        return ()
    if not cx and (not multilayer or rotations <= len(active) or len(active) == 3):
        return ()
    if cx and len(word) < 3:
        return ()
    return tuple(word)


def dense_word(
    word: tuple[tuple[int, ...], ...],
    matrices: tuple[torch.Tensor, ...],
    local_bits: int,
) -> tuple[tuple[int, ...], torch.Tensor]:
    """Embed the ordered product on four axes, padding with spectator bits."""
    import torch

    active = tuple(dict.fromkeys(b for gate in word for b in gate))
    bits = (active + tuple(i for i in reversed(range(local_bits)) if i not in active))[
        :4
    ]
    result = torch.eye(16, dtype=matrices[0].dtype, device=matrices[0].device)
    for operands, matrix in zip(word, matrices, strict=True):
        axes = tuple(bits.index(b) for b in operands)
        order = axes + tuple(i for i in range(4) if i not in axes) + (4,)
        inverse = tuple(order.index(i) for i in range(5))
        rows = result.reshape(2, 2, 2, 2, 16).permute(order).reshape(1 << len(axes), -1)
        result = (matrix @ rows).reshape(2, 2, 2, 2, 16).permute(inverse)
    return bits, result.reshape(16, 16).contiguous()


def _wide_rotations(sweep: _ShardedForwardSweep, index: int) -> LayerPlan | None:
    """Pair independent single-qubit matrices for one existing eight-bit pass."""
    import torch

    from flagquantum.simulation.statevector.triton.sharding import resolve_shard_kernel

    local = sweep.ir.n_wires - len(sweep.plan.sharded_qubits)
    bits = []
    for j in range(index, min(index + 8, len(sweep.ir.instructions))):
        item = sweep.ir.instructions[j]
        if (
            (j != index and j in sweep.swaps_before)
            or not is_matrix_gate(item)
            or len(item.wires) != 1
        ):
            return None
        bit = local - 1 - sweep.persistent_mapping[item.wires[0]]
        if bit < 0 or bit in bits:
            return None
        bits.append(bit)
    if (
        len(bits) != 8
        or resolve_shard_kernel(
            sweep.shard_state.amplitudes.device, "shard-tile8", sweep.shard_functions
        )
        is None
    ):
        return None
    matrices = sweep.matrices[index : index + 8]
    factors = tuple(
        torch.kron(matrices[j].contiguous(), matrices[j + 1].contiguous())
        for j in range(0, 8, 2)
    )
    return LayerPlan(8, tuple((b,) for b in bits), factors, False)


def _compile_layer(
    sweep: _ShardedForwardSweep, index: int, offline: bool
) -> LayerPlan | None:
    multilayer, mixed = sweep.layer_options
    word = layer_word(
        sweep.ir.instructions,
        index,
        sweep.persistent_mapping,
        sweep.ir.n_wires - len(sweep.plan.sharded_qubits),
        sweep.swaps_before,
        multilayer=multilayer,
        mixed=mixed,
        dense=offline,
    )
    if not word:
        if (
            offline
            and sweep.auto_layout
            and sweep.partition_width == 8
            and get_bool("FQ_STATEVECTOR_PLAN_FUSION", True)
        ):
            return _wide_rotations(sweep, index)
        return None
    matrices = tuple(
        sweep.matrices[index + i] for i, wires in enumerate(word) if len(wires) == 1
    )
    if any(m.shape != (2, 2) or not m.is_contiguous() for m in matrices):
        return None
    if len(matrices) == len(word):
        # Independent qubits commute. Keep each qubit's matrix order intact.
        groups: dict[int, list[torch.Tensor]] = {}
        for (bit,), matrix in zip(word, matrices, strict=True):
            groups.setdefault(bit, []).append(matrix)
        return LayerPlan(
            len(word),
            tuple((bit,) for bit in groups),
            tuple(_compose_gate_matrices(g).contiguous() for g in groups.values()),
            False,
        )
    if offline:
        dense = dense_word(
            word,
            sweep.matrices[index : index + len(word)],
            sweep.ir.n_wires - len(sweep.plan.sharded_qubits),
        )
        return LayerPlan(len(word), word, matrices, True, dense)
    # Positions and matrix values are runtime arguments. Bound the number
    # of distinct register programs a single irregular circuit can compile.
    bits = tuple(dict.fromkeys(bit for wires in word for bit in wires))
    pattern = tuple(tuple(bits.index(bit) for bit in wires) for wires in word)
    variants = sweep.layers.variants
    if len(variants) >= 2 and pattern not in variants:
        return None
    variants.add(pattern)
    return LayerPlan(len(word), word, matrices, True)


def try_shard_layers(sweep: _ShardedForwardSweep, index: int) -> int | None:
    if not any(sweep.layer_options):
        return None
    from flagquantum.simulation.statevector.triton.sharding import resolve_shard_kernel

    offline = (
        resolve_shard_kernel(
            sweep.shard_state.amplitudes.device, "shard-word", sweep.shard_functions
        )
        is not None
    )
    key = (index, *sweep.layer_options, offline)
    plans = sweep.layers.plans
    if key not in plans:
        plans[key] = _compile_layer(sweep, index, offline)
    plan: LayerPlan | None = plans[key]
    if plan is None:
        return None
    state = sweep.shard_state.amplitudes
    decision = sweep._local_1q
    apply = _load_cataloged_tensor_kernel(decision.require_implementation())
    word, matrices = plan.word, plan.matrices
    if len(word) == 8 and not plan.mixed:
        apply(
            state,
            matrices[0],
            bit_position=word[0][0],
            tile_bits=tuple(w[0] for w in word),
            tile_tail=matrices[1:],
            shard_functions=sweep.shard_functions,
            output=state,
        )
        feature = "local_rotation_tile_8"
    elif plan.mixed:
        apply(
            state,
            matrices[0],
            bit_position=word[0][0],
            layer_word=word,
            layer_dense=plan.dense,
            shard_functions=sweep.shard_functions,
            layer_matrices=matrices[1:],
            output=state,
        )
        feature = "local_rotation_cx"
    else:
        apply(
            state,
            matrices[0],
            bit_position=word[0][0],
            following=tuple(
                (w[0], m) for w, m in zip(word[1:], matrices[1:], strict=True)
            ),
            output=state,
        )
        feature = "local_multilayer"
    sweep.kernel_dispatch_evidence.record(replace(decision, feature=feature))
    sweep.local_count += plan.consumed
    sweep.peak_scratch = max(sweep.peak_scratch, state.numel() * state.element_size())
    return index + plan.consumed


def following_rotations(
    sweep: _ShardedForwardSweep, index: int
) -> tuple[tuple[int, torch.Tensor], ...]:
    """Gather through a CX network while loading a disjoint rotation layer."""
    if not sweep.layer_options[1]:
        return ()
    local_bits = sweep.ir.n_wires - len(sweep.plan.sharded_qubits)
    gates = {}
    for j in range(index, min(index + 4, len(sweep.ir.instructions))):
        item = sweep.ir.instructions[j]
        if j in sweep.swaps_before or not is_matrix_gate(item) or len(item.wires) != 1:
            break
        bit = local_bits - 1 - sweep.persistent_mapping[item.wires[0]]
        matrix = sweep.matrices[j]
        if (
            bit < 0
            or bit in gates
            or matrix.shape != (2, 2)
            or not matrix.is_contiguous()
        ):
            break
        gates[bit] = matrix
    return tuple(gates.items()) if len(gates) in (2, 4) else ()
