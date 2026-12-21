"""Bounded lookahead for independent rank-owned two-site gates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import local

import torch

from flagquantum.core.ir.circuit import Instruction

from ....simulation.kernels.dispatch import _opt_in_environment_flag
from ....simulation.mps.controlled import expand_controlled_site
from ....simulation.mps.edge_graph import eligible_edge, replay_edge_layer
from ....simulation.mps.models import MPSConfig, MpsSplitInfo
from ....simulation.mps.rank_local import (
    _apply_rank_bucket,
    _contract_shard_pair,
    _shard_gate_matrices,
    apply_rank_local_mps_instruction,
)
from .compiled_layers import (
    _MPSLayerItem,
    _PreparedMPSOutput,
    collect_compiled_mps_layer,
)
from .state import RankOwnedMPSState


@lru_cache(maxsize=1)
def _edge_worker() -> ThreadPoolExecutor:
    # The square bucket can already occupy all of the SVD workers.
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="mps-edge")


class _EdgeStreams(local):
    """Reuse solver workspace without sharing a stream across callers."""

    def __init__(self) -> None:
        self.streams: dict[torch.device, torch.cuda.Stream] = {}


_edge_streams = _EdgeStreams()


def _edge_stream(device: torch.device) -> torch.cuda.Stream:
    # The worker drains on both success and failure before this thread
    # may submit another pair. Rotating through the CUDA stream pool
    # would retain a BLAS workspace for every stream used.
    stream = _edge_streams.streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _edge_streams.streams[device] = stream
    return stream


def _edge_pair(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    cache: dict[int, _PreparedMPSOutput],
    layer: Sequence[_MPSLayerItem] | None = None,
) -> int | None:
    """Only a single unmatched rectangular CX from the same disjoint layer."""
    found = None
    if layer is None:
        layer = collect_compiled_mps_layer(instructions, index)
    for position, _, wires in layer:
        if position in cache or len(wires) != 2 or wires[1] != wires[0] + 1:
            continue
        left, right = (state.local_tensors.get(w) for w in wires)
        if left is None or right is None:
            continue
        if (left.shape[1], right.shape[3]) not in (
            (16, 64),
            (32, 64),
            (64, 16),
            (64, 32),
        ):
            continue
        if found is not None or left.requires_grad or right.requires_grad:
            return None
        found = position
    return found


def _solve_edge(
    stream: torch.cuda.Stream,
    gate: Instruction,
    pair: tuple[torch.Tensor, torch.Tensor],
    config: MPSConfig,
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]:
    device = pair[0].device
    with torch.no_grad(), torch.cuda.device(device), torch.cuda.stream(stream):
        try:
            tensors, info = apply_rank_local_mps_instruction(
                gate,
                pair,
                config,
                bsz=1,
                device=device,
                dtype=pair[0].dtype,
                balanced=True,
            )
            assert info is not None
            return tensors[0], tensors[1], info
        finally:
            stream.synchronize()


def _layer_bucket(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    cache: dict[int, _PreparedMPSOutput],
    gates: Sequence[Instruction],
    sites: Sequence[tuple[torch.Tensor, ...]],
    *,
    layer: Sequence[_MPSLayerItem],
    first_matrix: torch.Tensor | None = None,
) -> tuple[_PreparedMPSOutput, ...]:
    """Overlap a rectangular split with an independent full-width bucket."""
    config = state.split_config(*sites[0])

    def run() -> tuple[_PreparedMPSOutput, ...]:
        return _apply_rank_bucket(gates, sites, config, first_matrix=first_matrix)

    if (
        len(sites[0]) != 2
        or sites[0][0].shape[1] != 64
        or sites[0][1].shape[3] != 64
        or instructions[index].name != "cx"
        or state.bsz != 1
        or config.cutoff != 0
        or config.svd_driver != "gesvd"
        or not sites[0][0].is_cuda
        or sites[0][0].dtype != torch.complex64
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS")
    ):
        return run()
    position = _edge_pair(instructions, index, state, cache, layer)
    if position is None:
        return run()
    gate = instructions[position]
    a, b = gate.wires
    pair = state.local_tensors[a], state.local_tensors[b]
    with torch.cuda.device(pair[0].device):
        if torch.cuda.is_current_stream_capturing():
            return run()
        caller = torch.cuda.current_stream()
        stream = _edge_stream(pair[0].device)
        stream.wait_stream(caller)
        task = _edge_worker().submit(
            _solve_edge, stream, gate, pair, state.split_config(*pair)
        )
        try:
            result = run()
        finally:
            # Drain on either error without masking a failure in the square bucket.
            task.exception()
        edge = task.result()
        edge[0].record_stream(caller)
        edge[1].record_stream(caller)
        cache[position] = edge
        return result


def prepare_expansion_sites(
    instructions: Sequence[Instruction],
    indices: Sequence[int],
    offset: int,
    local: dict[int, torch.Tensor],
) -> dict[int, torch.Tensor]:
    """Pack disjoint native controls along the bond that does not expand.

    The caller has proved that the entire circuit fits the cap. Every
    returned endpoint is consumed once, in instruction order. Both wires
    participate in dependency checks even if the peer owns one of them.
    """
    groups: dict[tuple[bool, bool, torch.Size], list[int]] = {}
    used: set[int] = set()
    name = instructions[indices[offset]].name
    if name not in ("cx", "cz"):
        return {}
    for position in range(offset, min(len(indices), offset + 32)):
        gate = instructions[indices[position]]
        wires = gate.wires
        if gate.name != name or len(wires) != 2 or not used.isdisjoint(wires):
            break
        used.update(wires)
        first = min(wires)
        for wire in wires:
            if wire in local:
                key = (wire == wires[0], wire == first, local[wire].shape)
                groups.setdefault(key, []).append(wire)

    outputs: dict[int, torch.Tensor] = {}
    for (control, left, shape), wires_in_group in groups.items():
        # Keep singletons on the regular path. A missing endpoint must
        # still be evaluated even when its partner came from a bucket.
        if len(wires_in_group) == 1:
            continue
        axis = 1 if left else 3
        packed = torch.cat([local[q] for q in wires_in_group], dim=axis)
        result = expand_controlled_site(packed, control=control, left=left, gate=name)
        outputs.update(
            zip(wires_in_group, result.split(shape[axis], dim=axis), strict=True)
        )
    return outputs


def _one_site_layer(
    instructions: Sequence[Instruction], index: int, state: RankOwnedMPSState
) -> tuple[_MPSLayerItem, ...]:
    """Retain only local candidates, respecting repeated remote wires."""
    local = state.local_tensors
    name = instructions[index].name
    used: set[int] = set()
    layer: list[_MPSLayerItem] = []
    for position in range(index, len(instructions)):
        gate = instructions[position]
        if gate.name != name:
            break
        wires = gate.wires
        if len(wires) != 1:
            return collect_compiled_mps_layer(instructions, index)
        wire = wires[0]
        if wire in used:
            break
        used.add(wire)
        if wire in local:
            layer.append((position, gate, wires))
            # A disjoint suffix cannot add more gates for this owner.
            if len(layer) == len(local):
                break
    return tuple(layer)


def prepare_local_buckets(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    cache: dict[int, _PreparedMPSOutput],
    *,
    layer: Sequence[_MPSLayerItem] | None = None,
) -> int:
    """Cache one disjoint layer, leaving boundary and reversed gates in order."""
    groups: dict[tuple[tuple[int, ...], ...], list[int]] = {}
    end = index
    if layer is None:
        layer = (
            _one_site_layer(instructions, index, state)
            if len(instructions[index].wires) == 1 and state.world_size > 1
            else collect_compiled_mps_layer(instructions, index)
        )
    for position, _, wires in layer:
        end = position
        if position in cache or len(wires) != len(instructions[index].wires):
            continue
        if wires != tuple(sorted(wires)) or not all(
            w in state.local_tensors for w in wires
        ):
            continue
        key = tuple(tuple(state.local_tensors[w].shape) for w in wires)
        groups.setdefault(key, []).append(position)
    if (
        instructions[index].name == "cx"
        and len(groups) >= 2
        and _opt_in_environment_flag("FQ_MPS_EDGE_LAYERS")
        and _opt_in_environment_flag("FQ_MPS_EDGE_GRAPHS")
    ):
        singles = [ps[0] for ps in groups.values() if len(ps) == 1]
        if 2 <= len(singles) <= 4:
            gates = [instructions[pos] for pos in singles]
            matrix = _shard_gate_matrices(
                gates, state.local_tensors[gates[0].wires[0]], None
            )
            if matrix.shape == (4, 4):
                candidates = {}
                for pos in singles:
                    i, j = instructions[pos].wires
                    a, b = state.local_tensors[i], state.local_tensors[j]
                    if eligible_edge(a, b, matrix, state.split_config(a, b)):
                        candidates[pos] = (a, b)
                if len(candidates) >= 2:
                    results = replay_edge_layer(
                        tuple(candidates.values()), matrix, _contract_shard_pair
                    )
                    if results is not None:
                        cache.update(zip(candidates, results, strict=True))
    for positions in groups.values():
        for start in range(0, len(positions), 32):
            chunk = positions[start : start + 32]
            if len(chunk) < 2:
                continue
            gates = [instructions[i] for i in chunk]
            sites = [
                tuple(state.local_tensors[w] for w in gate.wires) for gate in gates
            ]
            cache.update(
                zip(
                    chunk,
                    _layer_bucket(
                        instructions, index, state, cache, gates, sites, layer=layer
                    ),
                    strict=True,
                )
            )
    return end


_BoundaryBatch = tuple[tuple[torch.Tensor, torch.Tensor, MpsSplitInfo], int]


def boundary_bucket(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    cache: dict[int, _PreparedMPSOutput],
    left: torch.Tensor,
    right: torch.Tensor,
    matrix: torch.Tensor,
) -> _BoundaryBatch | None:
    """Split the received pair with independent local pairs of the same shape.

    Only the first result crosses a rank boundary. The other outputs are
    consumed in instruction order by the same cache as local lookahead.
    """
    positions: list[int] = []
    sites = [(left, right)]
    layer = collect_compiled_mps_layer(instructions, index)
    for position, _, wires in layer[1:]:
        if position in cache or len(wires) != 2 or wires[0] > wires[1]:
            continue
        a, b = (state.local_tensors.get(w) for w in wires)
        if a is None or b is None or a.shape != left.shape or b.shape != right.shape:
            continue
        positions.append(position)
        sites.append((a, b))
        if len(sites) == 32:
            break
    if not positions:
        return None
    gates = [instructions[index], *(instructions[p] for p in positions)]
    first, *others = _layer_bucket(
        instructions,
        index,
        state,
        cache,
        gates,
        sites,
        layer=layer,
        first_matrix=matrix,
    )
    assert len(first) == 3
    cache.update(zip(positions, others, strict=True))
    return first, len(sites)


def _independent_gate(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    refine_start: int | None,
) -> _MPSLayerItem | None:
    """Find one ready local gate, preferring a split over a rotation.

    Every intervening gate blocks its wires, including skipped and remote
    gates. Stop before a change of the solver policy. A future output is
    consumed at its original position and cannot replace a live input.
    """
    blocked = set(instructions[index].wires)
    stop = min(len(instructions), index + 33)
    if refine_start is not None:
        stop = min(stop, refine_start)
    single = None
    for position in range(index + 1, stop):
        gate = instructions[position]
        wires = gate.wires
        if blocked.isdisjoint(wires) and all(q in state.local_tensors for q in wires):
            if len(wires) == 2:
                return position, gate, wires
            if single is None:
                single = position, gate, wires
        blocked.update(wires)
    return single


def independent_pair_work(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    cache: dict[int, _PreparedMPSOutput],
    balanced: bool,
    *,
    buckets: bool = False,
    solve_right: bool = False,
    cycle: range = range(0),
    wire_lookahead: bool = False,
    refine_start: int | None = None,
) -> Callable[[], None] | None:
    """Prepare independent local work for an eager forward step."""
    peer_wire = (min if solve_right else max)(instructions[index].wires)
    if cache or peer_wire not in state.local_tensors:
        return None
    if wire_lookahead and not buckets:
        candidate = _independent_gate(instructions, index, state, refine_start)
    else:
        layer = collect_compiled_mps_layer(instructions, index)
        candidate = next(
            (
                item
                for item in layer[1:]
                if len(item[2]) == 2
                and all(q in state.local_tensors for q in item[2])
                and (refine_start is None or item[0] < refine_start)
            ),
            None,
        )
    if candidate is None:
        return None
    position, gate, wires = candidate
    left = min(wires)
    if len(wires) == 1:

        def prepare_single() -> None:
            site = state.local_tensors[left]
            cache[position], _ = apply_rank_local_mps_instruction(
                gate,
                (site,),
                state.config,
                bsz=state.bsz,
                device=site.device,
                dtype=site.dtype,
            )
            state.lookahead_indices.append(position)

        return prepare_single
    pair = (state.local_tensors[left], state.local_tensors[left + 1])

    def prepare() -> None:
        if buckets:
            prepare_local_buckets(instructions, index, state, cache, layer=layer)
            if position in cache:
                return
        tensors, info = apply_rank_local_mps_instruction(
            gate,
            pair,
            state.split_config(*pair, cycle_rank=position in cycle),
            bsz=state.bsz,
            device=pair[0].device,
            dtype=pair[0].dtype,
            balanced=balanced,
        )
        assert info is not None
        cache[position] = (tensors[0], tensors[1], info)
        if wire_lookahead:
            state.lookahead_indices.append(position)

    return prepare
