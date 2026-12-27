"""Communication-aware rank placement for static shards."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from itertools import combinations
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR

from .program_cache import remapped_program

_COMMUNICATION_LAYOUT_CACHE: dict[tuple[Any, ...], tuple[int, ...]] = {}
_COMMUNICATION_LAYOUT_CACHE_LIMIT = 128


def _topology_aware_rank_bits_enabled() -> bool:
    return os.getenv(
        "FQ_STATEVECTOR_TOPOLOGY_AWARE_RANK_BITS", "1"
    ).strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def communication_aware_qubit_layout(
    ir: CircuitIR,
    *,
    world_size: int,
    local_world_size: int | None = None,
    preferred_local_qubits: Sequence[int] = (),
    optimization_target: str = "forward",
) -> tuple[CircuitIR, tuple[int, ...]]:
    """Relabel qubits to minimize forward or full-training-step communication.

    ``local_world_size`` is the placement the plan resolved, passed rather than
    read from ``LOCAL_WORLD_SIZE``: that variable describes the world torchrun
    was handed, so a subgroup run reports a two-node world as single-node, and an
    unlaunched process would let ambient environment decide which qubit carries
    the rank bit. Omitting it assumes one node, the placement-free choice.
    """

    rank_bits = int(world_size).bit_length() - 1
    identity = tuple(range(ir.n_wires))
    if optimization_target not in {"forward", "training_step"}:
        raise ValueError("optimization_target must be forward or training_step")
    if world_size <= 1 or world_size & (world_size - 1) or rank_bits >= ir.n_wires:
        return ir, identity
    preferred = {int(qubit) for qubit in preferred_local_qubits}
    if local_world_size is None:
        local_world_size = int(world_size)
    else:
        local_world_size = int(local_world_size)
    if local_world_size < 1:
        raise ValueError("local_world_size must be a positive rank count")
    topology_aware = (
        _topology_aware_rank_bits_enabled() and world_size > local_world_size
    )
    cache_key = (
        ir.n_wires,
        int(world_size),
        local_world_size,
        topology_aware,
        optimization_target,
        tuple(sorted(preferred)),
        tuple(
            (
                instruction.name,
                tuple(map(int, instruction.wires)),
                tuple(
                    isinstance(value, torch.Tensor) and value.requires_grad
                    for value in instruction.params.values()
                ),
            )
            for instruction in ir.instructions
        ),
    )
    permutation = _COMMUNICATION_LAYOUT_CACHE.get(cache_key)

    if permutation is None:

        def candidate_cost(candidate: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
            sharded = set(candidate)
            local = [qubit for qubit in range(ir.n_wires) if qubit not in sharded]
            physical = {logical: index for index, logical in enumerate(local)}
            cost = 0
            for instruction in ir.instructions:
                if not any(int(qubit) in sharded for qubit in instruction.wires):
                    continue
                width_weight = 2 ** max(0, len(instruction.wires) - 1)
                trainable = any(
                    isinstance(value, torch.Tensor) and value.requires_grad
                    for value in instruction.params.values()
                )
                execution_weight = (
                    (4 if trainable else 3)
                    if optimization_target == "training_step"
                    else 1
                )
                local_qubits = [
                    int(qubit)
                    for qubit in instruction.wires
                    if int(qubit) not in sharded
                ]
                # Subgroup exchange chunks must align to twice the largest local
                # qubit mask.  Account for that directly: moving a sharded endpoint
                # can otherwise turn a bounded chunk into a complete local shard.
                alignment = 1
                if local_qubits:
                    highest_position = max(
                        ir.n_wires - physical[qubit] - 1 - rank_bits
                        for qubit in local_qubits
                    )
                    alignment = 1 << (highest_position + 1)
                cost += width_weight * execution_weight * alignment
            if sharded & preferred:
                cost += 1 << (ir.n_wires + rank_bits + 4)
            return cost, candidate

        selected_sharded_qubits = min(
            combinations(range(ir.n_wires), rank_bits), key=candidate_cost
        )
        sharded_logical = set(selected_sharded_qubits)
        qubit_activity = [0] * ir.n_wires
        for instruction in ir.instructions:
            width_weight = 2 ** max(0, len(instruction.wires) - 1)
            trainable = any(
                isinstance(value, torch.Tensor) and value.requires_grad
                for value in instruction.params.values()
            )
            execution_weight = (
                (4 if trainable else 3) if optimization_target == "training_step" else 1
            )
            for qubit in instruction.wires:
                qubit_activity[int(qubit)] += width_weight * execution_weight
        local_logical = [
            qubit for qubit in range(ir.n_wires) if qubit not in sharded_logical
        ]
        mapping = [0] * ir.n_wires
        for physical, logical in enumerate(local_logical):
            mapping[logical] = physical
        if topology_aware:
            ordered_sharded = sorted(
                sharded_logical, key=lambda qubit: (qubit_activity[qubit], qubit)
            )
        else:
            ordered_sharded = sorted(sharded_logical)
        for offset, logical in enumerate(ordered_sharded):
            mapping[logical] = ir.n_wires - rank_bits + offset
        permutation = tuple(mapping)
        if len(_COMMUNICATION_LAYOUT_CACHE) >= _COMMUNICATION_LAYOUT_CACHE_LIMIT:
            _COMMUNICATION_LAYOUT_CACHE.pop(next(iter(_COMMUNICATION_LAYOUT_CACHE)))
        _COMMUNICATION_LAYOUT_CACHE[cache_key] = permutation
    if permutation == identity:
        return ir, permutation

    instructions, observables, measurements = remapped_program(
        ir, cache_key, permutation
    )
    return (
        # The IR object itself is rebuilt rather than shared: its metadata is a
        # plain mapping, and a caller that edited one would otherwise edit every
        # later execution's copy of it.
        replace(
            ir,
            instructions=instructions,
            observables=observables,
            measurements=measurements,
            metadata={
                **ir.metadata,
                "statevector_logical_to_physical_wires": permutation,
                "statevector_layout_optimization_target": optimization_target,
            },
        ),
        permutation,
    )
