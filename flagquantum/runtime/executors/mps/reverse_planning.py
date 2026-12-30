"""Deterministic validation and execution planning for MPS reverse mode."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .records import (
    MPSParameterGradientOwnership,
    MPSReverseContractError,
    MPSReverseTape,
    MPSReverseTapeRecord,
)

_REVERSE_SEGMENT_CACHE_MAX_ENTRIES = 128
_REVERSE_SEGMENT_CACHE: OrderedDict[
    tuple[str, bool, int, int], tuple[tuple[int, ...], ...]
] = OrderedDict()
_REVERSE_SEGMENT_CACHE_HITS = 0
_REVERSE_SEGMENT_CACHE_MISSES = 0
_GRADIENT_BUCKET_CACHE_MAX_ENTRIES = 128
_GRADIENT_BUCKET_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()


def validate_mps_svd_gaps(
    tape: MPSReverseTape, tolerance: float, *, allow_degenerate: bool = False
) -> None:
    """Reject unstable truncated-SVD pullbacks unless explicitly allowed."""
    unstable = tuple(
        record
        for record in tape.records
        if record.singular_value_gap is not None
        and record.singular_value_gap <= tolerance
        and record.discarded_weight > tolerance * tolerance
    )
    if unstable and not allow_degenerate:
        raise MPSReverseContractError(
            "truncated SVD pullback is degenerate at operation(s): "
            + ",".join(record.operation_id for record in unstable)
        )


def plan_mps_reverse_segments(
    tape: MPSReverseTape,
    *,
    fuse_owner_local: bool,
    pair_element_limit: int = 0,
    site_element_limit: int = 0,
) -> tuple[tuple[MPSReverseTapeRecord, ...], ...]:
    """Partition reverse order into safe owner-local VJP segments."""
    ordered = tuple(reversed(tape.records))
    if not fuse_owner_local:
        return tuple((record,) for record in ordered)
    segments: list[tuple[MPSReverseTapeRecord, ...]] = []
    pending: list[MPSReverseTapeRecord] = []
    qubits: set[int] = set()
    signature = None

    def flush() -> None:
        nonlocal pending, qubits, signature
        if pending:
            segments.append(tuple(pending))
        pending, qubits, signature = [], set(), None

    for record in ordered:
        candidate = (
            record.kind == "one_site"
            and record.communication_peer is None
            and len(record.input_shapes) == 1
        )
        full = False
        if (
            pair_element_limit > 0
            and record.kind == "two_site"
            and record.communication_peer is None
            and len(record.input_shapes) == 2
            and record.wires[0] < record.wires[1]
            and record.factorization_method == "qr"
        ):
            left, right = record.input_shapes
            # Account for both packed operands, gate, pair and its cotangent.
            elements = (
                math.prod(left)
                + math.prod(right)
                + left[0] * (16 + 8 * left[1] * right[-1])
            )
            candidate = elements <= pair_element_limit
            full = (len(pending) + 1) * elements > pair_element_limit
        current = (record.compute_owner, record.input_shapes, record.output_shapes)
        if (
            candidate
            and site_element_limit
            and record.kind == "one_site"
            and record.output_shapes == record.input_shapes
            and len(record.input_shapes[0]) == 4
        ):
            shape = record.input_shapes[0]
            batch, left_dim, physical, right_dim = shape
            if left_dim != right_dim:
                # A local gate acts on the physical axis alone. Bound the
                # enlarged bucket by the packed site and cotangent size.
                canonical = min(shape, (batch, right_dim, physical, left_dim))
                elements = 2 * math.prod(shape)
                if elements <= site_element_limit:
                    current = (record.compute_owner, (canonical,), (canonical,))
                    full = (len(pending) + 1) * elements > site_element_limit
        if not candidate or (
            pending
            and (current != signature or full or not qubits.isdisjoint(record.wires))
        ):
            flush()
        if candidate:
            pending.append(record)
            qubits.update(record.wires)
            signature = current
        else:
            segments.append((record,))
    flush()
    return tuple(segments)


def cached_mps_reverse_segments(
    tape: MPSReverseTape,
    *,
    fuse_owner_local: bool,
    pair_element_limit: int = 0,
    site_element_limit: int = 0,
) -> tuple[tuple[tuple[MPSReverseTapeRecord, ...], ...], bool]:
    """Resolve a bounded identity-keyed plan without retaining old tensors.

    Only record indices are cached.  Every call maps those indices onto the
    current tape, so the cache cannot retain payloads, parameters, or prior-step
    tensor storage.
    """
    global _REVERSE_SEGMENT_CACHE_HITS, _REVERSE_SEGMENT_CACHE_MISSES
    key = (
        tape.identity,
        bool(fuse_owner_local),
        pair_element_limit,
        site_element_limit,
    )
    indices = _REVERSE_SEGMENT_CACHE.get(key)
    hit = indices is not None
    if indices is not None:
        _REVERSE_SEGMENT_CACHE_HITS += 1
        _REVERSE_SEGMENT_CACHE.move_to_end(key)
    else:
        _REVERSE_SEGMENT_CACHE_MISSES += 1
        planned = plan_mps_reverse_segments(
            tape,
            fuse_owner_local=fuse_owner_local,
            pair_element_limit=pair_element_limit,
            site_element_limit=site_element_limit,
        )
        by_identity = {id(record): index for index, record in enumerate(tape.records)}
        indices = tuple(
            tuple(by_identity[id(record)] for record in segment) for segment in planned
        )
        _REVERSE_SEGMENT_CACHE[key] = indices
        while len(_REVERSE_SEGMENT_CACHE) > _REVERSE_SEGMENT_CACHE_MAX_ENTRIES:
            _REVERSE_SEGMENT_CACHE.popitem(last=False)
    return (
        tuple(tuple(tape.records[index] for index in segment) for segment in indices),
        hit,
    )


def clear_mps_reverse_segment_cache() -> None:
    global _REVERSE_SEGMENT_CACHE_HITS, _REVERSE_SEGMENT_CACHE_MISSES
    _REVERSE_SEGMENT_CACHE.clear()
    _REVERSE_SEGMENT_CACHE_HITS = 0
    _REVERSE_SEGMENT_CACHE_MISSES = 0
    _GRADIENT_BUCKET_CACHE.clear()


def mps_reverse_segment_cache_stats() -> dict[str, int]:
    return {
        "entries": len(_REVERSE_SEGMENT_CACHE),
        "max_entries": _REVERSE_SEGMENT_CACHE_MAX_ENTRIES,
        "hits": _REVERSE_SEGMENT_CACHE_HITS,
        "misses": _REVERSE_SEGMENT_CACHE_MISSES,
    }


def plan_mps_gradient_buckets(
    parameters: Sequence[torch.Tensor],
    owners: Sequence[int] | None,
    *,
    max_bucket_bytes: int,
) -> tuple[tuple[torch.dtype, int | None, tuple[tuple[int, int, int], ...]], ...]:
    """Create deterministic bounded dtype/owner/writeback gradient buckets."""
    if max_bucket_bytes <= 0:
        raise ValueError("gradient_bucket_bytes must be positive")
    if owners is not None and len(owners) != len(parameters):
        raise ValueError("gradient_owner_ranks must match trainable parameters")
    grouped: dict[tuple[torch.dtype, int | None], list[tuple[int, int, int]]] = {}
    for index, parameter in enumerate(parameters):
        owner = None if owners is None else int(owners[index])
        elements_per_bucket = max(1, max_bucket_bytes // parameter.element_size())
        element_count = parameter.numel()
        for start in range(0, element_count, elements_per_bucket):
            grouped.setdefault((parameter.dtype, owner), []).append(
                (index, start, min(element_count, start + elements_per_bucket))
            )
    buckets = []
    for (dtype, owner), pieces in grouped.items():
        current: list[tuple[int, int, int]] = []
        current_bytes = 0
        element_size = torch.empty((), dtype=dtype).element_size()
        for piece in pieces:
            piece_bytes = (piece[2] - piece[1]) * element_size
            if current and current_bytes + piece_bytes > max_bucket_bytes:
                buckets.append((dtype, owner, tuple(current)))
                current, current_bytes = [], 0
            current.append(piece)
            current_bytes += piece_bytes
        if current:
            buckets.append((dtype, owner, tuple(current)))
    return tuple(buckets)


def _local_gradient_buckets(
    buckets: Sequence[tuple[torch.dtype, int | None, tuple[tuple[int, int, int], ...]]],
    zero_gradients: frozenset[int],
    scatter_width: int,
    ownership: Sequence[MPSParameterGradientOwnership] = (),
) -> frozenset[int]:
    """Skip a reduction only if all contributions already reside at its owner."""
    if not zero_gradients and not ownership:
        return frozenset()
    local = frozenset(
        position
        for position, (_, owner, pieces) in enumerate(buckets)
        if all(
            index in zero_gradients
            or (
                owner is not None
                and bool(ownership)
                and ownership[index].owner_ranks == (owner,)
            )
            for index, _, _ in pieces
        )
    )
    # A fused reduce-scatter includes every owner in a single collective.
    if scatter_width and len(local) != len(buckets):
        return frozenset()
    return local


def _gradient_scatter_width(
    parameters: Sequence[torch.Tensor],
    buckets: Sequence[tuple[torch.dtype, int | None, tuple[tuple[int, int, int], ...]]],
    ownership: Sequence[MPSParameterGradientOwnership],
    *,
    world_size: int,
    max_bucket_bytes: int,
    backend: str,
) -> int:
    """Return the padded row width for a single bounded owner reduction."""
    if world_size < 2 or len(buckets) != world_size or backend not in ("gloo", "nccl"):
        return 0
    dtype = buckets[0][0]
    if dtype not in (torch.float32, torch.float64) or any(
        kind != dtype for kind, _, _ in buckets
    ):
        return 0
    if {owner for _, owner, _ in buckets} != set(range(world_size)):
        return 0
    # Multiple nonzero contributions could change summation order.
    if any(len(item.owner_ranks) != 1 for item in ownership) or any(
        parameter.ndim != 0 for parameter in parameters
    ):
        return 0
    width = max(len(pieces) for _, _, pieces in buckets)
    # Avoid amplifying a skewed custom ownership map with empty padding.
    if width * world_size > 2 * len(parameters):
        return 0
    if width * world_size * parameters[0].element_size() > max_bucket_bytes:
        return 0
    return width


def cached_mps_gradient_buckets(
    parameters: Sequence[torch.Tensor],
    owners: Sequence[int] | None,
    *,
    max_bucket_bytes: int,
) -> tuple[
    tuple[tuple[torch.dtype, int | None, tuple[tuple[int, int, int], ...]], ...],
    bool,
]:
    """Cache a tensor-free layout by dtype, size, owner, and byte bound."""
    owner_key = None if owners is None else tuple(int(owner) for owner in owners)
    key = (
        tuple((parameter.dtype, parameter.numel()) for parameter in parameters),
        owner_key,
        int(max_bucket_bytes),
    )
    cached = _GRADIENT_BUCKET_CACHE.get(key)
    if cached is not None:
        _GRADIENT_BUCKET_CACHE.move_to_end(key)
        return cached, True
    planned = plan_mps_gradient_buckets(
        parameters, owners, max_bucket_bytes=max_bucket_bytes
    )
    _GRADIENT_BUCKET_CACHE[key] = planned
    while len(_GRADIENT_BUCKET_CACHE) > _GRADIENT_BUCKET_CACHE_MAX_ENTRIES:
        _GRADIENT_BUCKET_CACHE.popitem(last=False)
    return planned, False


def plan_mps_canonicalization_bonds(
    n_qubits: int, dirty_bonds: Sequence[int], policy: str
) -> tuple[int, ...]:
    """Plan the minimal canonicalization interval for the declared policy."""
    if policy not in {"none", "dirty", "full"}:
        raise ValueError("canonicalization_policy must be none, dirty or full")
    if policy == "none":
        return ()
    if policy == "full":
        return tuple(range(max(0, n_qubits - 1)))
    dirty = tuple(sorted(set(int(bond) for bond in dirty_bonds)))
    if any(bond < 0 or bond >= n_qubits - 1 for bond in dirty):
        raise ValueError("dirty canonicalization bond is outside the MPS")
    return () if not dirty else tuple(range(dirty[0], n_qubits - 1))


def _collect_autograd_leaves(
    function: Any,
    found: dict[int, torch.Tensor],
    visited: set[int],
) -> None:
    if function is None or id(function) in visited:
        return
    visited.add(id(function))
    variable = getattr(function, "variable", None)
    if isinstance(variable, torch.Tensor) and variable.requires_grad:
        found.setdefault(id(variable), variable)
    for next_function, _ in getattr(function, "next_functions", ()):
        _collect_autograd_leaves(next_function, found, visited)


def _collect_trainable_tensors(
    value: Any,
    found: dict[int, torch.Tensor],
    visited: set[int],
) -> None:
    if isinstance(value, Mapping):
        for nested in value.values():
            _collect_trainable_tensors(nested, found, visited)
        return
    if isinstance(value, (tuple, list)):
        for nested in value:
            _collect_trainable_tensors(nested, found, visited)
        return
    if not isinstance(value, torch.Tensor) or not value.requires_grad:
        return
    if value.is_leaf:
        found.setdefault(id(value), value)
        return
    _collect_autograd_leaves(value.grad_fn, found, visited)


def discover_trainable_tensors(value: Any) -> tuple[torch.Tensor, ...]:
    """Find unique trainable leaves reachable from a nested tensor value."""
    found: dict[int, torch.Tensor] = {}
    _collect_trainable_tensors(value, found, set())
    return tuple(found.values())


def build_mps_parameter_layout(
    ir: Any,
) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[int, ...], ...]]:
    """Build stable global parameters and per-instruction parameter indices."""
    parameters: list[torch.Tensor] = []
    identities: dict[int, int] = {}
    instruction_indices = []
    for instruction in ir.instructions:
        leaves = discover_trainable_tensors(
            instruction.params
        ) + discover_trainable_tensors(instruction.matrix)
        active = []
        for leaf in leaves:
            index = identities.get(id(leaf))
            if index is None:
                index = len(parameters)
                identities[id(leaf)] = index
                parameters.append(leaf)
            if index not in active:
                active.append(index)
        instruction_indices.append(tuple(active))
    if not parameters:
        raise ValueError("sharded MPS reverse requires at least one trainable tensor")
    return tuple(parameters), tuple(instruction_indices)


def build_mps_gradient_ownership(
    tape: MPSReverseTape,
    parameter_count: int,
    *,
    world_size: int,
    optimizer_owner_ranks: Sequence[int] | None,
) -> tuple[MPSParameterGradientOwnership, ...]:
    """Describe where each parameter gradient is produced and reduced."""
    occurrences = [0] * parameter_count
    owners: list[set[int]] = [set() for _ in range(parameter_count)]
    for record in tape.records:
        for parameter_index in record.parameter_indices:
            occurrences[parameter_index] += 1
            owners[parameter_index].add(record.compute_owner)

    if optimizer_owner_ranks is not None and world_size > 1:
        reduction = "reduce_sum_to_optimizer_owner"
    elif world_size > 1:
        reduction = "all_reduce_sum"
    else:
        reduction = "local"
    return tuple(
        MPSParameterGradientOwnership(
            index,
            tuple(sorted(owners[index])),
            occurrences[index],
            reduction,
        )
        for index in range(parameter_count)
    )


__all__ = (
    "cached_mps_gradient_buckets",
    "cached_mps_reverse_segments",
    "build_mps_gradient_ownership",
    "clear_mps_reverse_segment_cache",
    "plan_mps_canonicalization_bonds",
    "build_mps_parameter_layout",
    "discover_trainable_tensors",
    "plan_mps_gradient_buckets",
    "plan_mps_reverse_segments",
    "mps_reverse_segment_cache_stats",
    "validate_mps_svd_gaps",
)
