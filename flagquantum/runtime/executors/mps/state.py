"""Rank-owned MPS state and partition contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import CircuitIR

from ....simulation.mps.controlled import controlled_split_config, cycle_split_config
from ....simulation.mps.models import MPSConfig, TruncatedGradient
from ....simulation.mps.rank_local import tensor_nbytes as _tensor_nbytes
from .errors import MPSFullMaterializationError, MPSReverseContractError


@dataclass(frozen=True)
class MPSPartition:
    rank: int
    qubits: tuple[int, ...]
    tensor_bytes: int


@dataclass
class RankOwnedMPSState:
    n_qubits: int
    bsz: int
    rank: int
    world_size: int
    config: MPSConfig
    local_tensors: dict[int, torch.Tensor]
    ownership: tuple[tuple[int, ...], ...]

    structural_rank: bool = False
    cycle_rank: bool = False
    cycle_splits: int = 0
    lookahead_indices: list[int] = field(default_factory=list)

    def split_config(
        self,
        left: torch.Tensor,
        right: torch.Tensor | None = None,
        *,
        cycle_rank: bool | None = None,
    ) -> MPSConfig:
        if (
            (self.cycle_rank if cycle_rank is None else cycle_rank)
            and right is not None
            and min(left.shape[1], right.shape[3]) > 2
        ):
            self.cycle_splits += 1
            return cycle_split_config(self.config)
        if self.structural_rank and right is not None:
            return controlled_split_config(
                self.config, left.shape[3], left.shape[1], right.shape[3]
            )
        return self.config

    def owner(self, qubit: int) -> int:
        for rank, qubits in enumerate(self.ownership):
            if int(qubit) in qubits:
                return rank
        raise KeyError(f"qubit {qubit} has no MPS owner")

    def full_state(self) -> torch.Tensor:
        raise MPSFullMaterializationError(
            "rank-owned MPS state forbids production full-state materialization"
        )

    def summary(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "local_tensor_wires": tuple(sorted(self.local_tensors)),
            "local_tensor_count": len(self.local_tensors),
            "local_tensor_bytes": sum(
                _tensor_nbytes(tensor) for tensor in self.local_tensors.values()
            ),
            "ownership": self.ownership,
        }


def initial_mps_ownership(
    n_qubits: int, world_size: int
) -> tuple[tuple[int, ...], ...]:
    """Build the default contiguous site ownership for all ranks."""
    if world_size < 1 or world_size > n_qubits:
        raise ValueError("rank-owned MPS requires 1 <= world_size <= n_qubits")
    return tuple(
        tuple(range(rank * n_qubits // world_size, (rank + 1) * n_qubits // world_size))
        for rank in range(world_size)
    )


def validate_mps_ownership(
    ownership: Sequence[Sequence[int]], n_qubits: int, world_size: int
) -> tuple[tuple[int, ...], ...]:
    """Validate a contiguous, non-empty, complete site partition."""
    normalized = tuple(tuple(int(qubit) for qubit in qubits) for qubits in ownership)
    if len(normalized) != world_size:
        raise ValueError("MPS ownership must contain exactly one shard per rank")
    if any(not qubits for qubits in normalized):
        raise ValueError("MPS ownership requires at least one site per rank")
    flattened = tuple(qubit for qubits in normalized for qubit in qubits)
    if flattened != tuple(range(n_qubits)):
        raise ValueError(
            "MPS ownership must be ordered, contiguous, non-overlapping, and cover all sites"
        )
    return normalized


def _clone_rank_owned_initial_tensors(
    initial_tensors: Mapping[int, torch.Tensor],
    *,
    expected: set[int],
    rank: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[int, torch.Tensor], dict[int, tuple[int, int, int, int]]]:
    actual = {int(qubit) for qubit in initial_tensors}
    if actual != expected:
        raise MPSReverseContractError(
            f"rank {rank} initial MPS qubits differ: expected {sorted(expected)}, "
            f"received {sorted(actual)}"
        )
    local: dict[int, torch.Tensor] = {}
    shapes: dict[int, tuple[int, int, int, int]] = {}
    batch_size: int | None = None
    for qubit in sorted(expected):
        tensor = initial_tensors[qubit]
        if tensor.ndim != 4 or int(tensor.shape[2]) != 2:
            raise MPSReverseContractError(
                f"initial MPS tensor {qubit} must have shape [batch,left,2,right]"
            )
        if tensor.device != device or tensor.dtype != dtype:
            raise MPSReverseContractError(
                f"initial MPS tensor {qubit} must use {device}/{dtype}, "
                f"received {tensor.device}/{tensor.dtype}"
            )
        if batch_size is None:
            batch_size = int(tensor.shape[0])
        elif int(tensor.shape[0]) != batch_size:
            raise MPSReverseContractError("initial MPS batch dimensions differ")
        batch, left, physical, right = tensor.shape
        shapes[qubit] = (int(batch), int(left), int(physical), int(right))
        local[qubit] = tensor.detach().clone()
    return local, shapes


def _reconcile_initial_mps_shapes(
    shapes: Mapping[int, tuple[int, int, int, int]],
    *,
    n_qubits: int,
    device: torch.device,
) -> dict[int, tuple[int, int, int, int]]:
    shape_table = torch.zeros((n_qubits, 4), dtype=torch.int64, device=device)
    for qubit, shape in shapes.items():
        shape_table[qubit] = torch.tensor(shape, dtype=torch.int64, device=device)
    dist.all_reduce(shape_table, op=dist.ReduceOp.SUM)
    return {
        qubit: (int(batch), int(left), int(physical), int(right))
        for qubit, (batch, left, physical, right) in enumerate(
            shape_table.cpu().tolist()
        )
    }


def _validate_initial_mps_shapes(
    global_shapes: Mapping[int, tuple[int, int, int, int]], n_qubits: int
) -> int:
    if set(global_shapes) != set(range(n_qubits)):
        raise MPSReverseContractError(
            "initial MPS does not cover every qubit exactly once"
        )
    batches = {shape[0] for shape in global_shapes.values()}
    if len(batches) != 1:
        raise MPSReverseContractError(
            "initial MPS batch dimensions differ across ranks"
        )
    if global_shapes[0][1] != 1 or global_shapes[n_qubits - 1][3] != 1:
        raise MPSReverseContractError(
            "open-boundary MPS edge bond dimensions must be one"
        )
    for qubit in range(n_qubits - 1):
        if global_shapes[qubit][3] != global_shapes[qubit + 1][1]:
            raise MPSReverseContractError(
                f"initial MPS bond {qubit} differs: "
                f"{global_shapes[qubit][3]} != {global_shapes[qubit + 1][1]}"
            )
    return batches.pop()


def normalize_rank_owned_initial_tensors(
    initial_tensors: Mapping[int, torch.Tensor],
    *,
    ownership: tuple[tuple[int, ...], ...],
    rank: int,
    world: int,
    n_qubits: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[int, torch.Tensor], int, dict[int, tuple[int, int, int, int]]]:
    """Validate, clone, and globally reconcile a rank-owned initial MPS."""
    del world
    local, shapes = _clone_rank_owned_initial_tensors(
        initial_tensors,
        expected=set(ownership[rank]),
        rank=rank,
        device=device,
        dtype=dtype,
    )
    global_shapes = _reconcile_initial_mps_shapes(
        shapes, n_qubits=n_qubits, device=device
    )
    batch_size = _validate_initial_mps_shapes(global_shapes, n_qubits)
    return local, batch_size, global_shapes


def mps_factorization_site_costs(
    bond_dimensions: Sequence[int],
) -> tuple[int, ...]:
    """Return per-site dense two-site factorization cost proxies."""
    bonds = tuple(int(value) for value in bond_dimensions)
    if len(bonds) < 2 or any(value < 1 for value in bonds):
        raise ValueError("bond_dimensions must contain positive boundary dimensions")
    n_qubits = len(bonds) - 1
    split_costs = []
    for bond in range(max(0, n_qubits - 1)):
        rows, columns = 2 * bonds[bond], 2 * bonds[bond + 2]
        split_costs.append(rows * columns * min(rows, columns))
    costs = []
    for qubit in range(n_qubits):
        left = split_costs[qubit - 1] if qubit > 0 else 0
        right = split_costs[qubit] if qubit < len(split_costs) else 0
        costs.append(max(1, left + right))
    return tuple(costs)


def cost_aware_mps_ownership(
    bond_dimensions: Sequence[int], world_size: int
) -> tuple[tuple[int, ...], ...]:
    """Partition sites using a dense two-site factorization cost proxy."""
    n_qubits = len(tuple(bond_dimensions)) - 1
    if not 1 <= world_size <= n_qubits:
        raise ValueError(
            "cost-aware MPS ownership requires 1 <= world_size <= n_qubits"
        )
    weights = mps_factorization_site_costs(bond_dimensions)
    return validate_mps_ownership(
        _weighted_ownership(weights, world_size), n_qubits, world_size
    )


def _staggered_boundaries(prefix: Sequence[int], original: list[int]) -> list[int]:
    """Alternate cut parity to avoid two simultaneous checkerboard cuts per rank."""
    world = len(original) - 1
    if all((b - a) % 2 for a, b in zip(original[1:-2], original[2:-1], strict=True)):
        return original

    def score(cuts: list[int]) -> tuple[int, int]:
        loads = [prefix[b] - prefix[a] for a, b in zip(cuts, cuts[1:], strict=False)]
        return max(loads), sum(load * load for load in loads)

    n = original[-1]
    candidates = []
    for first in (1, 2):
        cuts = [0]
        for rank in range(1, world):
            cut = first if rank == 1 else cuts[-1] + 1
            limit = n - world + rank
            if cut > limit:
                break
            target = prefix[-1] * rank
            while (
                cut + 2 <= limit
                and (prefix[cut] + prefix[cut + 2]) * world < 2 * target
            ):
                cut += 2
            cuts.append(cut)
        else:
            candidates.append([*cuts, n])
    best = min(candidates, key=score)
    # Limit the peak estimated work increase to 25%.
    return best if 4 * score(best)[0] <= 5 * score(original)[0] else original


def staggered_edge_ownership(
    sites: int, world_size: int, edge_sites: int
) -> tuple[tuple[int, ...], ...]:
    """Reserve equal end shards and distribute odd interior widths evenly.

    Each odd interior width puts its two cuts in opposite checkerboard
    layers. Give each interior rank one site, then distribute the remaining
    pairs by rounding cumulative shares to the nearest pair.
    """
    interior = world_size - 2
    spare = sites - 2 * edge_sites - interior
    if world_size < 4 or edge_sites < 1 or spare < 0 or spare % 2:
        raise ValueError("Infeasible staggered end shards")
    cuts = [0]
    for i in range(interior + 1):
        pairs = (i * spare + interior) // (2 * interior)
        cuts.append(edge_sites + i + 2 * pairs)
    cuts.append(sites)
    return validate_mps_ownership(
        tuple(tuple(range(a, b)) for a, b in zip(cuts[:-1], cuts[1:], strict=True)),
        sites,
        world_size,
    )


def _saturated_edge_width(widths: Sequence[int], world_size: int) -> int:
    """Find the final narrow cut before a uniform full-width interior.

    At width 64 a rectangular split otherwise competes with the full-width
    bucket on the end rank. Avoid thin interior shards and avoid moving
    almost all work off the ends when there are many sites per rank.
    """
    n = len(widths) - 1
    if world_size < 4 or (n - world_size) % 2:
        return 0
    peak = max(widths, default=0)
    if peak != 64:
        return 0
    edge = peak.bit_length() - 2
    interior = n - 2 * edge
    if not 3 * (world_size - 2) <= interior <= 2 * edge * (world_size - 2):
        return 0
    for cut, width in enumerate(widths):
        if width != 1 << min(cut, n - cut, edge + 1):
            return 0
    return edge


def gate_aligned_cost_aware_mps_ownership(
    bond_dimensions: Sequence[int],
    world_size: int,
    *,
    alignment: int = 2,
    cost_floor: float = 0.0,
    stagger_cuts: bool = False,
    saturated_cuts: bool = False,
    outward_splits: bool = False,
) -> tuple[tuple[int, ...], ...]:
    """Balance factorization work while keeping shard cuts gate-layer aligned."""
    n_qubits = len(tuple(bond_dimensions)) - 1
    if not 1 <= world_size <= n_qubits:
        raise ValueError("gate-aligned ownership requires 1 <= world_size <= n_qubits")
    if not 0.0 <= cost_floor <= 1.0:
        raise ValueError("cost_floor must be between zero and one")
    if stagger_cuts and alignment != 1:
        raise ValueError("stagger_cuts requires alignment=1")
    if alignment < 1:
        raise ValueError("alignment must be positive")
    if outward_splits and not saturated_cuts:
        raise ValueError("outward_splits requires saturated_cuts")
    if saturated_cuts and not stagger_cuts:
        raise ValueError("saturated_cuts requires stagger_cuts")
    if saturated_cuts and (edge := _saturated_edge_width(bond_dimensions, world_size)):
        # Move both rectangular factors to the end ranks, leaving at
        # least three sites per interior rank to stagger adjacent cuts.
        if outward_splits and n_qubits - 2 * (edge + 1) >= 3 * (world_size - 2):
            edge += 1
        return staggered_edge_ownership(n_qubits, world_size, edge)
    if world_size == 1:
        return (tuple(range(n_qubits)),)
    candidates = list(range(alignment, n_qubits, alignment))
    if len(candidates) < world_size - 1:
        raise ValueError("not enough aligned cuts for the requested world size")
    weights = mps_factorization_site_costs(bond_dimensions)
    # Small factorizations still incur launch and gate dispatch costs.
    if cost_floor:
        minimum = round(max(weights) * cost_floor)
        weights = tuple(max(minimum, weight) for weight in weights)
    prefix = [0]
    for weight in weights:
        prefix.append(prefix[-1] + int(weight))
    boundaries = [0]
    first_candidate = 0
    for rank in range(1, world_size):
        remaining_cuts = world_size - rank - 1
        last_candidate = len(candidates) - remaining_cuts
        target = prefix[-1] * rank / world_size
        window = candidates[first_candidate:last_candidate]
        cut = min(window, key=lambda value: (abs(prefix[value] - target), value))
        boundaries.append(cut)
        first_candidate = candidates.index(cut) + 1
    boundaries.append(n_qubits)
    if stagger_cuts:
        boundaries = _staggered_boundaries(prefix, boundaries)
    ownership = tuple(
        tuple(range(boundaries[rank], boundaries[rank + 1]))
        for rank in range(world_size)
    )
    return validate_mps_ownership(ownership, n_qubits, world_size)


def _bounded_load_ownership(
    bond_dimensions: Sequence[int],
    world_size: int,
    *,
    maximum_load_ratio: float,
    cut_penalty: Callable[[int, int], int],
    failure_message: str,
) -> tuple[tuple[int, ...], ...]:
    weights = mps_factorization_site_costs(bond_dimensions)
    prefix = [0]
    for weight in weights:
        prefix.append(prefix[-1] + int(weight))
    average = prefix[-1] / world_size
    maximum = average * maximum_load_ratio
    states: dict[tuple[int, int], tuple[int, float, tuple[int, ...]]] = {
        (0, 0): (0, 0.0, ())
    }
    n_qubits = len(weights)
    for rank_count in range(1, world_size + 1):
        minimum_end = rank_count
        maximum_end = n_qubits - (world_size - rank_count)
        for end in range(minimum_end, maximum_end + 1):
            candidates = []
            for start in range(rank_count - 1, end):
                previous = states.get((rank_count - 1, start))
                if previous is None:
                    continue
                load = prefix[end] - prefix[start]
                if load > maximum:
                    continue
                candidates.append(
                    (
                        previous[0] + cut_penalty(rank_count, end),
                        max(previous[1], abs(load - average)),
                        (*previous[2], end),
                    )
                )
            if candidates:
                states[(rank_count, end)] = min(candidates)
    result = states.get((world_size, n_qubits))
    if result is None:
        raise ValueError(failure_message)
    boundaries = (0, *result[2])
    ownership = tuple(
        tuple(range(boundaries[rank], boundaries[rank + 1]))
        for rank in range(world_size)
    )
    return validate_mps_ownership(ownership, n_qubits, world_size)


def communication_aware_mps_ownership(
    bond_dimensions: Sequence[int],
    world_size: int,
    *,
    boundary_penalties: Sequence[int],
    maximum_load_ratio: float = 1.25,
) -> tuple[tuple[int, ...], ...]:
    """Minimize cut traffic subject to a bounded factorization-load ratio."""
    bonds = tuple(int(value) for value in bond_dimensions)
    n_qubits = len(bonds) - 1
    penalties = tuple(int(value) for value in boundary_penalties)
    if len(penalties) != max(0, n_qubits - 1) or any(value < 0 for value in penalties):
        raise ValueError(
            "boundary_penalties must contain one non-negative value per bond"
        )
    if not 1 <= world_size <= n_qubits:
        raise ValueError(
            "communication-aware ownership requires 1 <= world_size <= n_qubits"
        )
    if maximum_load_ratio < 1:
        raise ValueError("maximum_load_ratio must be at least one")
    if world_size == 1:
        return (tuple(range(n_qubits)),)
    return _bounded_load_ownership(
        bonds,
        world_size,
        maximum_load_ratio=maximum_load_ratio,
        cut_penalty=lambda _rank_count, end: (
            0 if end == n_qubits else penalties[end - 1]
        ),
        failure_message="no communication-aware ownership satisfies the load bound",
    )


def topology_aware_mps_ownership(
    bond_dimensions: Sequence[int],
    world_size: int,
    *,
    local_world_size: int,
    boundary_penalties: Sequence[int],
    inter_node_multiplier: int = 8,
    maximum_load_ratio: float = 1.25,
) -> tuple[tuple[int, ...], ...]:
    """Place expensive cuts inside nodes while bounding factorization load.

    Rank shards remain ordered and contiguous.  A cut after every
    ``local_world_size`` ranks is classified as inter-node and receives the
    declared multiplier; this models placement cost without claiming an exact
    NCCL physical route.
    """
    bonds = tuple(int(value) for value in bond_dimensions)
    n_qubits = len(bonds) - 1
    penalties = tuple(int(value) for value in boundary_penalties)
    if not 1 <= world_size <= n_qubits:
        raise ValueError(
            "topology-aware ownership requires 1 <= world_size <= n_qubits"
        )
    if not 1 <= local_world_size <= world_size:
        raise ValueError("local_world_size must be between one and world_size")
    if world_size % local_world_size != 0:
        raise ValueError("world_size must be divisible by local_world_size")
    if len(penalties) != max(0, n_qubits - 1) or any(value < 0 for value in penalties):
        raise ValueError(
            "boundary_penalties must contain one non-negative value per bond"
        )
    if inter_node_multiplier < 1:
        raise ValueError("inter_node_multiplier must be positive")
    if maximum_load_ratio < 1:
        raise ValueError("maximum_load_ratio must be at least one")
    if world_size == 1:
        return (tuple(range(n_qubits)),)

    def topology_cut_penalty(rank_count: int, end: int) -> int:
        if end == n_qubits:
            return 0
        multiplier = inter_node_multiplier if rank_count % local_world_size == 0 else 1
        return penalties[end - 1] * multiplier

    return _bounded_load_ownership(
        bonds,
        world_size,
        maximum_load_ratio=maximum_load_ratio,
        cut_penalty=topology_cut_penalty,
        failure_message="no topology-aware ownership satisfies the load bound",
    )


def _owner(ownership: Sequence[Sequence[int]], qubit: int) -> int:
    for rank, qubits in enumerate(ownership):
        if int(qubit) in qubits:
            return rank
    raise KeyError(qubit)


def _weighted_ownership(
    weights: Sequence[int], world_size: int
) -> tuple[tuple[int, ...], ...]:
    total = max(1, sum(int(value) for value in weights))
    boundaries = [0]
    cumulative = 0
    cursor = 0
    for rank in range(world_size - 1):
        target = total * (rank + 1) / world_size
        max_cursor = len(weights) - (world_size - rank - 1)
        while cursor < max_cursor and cumulative + weights[cursor] <= target:
            cumulative += int(weights[cursor])
            cursor += 1
        cursor = max(cursor, boundaries[-1] + 1)
        boundaries.append(cursor)
    boundaries.append(len(weights))
    return tuple(
        tuple(range(boundaries[rank], boundaries[rank + 1]))
        for rank in range(world_size)
    )


@dataclass(frozen=True)
class ReverseMPSInitialization:
    state: RankOwnedMPSState
    ownership: tuple[tuple[int, ...], ...]
    global_shapes: dict[int, tuple[int, int, int, int]]
    batch_size: int
    device: torch.device
    dtype: torch.dtype


def initialize_reverse_mps_state(
    ir: CircuitIR,
    *,
    rank: int,
    world_size: int,
    device: torch.device | str | None,
    dtype: torch.dtype | None,
    max_bond: int | None,
    cutoff: float,
    svd_driver: str | None,
    initial_bond_dimension: int,
    initial_mps_tensors: Mapping[int, torch.Tensor] | None,
    site_ownership: Sequence[Sequence[int]] | None,
    truncated_gradient: TruncatedGradient = "refuse",
) -> ReverseMPSInitialization:
    """Resolve ownership and construct the rank-local initial MPS."""

    ownership = (
        initial_mps_ownership(ir.n_wires, world_size)
        if site_ownership is None
        else validate_mps_ownership(site_ownership, ir.n_wires, world_size)
    )
    resolved_device = torch.device(device or "cpu")
    resolved_dtype = dtype or getattr(torch, ir.dtype)
    if initial_mps_tensors is not None:
        local_tensors, batch_size, global_shapes = normalize_rank_owned_initial_tensors(
            initial_mps_tensors,
            ownership=ownership,
            rank=rank,
            world=world_size,
            n_qubits=ir.n_wires,
            device=resolved_device,
            dtype=resolved_dtype,
        )
        declared_batch = int(ir.metadata.get("batch_size", batch_size))
        if declared_batch != batch_size:
            raise MPSReverseContractError(
                f"circuit batch size {declared_batch} differs from initial MPS "
                f"{batch_size}"
            )
    else:
        batch_size = int(ir.metadata.get("batch_size", 1))
        global_shapes = {}
        for qubit in range(ir.n_wires):
            left_dim = 1 if qubit == 0 else initial_bond_dimension
            right_dim = 1 if qubit == ir.n_wires - 1 else initial_bond_dimension
            global_shapes[qubit] = (batch_size, left_dim, 2, right_dim)
        local_tensors = {}
        for qubit in ownership[rank]:
            _, left_dim, _, right_dim = global_shapes[qubit]
            tensor = torch.zeros(
                (batch_size, left_dim, 2, right_dim),
                dtype=resolved_dtype,
                device=resolved_device,
            )
            tensor[:, 0, 0, 0] = 1
            if initial_bond_dimension > 1:
                tensor[:, left_dim - 1, 1, right_dim - 1] = 1
                if qubit == 0:
                    tensor.mul_(2**-0.5)
            local_tensors[qubit] = tensor
    state = RankOwnedMPSState(
        ir.n_wires,
        batch_size,
        rank,
        world_size,
        MPSConfig(
            max_bond=max_bond,
            cutoff=cutoff,
            svd_driver=svd_driver,
            truncated_gradient=truncated_gradient,
        ),
        local_tensors,
        ownership,
    )
    return ReverseMPSInitialization(
        state,
        ownership,
        global_shapes,
        batch_size,
        resolved_device,
        resolved_dtype,
    )


__all__ = (
    "MPSPartition",
    "RankOwnedMPSState",
    "ReverseMPSInitialization",
    "cost_aware_mps_ownership",
    "communication_aware_mps_ownership",
    "gate_aligned_cost_aware_mps_ownership",
    "initial_mps_ownership",
    "initialize_reverse_mps_state",
    "mps_factorization_site_costs",
    "normalize_rank_owned_initial_tensors",
    "staggered_edge_ownership",
    "topology_aware_mps_ownership",
    "validate_mps_ownership",
)
