"""Rank-owned MPS state and partition contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from struct import Struct
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.runtime.distributed.scope_state import _resolve_process_group

from ....simulation.mps.models import MPSConfig, TruncatedGradient
from ....simulation.mps.rank_local import tensor_nbytes as _tensor_nbytes
from .errors import MPSFullMaterializationError, MPSReverseContractError
from .metadata_transport import _gather_byte_rows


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
    process_group: Any | None = None

    def owner(self, qubit: int) -> int:
        try:
            return _owner(self.ownership, qubit)
        except KeyError:
            raise KeyError(f"qubit {qubit} has no MPS owner") from None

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


def _snapshot_site_blocks(
    tensors: Mapping[int, torch.Tensor],
    sites: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[int, torch.Tensor], dict[int, tuple[int, int, int, int]]] | None:
    """Snapshot distinct, dense reverse inputs as bounded blocks of disjoint rows."""
    first = tensors[sites[0]]
    if type(first) is not torch.Tensor or first.ndim != 4:
        return None
    batch = first.shape[0]
    shapes: dict[int, tuple[int, int, int, int]] = {}
    groups: list[list[torch.Tensor]] = []
    previous: torch.Tensor | None = None
    dims: tuple[int, int, int, int] | None = None
    limit = 0
    for q in sites:
        t = tensors[q]
        if (
            type(t) is not torch.Tensor
            or t is previous
            or t.device != device
            or t.dtype != dtype
            or not t.is_contiguous()
        ):
            return None
        shape = t.shape
        if dims is None or shape != dims:
            if len(shape) != 4 or shape[0] != batch or shape[2] != 2:
                return None
            dims = (batch, shape[1], 2, shape[3])
            # One remaining row retains its whole block. Bound each block
            # to 1 MiB and the shard to 8 MiB even for sparse survivors.
            site_bytes = t.nbytes
            limit = min(32, (1 << 20) // max(1, site_bytes))
            if limit < 8 or site_bytes * len(sites) > 8 << 20:
                return None
            groups.append([])
        elif len(groups[-1]) >= limit:
            groups.append([])
        shapes[q] = dims
        groups[-1].append(t)
        previous = t

    local: dict[int, torch.Tensor] = {}
    start = 0
    for group in groups:
        stop = start + len(group)
        if len(group) >= 8:
            # Stack copies the inputs. Replay replaces whole sites, so
            # disjoint rows of this private allocation need no further clone.
            with torch.no_grad():
                rows = torch.stack(group).detach().unbind()
            local.update(zip(sites[start:stop], rows, strict=True))
        else:
            for index, tensor in enumerate(group, start):
                local[sites[index]] = tensor.detach().clone()
        start = stop
    return local, shapes


def _clone_rank_owned_initial_tensors(
    initial_tensors: Mapping[int, torch.Tensor],
    *,
    expected: set[int],
    rank: int,
    device: torch.device,
    dtype: torch.dtype,
    _share_readonly_runs: bool = False,
) -> tuple[dict[int, torch.Tensor], dict[int, tuple[int, int, int, int]]]:
    actual = {int(qubit) for qubit in initial_tensors}
    if actual != expected:
        raise MPSReverseContractError(
            f"rank {rank} initial MPS qubits differ: expected {sorted(expected)}, "
            f"received {sorted(actual)}"
        )
    ordered = sorted(expected)
    if (
        _share_readonly_runs
        and type(initial_tensors) is dict
        and len(ordered) >= 32
        and device.type in ("cpu", "cuda")
        and dtype in (torch.complex64, torch.complex128)
    ):
        snapshot = _snapshot_site_blocks(initial_tensors, ordered, device, dtype)
        if snapshot is not None:
            return snapshot
    local: dict[int, torch.Tensor] = {}
    shapes: dict[int, tuple[int, int, int, int]] = {}
    batch_size: int | None = None
    previous: torch.Tensor | None = None
    previous_site = -1
    for qubit in ordered:
        tensor = initial_tensors[qubit]
        # Reverse replay replaces sites and leaves their input storage intact.
        # Snapshot each repeated object once, never key by shape or data pointer.
        if tensor is previous and previous_site >= 0:
            local[qubit] = local[previous_site]
            shapes[qubit] = shapes[previous_site]
            continue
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
        if _share_readonly_runs and type(initial_tensors) is dict:
            previous = tensor
            previous_site = qubit
    return local, shapes


# The clone step checks physical dimension two and inserts sites in order.
# Send at most sixteen (start, stop, batch, left, right) rows per rank.
_SHAPE_RUN = Struct("<5q")
_SHAPE_FRAME = 16 * _SHAPE_RUN.size
_DENSE_SHAPE = Struct("=4q")  # Native int64 storage shared with PyTorch.


def _shape_frame(shapes: Mapping[int, tuple[int, int, int, int]]) -> bytearray:
    frame = bytearray(_SHAPE_FRAME)
    offset = 0
    start = stop = -1
    previous = None
    for site, shape in shapes.items():
        if previous != shape or site != stop:
            if previous is not None:
                batch, left, _, right = previous
                _SHAPE_RUN.pack_into(frame, offset, start, stop, batch, left, right)
                offset += _SHAPE_RUN.size
                if offset == _SHAPE_FRAME:
                    # An empty first row asks all peers for the dense exchange.
                    return bytearray(_SHAPE_FRAME)
            start, previous = site, shape
        stop = site + 1
    if previous is not None:
        batch, left, _, right = previous
        _SHAPE_RUN.pack_into(frame, offset, start, stop, batch, left, right)
    return frame


def _expand_shape_frames(
    frames: bytearray, n_qubits: int
) -> dict[int, tuple[int, int, int, int]] | None:
    # Check every overflow marker before interpreting any shard boundaries.
    if any(
        _SHAPE_RUN.unpack_from(frames, pos)[1] == 0
        for pos in range(0, len(frames), _SHAPE_FRAME)
    ):
        return None
    return _expand_shape_runs(_SHAPE_RUN.iter_unpack(frames), n_qubits)


def _expand_shape_runs(
    runs: Iterable[tuple[int, int, int, int, int]], n_qubits: int
) -> dict[int, tuple[int, int, int, int]]:
    """Validate a contiguous layout without rechecking identical interior bonds."""
    result: dict[int, tuple[int, int, int, int]] = {}
    bonds: list[int] = []
    batches: set[int] = set()
    for start, stop, batch, left, right in runs:
        if stop == 0:
            continue
        if not len(result) == start < stop <= n_qubits:
            raise MPSReverseContractError(
                "initial MPS does not cover every qubit exactly once"
            )
        if stop == start + 1:
            result[start] = (batch, left, 2, right)
        else:
            result.update(dict.fromkeys(range(start, stop), (batch, left, 2, right)))
        batches.add(batch)
        # All interior bonds in a constant run compare the same dimensions.
        # Check the first for the exact error index, then the outgoing bond.
        if stop > start + 1:
            bonds.append(start)
        if stop < n_qubits:
            bonds.append(stop - 1)
    if len(result) != n_qubits:
        raise MPSReverseContractError(
            "initial MPS does not cover every qubit exactly once"
        )
    _validate_initial_bonds(result, batches, bonds)
    return result


def _reconcile_initial_mps_shapes(
    shapes: Mapping[int, tuple[int, int, int, int]],
    *,
    world: int,
    n_qubits: int,
    device: torch.device,
    process_group: Any | None = None,
) -> dict[int, tuple[int, int, int, int]]:
    group = _resolve_process_group(process_group)
    if world == 1:
        result = dict(shapes)
        _validate_initial_mps_shapes(result, n_qubits)
        return result
    # Only use the bounded exchange when the gathered frames occupy less
    # than a quarter of the dense table, regardless of the local partition.
    if _SHAPE_FRAME * world < n_qubits * 8:
        frames = _gather_byte_rows(
            _shape_frame(shapes), device=device, group=group, world_size=world
        )
        expanded = _expand_shape_frames(frames, n_qubits)
        if expanded is not None:
            return expanded
    # Only serialize owned rows. The remaining bytes already represent
    # zeros for the sum, and the result can be unpacked without a list copy.
    data = bytearray(n_qubits * _DENSE_SHAPE.size)
    for qubit, shape in shapes.items():
        _DENSE_SHAPE.pack_into(data, qubit * _DENSE_SHAPE.size, *shape)
    host = torch.frombuffer(data, dtype=torch.int64).view(n_qubits, 4)
    shape_table = host.to(device, non_blocking=True)
    dist.all_reduce(shape_table, op=dist.ReduceOp.SUM, group=group)
    if shape_table is not host:
        host.copy_(shape_table)
    result = dict(enumerate(_DENSE_SHAPE.iter_unpack(data)))
    # enumerate supplies the complete index range by construction.
    _validate_initial_bonds(
        result, {shape[0] for shape in result.values()}, range(n_qubits - 1)
    )
    return result


def _validate_initial_mps_shapes(
    global_shapes: Mapping[int, tuple[int, int, int, int]], n_qubits: int
) -> int:
    if set(global_shapes) != set(range(n_qubits)):
        raise MPSReverseContractError(
            "initial MPS does not cover every qubit exactly once"
        )
    batches = {shape[0] for shape in global_shapes.values()}
    return _validate_initial_bonds(global_shapes, batches, range(n_qubits - 1))


def _validate_initial_bonds(
    global_shapes: Mapping[int, tuple[int, int, int, int]],
    batches: set[int],
    bonds: Sequence[int],
) -> int:
    if len(batches) != 1:
        raise MPSReverseContractError(
            "initial MPS batch dimensions differ across ranks"
        )
    if global_shapes[0][1] != 1 or global_shapes[len(global_shapes) - 1][3] != 1:
        raise MPSReverseContractError(
            "open-boundary MPS edge bond dimensions must be one"
        )
    for qubit in bonds:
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
    process_group: Any | None = None,
    _initial_shapes: dict[int, tuple[int, int, int, int]] | None = None,
    _share_readonly_runs: bool = False,
) -> tuple[dict[int, torch.Tensor], int, dict[int, tuple[int, int, int, int]]]:
    """Validate, clone, and globally reconcile a rank-owned initial MPS."""
    local, shapes = _clone_rank_owned_initial_tensors(
        initial_tensors,
        expected=set(ownership[rank]),
        rank=rank,
        device=device,
        dtype=dtype,
        _share_readonly_runs=_share_readonly_runs,
    )
    if _initial_shapes is not None:
        if any(_initial_shapes[q] != shape for q, shape in shapes.items()):
            raise MPSReverseContractError("initial MPS shape changed during training")
        # Gate splits update the working table. Keep the contract immutable.
        return local, _initial_shapes[0][0], _initial_shapes.copy()
    global_shapes = _reconcile_initial_mps_shapes(
        shapes,
        world=world,
        n_qubits=n_qubits,
        device=device,
        process_group=process_group,
    )
    return local, global_shapes[0][0], global_shapes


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


def gate_aligned_cost_aware_mps_ownership(
    bond_dimensions: Sequence[int], world_size: int, *, alignment: int = 2
) -> tuple[tuple[int, ...], ...]:
    """Balance factorization work while keeping shard cuts gate-layer aligned."""
    n_qubits = len(tuple(bond_dimensions)) - 1
    if not 1 <= world_size <= n_qubits:
        raise ValueError("gate-aligned ownership requires 1 <= world_size <= n_qubits")
    if alignment < 1:
        raise ValueError("alignment must be positive")
    if world_size == 1:
        return (tuple(range(n_qubits)),)
    candidates = list(range(alignment, n_qubits, alignment))
    if len(candidates) < world_size - 1:
        raise ValueError("not enough aligned cuts for the requested world size")
    weights = mps_factorization_site_costs(bond_dimensions)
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
    # Validated MPS partitions are ordered and contiguous. Looking through
    # every site for each gate would make a chain sweep quadratic.
    wire = int(qubit)
    for rank, qubits in enumerate(ownership):
        if qubits and qubits[0] <= wire <= qubits[-1]:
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


def _zero_product_sites(
    owned: tuple[int, ...], batch: int, dtype: torch.dtype, device: torch.device
) -> dict[int, torch.Tensor]:
    """Initialize writable, disjoint sites in blocks of at most 1 MiB or one site."""
    site_bytes = 2 * batch * dtype.itemsize
    block_size = max(1, min(1024, (1 << 20) // max(1, site_bytes)))
    local: dict[int, torch.Tensor] = {}
    for start in range(0, len(owned), block_size):
        sites = owned[start : start + block_size]
        block = torch.zeros((len(sites), batch, 1, 2, 1), dtype=dtype, device=device)
        # A scalar fill avoids lifting a CPU tensor for each accelerator site.
        block[:, :, 0, 0, 0].fill_(1)
        local.update(zip(sites, block.unbind(), strict=True))
    return local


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
    process_group: Any | None = None,
    _initial_shapes: dict[int, tuple[int, int, int, int]] | None = None,
    _share_readonly_runs: bool = False,
) -> ReverseMPSInitialization:
    """Resolve ownership and construct the rank-local initial MPS."""

    resolved_group = _resolve_process_group(process_group)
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
            _initial_shapes=_initial_shapes,
            _share_readonly_runs=_share_readonly_runs,
            process_group=resolved_group,
        )
        declared_batch = int(ir.metadata.get("batch_size", batch_size))
        if declared_batch != batch_size:
            raise MPSReverseContractError(
                f"circuit batch size {declared_batch} differs from initial MPS "
                f"{batch_size}"
            )
    elif initial_bond_dimension == 1:
        batch_size = int(ir.metadata.get("batch_size", 1))
        shape = (batch_size, 1, 2, 1)
        global_shapes = dict.fromkeys(range(ir.n_wires), shape)
        owned = ownership[rank]
        if _share_readonly_runs:
            # Reverse gates replace entries and snapshot their operands.
            # Keep one private seed per shard, just like repeated inputs.
            seed = torch.zeros(shape, dtype=resolved_dtype, device=resolved_device)
            seed[:, 0, 0, 0] = 1
            local_tensors = dict.fromkeys(owned, seed)
        else:
            local_tensors = _zero_product_sites(
                owned, batch_size, resolved_dtype, resolved_device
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
        process_group=resolved_group,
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
    "topology_aware_mps_ownership",
    "validate_mps_ownership",
)
