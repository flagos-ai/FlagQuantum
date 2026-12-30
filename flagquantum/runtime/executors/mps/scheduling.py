"""Dependency-preserving instruction scheduling for rank-owned MPS execution."""

from __future__ import annotations

import threading
import weakref
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.core.ir.circuit import Instruction

from .errors import NonlocalMPSCompilationError

_ROTATION_NAMES = frozenset(("rx", "ry", "rz", "rxx", "ryy", "rzz"))


def _inspect_forward_gates(
    instructions: Sequence[Instruction],
    *,
    plan_rebalances: bool,
    compile_site_kernels: bool,
) -> tuple[list[tuple[int, int]] | None, set[str], int]:
    """Validate routed instructions and collect cuts for the rotation planner."""
    rotation_bonds: list[tuple[int, int]] | None = [] if plan_rebalances else None
    names: set[str] = set()
    two_site_count = 0
    for index, instruction in enumerate(instructions):
        wires = instruction.wires
        two_site_count += len(wires) == 2
        if rotation_bonds is not None:
            if (
                instruction.name not in _ROTATION_NAMES
                or instruction.matrix is not None
                or instruction.metadata
            ):
                rotation_bonds = None
            else:
                names.add(instruction.name)
                if len(wires) == 2:
                    rotation_bonds.append((index, min(wires)))
        if (
            compile_site_kernels
            and instruction.name in {"rxx", "ryy", "rzz"}
            and wires != tuple(sorted(wires))
        ):
            raise NonlocalMPSCompilationError(
                "compiled site-sharded two-site rotations require ascending adjacent wire order"
            )
        if (
            instruction.metadata.get("is_channel")
            or len(wires) not in {1, 2}
            or (len(wires) == 2 and abs(wires[0] - wires[1]) != 1)
        ):
            raise NonlocalMPSCompilationError(
                f"instruction {index}:{instruction.name} on wires {wires} is "
                "not one-site or adjacent two-site; route it before MPS execution"
            )
    return rotation_bonds, names, two_site_count


def _brickwork_sweeps(cuts: list[tuple[int, int]] | None, sites: int) -> bool:
    """Match complete alternating parity layers in either traversal direction."""
    if not cuts or sites < 8 or len(cuts) < 2 * (sites - 1):
        return False
    offset = 0
    parity = cuts[0][1] % 2
    while offset < len(cuts):
        layer = range(parity, sites - 1, 2)
        if offset + len(layer) > len(cuts):
            return False
        if cuts[offset][1] != parity:
            layer = layer[::-1]
        for left in layer:
            if cuts[offset][1] != left:
                return False
            offset += 1
        parity ^= 1
    return True


def _full_rotation_sweeps(cuts: list[tuple[int, int]] | None, sites: int) -> bool:
    """Recognize full adjacent sweeps, ignoring intervening one-site gates."""
    span = sites - 1
    if not cuts or span < 2 or len(cuts) < 2 * span or len(cuts) % span:
        return False
    for start in range(0, len(cuts), span):
        first = cuts[start][1]
        direction = 1 if first == 0 else -1
        for offset in range(span):
            if cuts[start + offset][1] != first + direction * offset:
                return False
    return True


def _dense_projection_span(
    sites: int, ranks: int, cap: int | None, names: set[str], backend: str
) -> tuple[int, int] | None:
    """Find the two extremes of a short run of potentially binding cuts."""
    if (
        ranks not in (1, 2)
        or cap not in (128, 256, 512, 1024)
        or backend not in ("gloo", "nccl")
        or (cap == 1024 and (backend != "nccl" or sites != 23))
        or not names.intersection(("rx", "ry"))
    ):
        return None
    edge = cap.bit_length() - 1
    last = sites - edge - 2
    return (edge, last) if 1 <= last - edge <= 6 else None


def _center_projection_policy(
    cuts: list[tuple[int, int]] | None,
    ownership: tuple[tuple[int, ...], ...],
    cap: int | None,
    names: set[str],
    backend: str,
) -> tuple[bool, bool]:
    """Select square gauges and parity splitting from rank-shared inputs."""
    if (
        not cuts
        or cap is None
        or cap not in (128, 256, 512, 1024)
        or backend not in ("gloo", "nccl")
    ):
        return False, False
    half = cap.bit_length()
    sizes = tuple(map(len, ownership))
    parity = names <= {"rz", "rxx", "ryy", "rzz"}
    if sizes in ((half, half + 1), (2 * half + 1,)):
        # Two adjacent cuts can truncate. The compressed side switches
        # from right to left as the center advances across the middle site.
        # At cap 128 the extra NCCL exchanges cost more than a dense solve.
        eligible = (
            parity
            and (cap >= 256 or backend == "gloo")
            and all(left == i % (2 * half) for i, (_, left) in enumerate(cuts))
        )
        return eligible, eligible
    # At a single central cut both physical bases are complete.
    if sizes != (half, half):
        return False, False
    # Small NCCL exchanges can cost more than the saved solver work.
    sectors = parity and (cap >= 256 or backend == "gloo")
    if any(left != i % (2 * half - 1) for i, (_, left) in enumerate(cuts)):
        # Preserve the existing dense policy for non-parity reverse sweeps.
        if not sectors or not _full_rotation_sweeps(cuts, 2 * half):
            return False, False
    return cap <= 512 or sectors or backend == "nccl", sectors


def _rotation_topology(
    instructions: Sequence[Instruction],
    n_qubits: int,
    world_size: int,
    max_bond: int | None,
    rotation_bonds: list[tuple[int, int]] | None,
) -> list[tuple[int, int]] | None:
    topology = rotation_bonds if max_bond is None else None
    if (
        type(max_bond) is int
        and world_size > 1
        and len(instructions) <= 4096
        and n_qubits <= 8192
    ):
        # At zero cutoff only the ordered cuts and cap affect this plan.
        # Plain integers keep device storage and autograd graphs out of the plan.
        topology = [
            (index, min(int(site) for site in gate.wires))
            for index, gate in enumerate(instructions)
            if len(gate.wires) == 2
        ]
    return topology


def _product_run_end(
    instructions: Sequence[Instruction],
    index: int,
    products: Mapping[int, int],
    limit: int,
) -> int:
    """Stop before an overlapping pair, metadata or a migration checkpoint."""
    used: set[int] = set()
    stop = index
    while stop in products and stop - index < limit:
        candidate = instructions[stop]
        if candidate.metadata or not used.isdisjoint(candidate.wires):
            break
        used.update(candidate.wires)
        stop += 1
    return stop


def _shared_sweep_plan(
    cuts: list[tuple[int, int]] | None,
    sites: int,
    ranks: int,
    batch: int,
    cap: int | None,
) -> tuple[bool, bool]:
    """Return stationary brickwork and sample sharing for default canonical runs.

    Keep batched projections in the original orientation. Only the samples
    of one boundary solve are independent, not consecutive projections.
    """
    if ranks not in (1, 2) or batch not in (2, 4) or cap not in (128, 256, 512):
        return False, False
    if _brickwork_sweeps(cuts, sites):
        # Only the central bond can exceed the cap at this chain length.
        # Extra exchanges did not pay off on longer multi-cut layers.
        return True, ranks == 2 and sites == 2 * cap.bit_length()
    return False, ranks == 2 and _full_rotation_sweeps(cuts, sites)


def _fits_exact_sweep(bonds: list[tuple[int, int]], sites: int, cap: int) -> bool:
    """Prove every original thin split fits before changing any factorization."""
    dimensions = [1] * (sites + 1)
    for _, left in bonds:
        rank = 2 * min(dimensions[left], dimensions[left + 2])
        if rank > cap:
            return False
        dimensions[left + 1] = rank
    return True


# These built-in operators are diagonal in the computational basis for every
# valid parameter value. Custom matrices take the exact elementwise proof path
# below, so a matrix-based operation is never classified by its spelling.
_DIAGONAL_OPCODES = frozenset(
    {
        "i",
        "id",
        "z",
        "s",
        "sd",
        "sdg",
        "t",
        "td",
        "tdg",
        "rz",
        "phase",
        "p",
        "u1",
        "cz",
        "crz",
        "cphase",
        "rzz",
    }
)


@dataclass(frozen=True)
class MPSForwardInstructionSchedule:
    """An auditable execution order over original circuit indices."""

    instruction_order: tuple[int, ...]
    wave_count: int
    reordered_instruction_count: int
    policy: str = "dependency_preserving_commuting_waves_v1"
    # Indexed by original instruction index.  The executor uses equal wave
    # identifiers to batch mutually commuting rank-local gates.  Empty means
    # the policy did not expose dependency waves (compiled or rebalance order).
    instruction_waves: tuple[int, ...] = ()

    @property
    def reordered(self) -> bool:
        return any(
            position != instruction
            for position, instruction in enumerate(self.instruction_order)
        )


# Proofs are keyed by tensor identity and its in-place mutation counter. The
# cache holds only a weak reference, so dropping a circuit releases its
# matrices even when their entries have not been evicted yet. A changed
# ``_version`` invalidates the proof, including mutations made through views
# because PyTorch views share the base tensor's version counter.
_MATRIX_DIAGONAL_CACHE_LOCK = threading.RLock()
_MATRIX_DIAGONAL_CACHE: dict[
    tuple[int, int],
    tuple[weakref.ReferenceType[torch.Tensor], int, bool],
] = {}


def _remove_matrix_diagonal_cache_entry(
    key: tuple[int, int],
    reference: weakref.ReferenceType[torch.Tensor],
) -> None:
    with _MATRIX_DIAGONAL_CACHE_LOCK:
        entry = _MATRIX_DIAGONAL_CACHE.get(key)
        if entry is not None and entry[0] is reference:
            del _MATRIX_DIAGONAL_CACHE[key]


def _matrix_diagonal_cache_remover(
    key: tuple[int, int],
) -> Callable[[weakref.ReferenceType[torch.Tensor]], None]:
    def remove(reference: weakref.ReferenceType[torch.Tensor]) -> None:
        _remove_matrix_diagonal_cache_entry(key, reference)

    return remove


def _clear_matrix_diagonal_cache() -> None:
    """Drop every cached proof; intended for tests and diagnostics."""
    with _MATRIX_DIAGONAL_CACHE_LOCK:
        _MATRIX_DIAGONAL_CACHE.clear()


def _is_functorch_wrapped(matrix: torch.Tensor) -> bool:
    functorch = getattr(getattr(torch, "_C", None), "_functorch", None)
    wrapped_check = getattr(functorch, "is_functorch_wrapped_tensor", None)
    if wrapped_check is None:
        return False
    try:
        return bool(wrapped_check(matrix))
    except Exception:
        return True


def _matrix_is_cacheable(matrix: torch.Tensor) -> bool:
    """Restrict identity-keyed caching to plain eager tensor objects."""
    if type(matrix) is not torch.Tensor:
        return False
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if is_compiling is not None:
        try:
            if is_compiling():
                return False
        except Exception:
            return False
    return not _is_functorch_wrapped(matrix)


def _matrix_version(matrix: torch.Tensor) -> int | None:
    try:
        return int(matrix._version)
    except (AttributeError, TypeError):
        return None


def _store_matrix_diagonality(
    matrix: torch.Tensor,
    arity: int,
    version: int,
    value: bool,
) -> None:
    key = (id(matrix), arity)
    reference = weakref.ref(
        matrix,
        _matrix_diagonal_cache_remover(key),
    )
    with _MATRIX_DIAGONAL_CACHE_LOCK:
        _MATRIX_DIAGONAL_CACHE[key] = (reference, version, value)


def _matrix_diagonal_flags(
    instructions: Sequence[Instruction],
) -> list[bool | None]:
    """Prove exact computational-basis diagonality for carried matrices.

    Matrices are grouped by device and dtype so CUDA inputs are checked in one
    synchronous decision per group rather than one host transfer per gate.
    ``None`` means the gate carries no torch matrix and still needs opcode
    classification. Unchanged plain tensors reuse a previously proven result
    keyed by identity and ``_version``; any in-place mutation recomputes it.
    """

    flags: list[bool | None] = [None] * len(instructions)
    groups: dict[
        tuple[torch.device, torch.dtype, int],
        list[tuple[int, torch.Tensor, torch.Tensor, int, int | None]],
    ] = defaultdict(list)
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    allow_cache = True
    if is_compiling is not None:
        try:
            allow_cache = not is_compiling()
        except Exception:
            allow_cache = False

    cache = _MATRIX_DIAGONAL_CACHE
    with _MATRIX_DIAGONAL_CACHE_LOCK:
        for index, instruction in enumerate(instructions):
            matrix = instruction.matrix
            if matrix is None:
                continue
            if not isinstance(matrix, torch.Tensor):
                flags[index] = False
                continue
            arity = len(instruction.wires)
            dimension = 2**arity
            if (
                matrix.ndim < 2
                or matrix.shape[-2] != dimension
                or matrix.shape[-1] != dimension
                or matrix.numel() == 0
            ):
                flags[index] = False
                continue
            version: int | None = None
            if allow_cache and type(matrix) is torch.Tensor:
                try:
                    version = matrix._version
                except AttributeError:
                    version = None
                if version is not None:
                    entry = cache.get((id(matrix), arity))
                    if entry is not None:
                        reference, cached_version, value = entry
                        if reference() is matrix and cached_version == version:
                            flags[index] = value
                            continue
                    if _is_functorch_wrapped(matrix):
                        version = None
            reshaped = matrix.detach().reshape(-1, dimension, dimension)
            groups[(matrix.device, matrix.dtype, arity)].append(
                (index, reshaped, matrix, arity, version)
            )

    for entries in groups.values():
        operators = torch.cat([reshaped for _, reshaped, *_ in entries], dim=0)
        diagonals = operators.diagonal(dim1=-2, dim2=-1)
        valid = operators == torch.diag_embed(diagonals)
        valid = valid.all(dim=(-2, -1)) & torch.isfinite(diagonals).all(dim=-1)
        rows = valid.tolist()
        cursor = 0
        for index, reshaped, original, arity, version in entries:
            width = int(reshaped.shape[0])
            value = all(rows[cursor : cursor + width])
            cursor += width
            flags[index] = value
            if version is not None and _matrix_version(original) == version:
                _store_matrix_diagonality(original, arity, version, value)
    return flags


def _diagonal_flags(instructions: Sequence[Instruction]) -> list[bool]:
    carried = _matrix_diagonal_flags(instructions)
    return [
        (
            is_diagonal
            if is_diagonal is not None
            else instruction.matrix is None
            and instruction.name in _DIAGONAL_OPCODES
            and not instruction.metadata.get("is_channel")
        )
        for instruction, is_diagonal in zip(instructions, carried, strict=True)
    ]


def _forward_schedule(
    instructions: Sequence[Instruction],
    ownership: Sequence[Sequence[int]],
    compiled: bool,
    threshold: float,
) -> MPSForwardInstructionSchedule:
    """Compiled caches and migration checkpoints both use input order."""
    if not compiled and threshold == float("inf"):
        return plan_mps_forward_schedule(instructions, ownership=ownership)
    size = len(instructions)
    return MPSForwardInstructionSchedule(
        tuple(range(size)),
        int(bool(size)) if compiled else size,
        0,
        policy="compiled_layer_order" if compiled else "rebalance_ordered",
    )


def _independent_sweep_order(
    cuts: list[tuple[int, int]] | None,
    ownership: tuple[tuple[int, ...], ...],
    cap: int | None,
) -> list[tuple[int, int]] | None:
    """Pair each independent prefix gate's component root with its reporter.

    A boundary stays at bond one until its first gate. Freeze the groups
    before a new crossing can join previously active shards. A group can
    span several adjacent ranks if it already exchanged boundary gates.
    """
    if not cuts or len(ownership) < 2 or cap is None:
        return None
    owners = [rank for rank, sites in enumerate(ownership) for _ in sites]
    dims = [1] * (len(owners) + 1)
    touched: set[int] = set()
    projected: set[int] = set()
    active: set[int] = set()
    stop = len(cuts)
    for index, (_, left) in enumerate(cuts):
        if left not in touched:
            # A first crossing between two existing blocks may couple
            # their centers even when both endpoints have the same owner.
            if len(active) >= 2 and left - 1 in touched and left + 1 in touched:
                stop = index
                break
            touched.add(left)
            if len(touched) == len(owners) - 1:
                return None
        width = 2 * min(dims[left], dims[left + 2])
        dims[left + 1] = min(width, cap)
        if width > cap:
            projected.add(left)
            active.add(owners[left])
    if len(active) < 2:
        return None
    # Untouched cuts have bond one. Their right sites are the starts
    # of independent intervals, including intervals inside one shard.
    roots = [0]
    for wire in range(1, len(owners)):
        roots.append(roots[-1] if wire - 1 in touched else wire)
    if len({roots[left] for left in projected}) < 2:
        return None
    return [(roots[left], owners[left]) for _, left in cuts[:stop]]


def plan_mps_forward_schedule(
    instructions: Sequence[Instruction],
    *,
    ownership: Sequence[Sequence[int]] | None = None,
) -> MPSForwardInstructionSchedule:
    """Return a legal order that exposes commuting gates as parallel waves.

    Two operations are treated as commuting only when the sites they act on are
    disjoint, or when both operators are proven diagonal in the computational
    basis. Every other overlapping pair keeps its input order. A gate joins the
    first wave after all of its noncommuting predecessors.

    When rank ownership is supplied, one commuting wave is pipelined across
    ranks. Commuting two-site gates local to each rank stay contiguous and
    retain their input order, which preserves the monotonically growing bond
    dimensions of a neighbouring-bond sweep. Cross-rank boundary gates run
    afterwards in greedily selected disjoint rank pairs. With one rank owner
    the input order is preserved exactly.
    """

    if not instructions:
        return MPSForwardInstructionSchedule((), 0, 0, instruction_waves=())

    diagonal = _diagonal_flags(instructions)
    # Per-site maxima make the dependency wave computation linear in instruction
    # count and operation arity instead of quadratic in gate count.
    latest_any_wave: dict[int, int] = {}
    latest_nondiagonal_wave: dict[int, int] = {}
    waves: list[int] = []
    for index, instruction in enumerate(instructions):
        wires = tuple(int(wire) for wire in instruction.wires)
        if diagonal[index]:
            predecessors = (latest_nondiagonal_wave.get(wire, -1) for wire in wires)
        else:
            predecessors = (latest_any_wave.get(wire, -1) for wire in wires)
        wave = max(predecessors, default=-1) + 1
        waves.append(wave)
        for wire in wires:
            latest_any_wave[wire] = max(latest_any_wave.get(wire, -1), wave)
            if not diagonal[index]:
                latest_nondiagonal_wave[wire] = max(
                    latest_nondiagonal_wave.get(wire, -1),
                    wave,
                )

    if ownership is not None and len(ownership) <= 1:
        return MPSForwardInstructionSchedule(
            tuple(range(len(instructions))),
            max(waves, default=-1) + 1,
            0,
            instruction_waves=tuple(waves),
        )

    by_wave: dict[int, list[int]] = defaultdict(list)
    for index, wave in enumerate(waves):
        by_wave[int(wave)].append(index)

    owner_by_wire: dict[int, int] | None = None
    if ownership is not None:
        owner_by_wire = {}
        for owner, owned_wires in enumerate(ownership):
            for wire in owned_wires:
                owner_by_wire[int(wire)] = int(owner)

    def _ordered_wave(wave_instructions: list[int]) -> list[int]:
        if owner_by_wire is None:
            return wave_instructions
        one_site: list[int] = []
        local_two_site: dict[int, list[int]] = defaultdict(list)
        boundary_two_site: list[tuple[int, int, int]] = []
        for index in wave_instructions:
            instruction = instructions[index]
            wires = tuple(int(wire) for wire in instruction.wires)
            if len(wires) == 1:
                one_site.append(index)
                continue
            if len(wires) != 2:
                # A dense multi-site operation is kept in place; the MPS
                # executor has already validated arity before scheduling.
                one_site.append(index)
                continue
            left_owner = owner_by_wire.get(wires[0])
            right_owner = owner_by_wire.get(wires[1])
            if left_owner is None or right_owner is None:
                one_site.append(index)
            elif left_owner == right_owner:
                local_two_site[left_owner].append(index)
            else:
                boundary_two_site.append(
                    (min(left_owner, right_owner), max(left_owner, right_owner), index)
                )

        ordered = list(one_site)
        for owner in sorted(local_two_site):
            ordered.extend(local_two_site[owner])

        # Greedily pack boundary gates into rounds with disjoint rank pairs.
        # This exposes independent P2P exchanges without changing the original
        # order inside any rank or pair.
        remaining = list(boundary_two_site)
        while remaining:
            used_ranks: set[int] = set()
            next_remaining: list[tuple[int, int, int]] = []
            for pair in remaining:
                left_owner, right_owner, index = pair
                if left_owner in used_ranks or right_owner in used_ranks:
                    next_remaining.append(pair)
                    continue
                ordered.append(index)
                used_ranks.add(left_owner)
                used_ranks.add(right_owner)
            remaining = next_remaining
        return ordered

    order = tuple(
        index for wave in sorted(by_wave) for index in _ordered_wave(by_wave[wave])
    )
    reordered = sum(
        position != instruction for position, instruction in enumerate(order)
    )
    return MPSForwardInstructionSchedule(
        instruction_order=order,
        wave_count=max(waves, default=-1) + 1,
        reordered_instruction_count=reordered,
        instruction_waves=tuple(waves),
    )


def _rank_local_one_site_batches(
    instructions: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    schedule: MPSForwardInstructionSchedule,
    rank: int,
) -> dict[int, tuple[int, ...]]:
    """Pack disjoint, same-wave, same-rank one-site gates into batches.

    Metadata-bearing operations and channels are execution barriers. Within a
    barrier-delimited dependency-wave segment, greedy qubit-disjoint packing
    keeps every site's gate order intact while exposing independent sites to
    one batched contraction.
    """

    if len(schedule.instruction_waves) != len(instructions):
        return {}
    owner_by_wire = {
        int(wire): owner
        for owner, owned_wires in enumerate(ownership)
        for wire in owned_wires
    }
    by_segment_wave: dict[tuple[int, int], list[int]] = {}
    segment = 0
    for index in schedule.instruction_order:
        instruction = instructions[index]
        if instruction.metadata:
            # Channels and metadata-bearing custom operations keep their
            # scheduling role and are never reordered across by this packing.
            segment += 1
            continue
        wires = tuple(int(wire) for wire in instruction.wires)
        if len(wires) != 1 or owner_by_wire.get(wires[0]) != rank:
            continue
        wave = int(schedule.instruction_waves[index])
        by_segment_wave.setdefault((segment, wave), []).append(index)

    batches: dict[int, tuple[int, ...]] = {}
    for key in sorted(by_segment_wave):
        packed: list[list[int]] = []
        used_wires: list[set[int]] = []
        for index in by_segment_wave[key]:
            wire_set = {int(instructions[index].wires[0])}
            for position, occupied in enumerate(used_wires):
                if occupied.isdisjoint(wire_set):
                    packed[position].append(index)
                    occupied.update(wire_set)
                    break
            else:
                packed.append([index])
                used_wires.append(wire_set)
        for group in packed:
            if len(group) > 1:
                batches[group[0]] = tuple(group)
    return batches


def _rank_local_two_site_batches(
    instructions: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    schedule: MPSForwardInstructionSchedule,
    rank: int,
) -> dict[int, tuple[int, ...]]:
    """Pack disjoint, same-wave, same-rank adjacent gates into batches."""

    if len(schedule.instruction_waves) != len(instructions):
        return {}
    owner_by_wire = {
        int(wire): owner
        for owner, owned_wires in enumerate(ownership)
        for wire in owned_wires
    }
    by_wave: dict[int, list[int]] = {}
    for index in schedule.instruction_order:
        instruction = instructions[index]
        wires = tuple(int(wire) for wire in instruction.wires)
        if (
            len(wires) != 2
            or wires[0] + 1 != wires[1]
            or instruction.metadata.get("is_channel")
            or owner_by_wire.get(wires[0]) != rank
            or owner_by_wire.get(wires[1]) != rank
        ):
            continue
        by_wave.setdefault(schedule.instruction_waves[index], []).append(index)

    batches: dict[int, tuple[int, ...]] = {}
    for wave in sorted(by_wave):
        packed: list[list[int]] = []
        used_wires: list[set[int]] = []
        for index in by_wave[wave]:
            wire_set = {int(wire) for wire in instructions[index].wires}
            for position, occupied in enumerate(used_wires):
                if occupied.isdisjoint(wire_set):
                    packed[position].append(index)
                    occupied.update(wire_set)
                    break
            else:
                packed.append([index])
                used_wires.append(wire_set)
        for group in packed:
            if len(group) > 1:
                batches[group[0]] = tuple(group)
    return batches


def _rank_boundary_gate_batches(
    instructions: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    schedule: MPSForwardInstructionSchedule,
) -> dict[int, tuple[int, ...]]:
    """Pack consecutive, same-wave boundaries on disjoint sites.

    Unlike the scheduler's matching rounds, a batch may reuse a rank on
    different sites. That lets an interior rank exchange both boundaries of
    its block in one pipelined phase while keeping every factorization on a
    disjoint tensor pair. Any non-boundary instruction, dependency-wave
    boundary, overlapping site, or repeated directed rank pair flushes the
    current batch, so overlapping factorization order is never changed.
    """

    if len(schedule.instruction_waves) != len(instructions):
        return {}
    owner_by_wire = {
        int(wire): owner
        for owner, owned_wires in enumerate(ownership)
        for wire in owned_wires
    }
    batches: dict[int, tuple[int, ...]] = {}
    group: list[int] = []
    used_wires: set[int] = set()
    used_pairs: set[tuple[int, int]] = set()
    group_wave: int | None = None

    def flush() -> None:
        nonlocal group_wave
        if len(group) > 1:
            batches[group[0]] = tuple(group)
        group.clear()
        used_wires.clear()
        used_pairs.clear()
        group_wave = None

    for index in schedule.instruction_order:
        instruction = instructions[index]
        wires = tuple(int(wire) for wire in instruction.wires)
        left_wire, right_wire = sorted(wires) if len(wires) == 2 else (None, None)
        left_rank = owner_by_wire.get(left_wire) if left_wire is not None else None
        right_rank = owner_by_wire.get(right_wire) if right_wire is not None else None
        eligible = (
            len(wires) == 2
            and left_wire is not None
            and right_wire is not None
            and left_wire + 1 == right_wire
            and not instruction.metadata.get("is_channel")
            and left_rank is not None
            and right_rank is not None
            and left_rank != right_rank
        )
        if not eligible:
            flush()
            continue
        assert (
            left_wire is not None
            and right_wire is not None
            and left_rank is not None
            and right_rank is not None
        )
        wave = int(schedule.instruction_waves[index])
        wire_set: set[int] = {left_wire, right_wire}
        pair = (left_rank, right_rank)
        if group_wave is not None and (
            wave != group_wave
            or not used_wires.isdisjoint(wire_set)
            or pair in used_pairs
        ):
            flush()
        group_wave = wave
        group.append(index)
        used_wires.update(wire_set)
        used_pairs.add(pair)
    flush()
    return batches


def _same_host_pipeline_boundary_gate_batches(
    instructions: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    schedule: MPSForwardInstructionSchedule,
    *,
    local_world_size: int,
) -> dict[int, tuple[int, ...]]:
    """Drop cross-host gates from otherwise pipeline-eligible boundary groups.

    Boundary batches contain pairwise-disjoint gates from one dependency
    wave. Splitting a group preserves both properties. Same-host members keep
    their nonblocking CUDA IPC pipeline while a cross-host member remains on
    the explicit blocking distributed fallback. Every rank uses the same
    contiguous local-rank partition and therefore makes the same split.
    """

    if (
        isinstance(local_world_size, bool)
        or not isinstance(local_world_size, int)
        or local_world_size <= 0
    ):
        return {}
    owner_by_wire = {
        int(wire): owner
        for owner, owned_wires in enumerate(ownership)
        for wire in owned_wires
    }
    eligible: dict[int, tuple[int, ...]] = {}
    for group in _rank_boundary_gate_batches(
        instructions,
        ownership,
        schedule,
    ).values():
        same_host: list[int] = []
        for member in group:
            wires = tuple(int(wire) for wire in instructions[member].wires)
            left_rank = owner_by_wire[wires[0]]
            right_rank = owner_by_wire[wires[1]]
            if left_rank // local_world_size == right_rank // local_world_size:
                same_host.append(member)
        if len(same_host) > 1:
            eligible[same_host[0]] = tuple(same_host)
    return eligible


__all__ = ["MPSForwardInstructionSchedule", "plan_mps_forward_schedule"]


def _can_pipeline_boundary_batches(
    transport: object,
    *,
    batch_size: int,
    max_bond: int | None,
    element_size: int,
    world_size: int,
    rank: int,
    local_world_size: int | None = None,
    include_cross_host: bool = False,
) -> bool:
    """Check the global tensor bound against every transport route."""

    resolved_local_world_size = (
        world_size if local_world_size is None else local_world_size
    )
    if (
        not bool(
            getattr(
                transport,
                "supports_pipelined_boundary_batches",
                False,
            )
        )
        or isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
        or isinstance(max_bond, bool)
        or not isinstance(max_bond, int)
        or max_bond <= 0
        or isinstance(element_size, bool)
        or not isinstance(element_size, int)
        or element_size <= 0
        or isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size <= 1
        or isinstance(resolved_local_world_size, bool)
        or not isinstance(resolved_local_world_size, int)
        or resolved_local_world_size <= 0
        or resolved_local_world_size > world_size
        or world_size % resolved_local_world_size != 0
        or isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < world_size
    ):
        return False
    tensor_bytes = batch_size * 2 * max_bond * max_bond * element_size
    eligibility = getattr(
        transport,
        "can_pipeline_boundary_batch",
        None,
    )
    if not callable(eligibility):
        return False
    try:
        if include_cross_host:
            return bool(
                eligibility(
                    tensor_bytes=tensor_bytes,
                    world_size=world_size,
                    rank=rank,
                    local_world_size=resolved_local_world_size,
                    include_cross_host=True,
                )
            )
        return bool(
            eligibility(
                tensor_bytes=tensor_bytes,
                world_size=world_size,
                rank=rank,
                local_world_size=resolved_local_world_size,
            )
        )
    except TypeError:
        return False
