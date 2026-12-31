"""Experimental exact single-node propagation over disjoint Pauli coordinates."""

from __future__ import annotations

import math
import re
import statistics
import time
from dataclasses import dataclass, replace
from typing import Any

from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError, ValidationError

from ._packed import _ALPHABET
from ._sparse_rules import Rule, rules
from .sparse import SparsePauliPlan, _words


@dataclass(frozen=True)
class RankSlice:
    """Ownership of a half-open coefficient interval and its partial readout."""

    rank: int
    device: int
    start: int
    stop: int
    term_count: int
    expectation: float
    workspace_bytes: int | None


@dataclass(frozen=True)
class ShardedReadout:
    """Scalar forward result and single-node ownership evidence."""

    expectation: float
    term_count: int
    world_size: int
    local_world_size: int
    node_count: int
    rank_placement: tuple[RankSlice, ...]
    distribution_semantics: str
    intra_node_communication_bytes: int
    inter_node_communication_bytes: int
    collective_counts: dict[str, int]
    p2p_counts: dict[str, int]
    network_backend: str
    claim_evidence_type: str = "development_evidence"
    scalability_claim_allowed: bool = False
    scalability_blockers: tuple[str, ...] = (
        "forward_readout_only",
        "single_node_only",
        "no_capacity_gate",
    )


def _index(key: int, r: Rule) -> int:
    return ((key >> r.a) & 3) | (((key >> r.b) & 3) << 2)


def _image(key: int, r: Rule) -> int:
    d = r.delta[_index(key, r)]
    return key ^ ((d & 3) << r.a) ^ ((d >> 2) << r.b)


def _index_generator(
    key: int, pivots: dict[int, tuple[int, int]], new_bit: int
) -> int | None:
    """Return existing coordinates, or insert an independent generator."""
    mask = 0
    while key:
        pivot = key.bit_length() - 1
        row = pivots.get(pivot)
        if row is None:
            pivots[pivot] = key, mask ^ new_bit
            return None
        vector, coeff = row
        mask ^= coeff
        key ^= vector
    return mask


def _compile(
    steps: tuple[Rule, ...], key: int, *, sparse: bool = False
) -> tuple[list[Rule], list[int], list[int], int]:
    """Track the affine support through Clifford maps and local rotations."""
    basis: list[int] = []
    pivots: dict[int, tuple[int, int]] = {}
    gates: list[Rule] = []
    splits: list[int] = []
    peers: list[int] = []
    for r in steps:
        split = peer = 0
        if r.generator:
            # Anticommutation is linear in the Pauli bits. Checking the
            # origin and each translated basis vector covers the entire span.
            if not r.branch[_index(key, r)] and not any(
                r.branch[_index(key ^ v, r)] for v in basis
            ):
                continue
            # A Clifford invalidates the index. Rebuild only when an active
            # rotation needs the transformed basis.
            if basis and not pivots:
                for i, vector in enumerate(basis):
                    pivot = vector.bit_length() - 1
                    if pivot in pivots:
                        _index_generator(vector, pivots, 1 << i)
                    else:
                        pivots[pivot] = vector, 1 << i
            mask = _index_generator(r.generator, pivots, 1 << len(basis))
            if mask is None:
                if not sparse and len(basis) >= 31:
                    raise CapabilityError(
                        "At most 31 independent rotation generators are supported"
                    )
                split = 1 << len(basis)
                basis.append(r.generator)
            else:
                peer = mask
        else:
            key = _image(key, r)
            transformed = [_image(v, r) for v in basis]
            if transformed != basis:
                pivots.clear()
                basis = transformed
        gates.append(r)
        splits.append(split)
        peers.append(peer)
    # Place frequently exchanged coordinates in low positions so that
    # most partners remain in the same warp, block or device.
    counts = [0] * len(basis)
    for mask in peers:
        while mask:
            bit = mask & -mask
            counts[bit.bit_length() - 1] += 1
            mask ^= bit
    order = sorted(range(len(basis)), key=counts.__getitem__, reverse=True)
    if sparse:
        # Earlier unused splits occupy the high bits that select ranks.
        used_count = sum(count > 0 for count in counts)
        order[used_count:] = reversed(order[used_count:])
    remap = [0] * len(basis)
    for new, old in enumerate(order):
        remap[old] = 1 << new

    def permute(mask: int) -> int:
        result = 0
        while mask:
            bit = mask & -mask
            result |= remap[bit.bit_length() - 1]
            mask ^= bit
        return result

    return (
        gates,
        [remap[s.bit_length() - 1] if s else 0 for s in splits],
        list(map(permute, peers)),
        1 << len(basis),
    )


def _compact_stages(
    split: list[int], peer: list[int], local: int
) -> tuple[tuple[int, int, int, int], ...]:
    """Fuse independent splits, single-bit butterflies and a Clifford tail."""
    n = sum(bool(s) for s in split)
    end = n + sum(bool(m) for m in peer)
    if (
        local < 256
        or not all(split[:n])
        or not all(m and not m & (m - 1) for m in peer[n:end])
    ):
        return ()
    stages = []
    begin = partner = 0
    shift = 3
    for i in range(n, end):
        m = peer[i]
        if m >= local or (m >= 8 and not (1 << shift <= m < 32 << shift)):
            stages.append((begin, i, shift, partner))
            begin = i
            partner = m // local
            shift = 3 if partner else min(m.bit_length() - 1, local.bit_length() - 6)
    stages.append((begin, len(peer), shift, partner))
    return tuple(stages)


def _key_table(gates: list[Rule], split: list[int]) -> list[int]:
    """Tabulate the XOR of generators for each byte of a coordinate."""
    table = [0] * 1024
    for gate, bit in zip(gates, split, strict=True):
        if bit:
            byte, offset = divmod(bit.bit_length() - 1, 8)
            for i in range(256):
                if i & (1 << offset):
                    table[256 * byte + i] ^= gate.generator
    return table


def _block_splits(
    gates: list[Rule], splits: list[int], peer: list[int], local: int
) -> list[int]:
    """Select disjoint early rotations to distribute wide ranks over blocks."""
    if local < 1 << 28:
        return []
    used = 0
    for mask in peer:
        used |= mask
    support = 0
    selected = []
    # Even a full expansion of ten rotations fits before the first
    # possible handoff. No block ownership decision may remain after it.
    for i, (gate, split) in enumerate(zip(gates[:10], splits[:10], strict=True)):
        wires = (3 << gate.a) | (3 << gate.b)
        if not split or wires & support:
            break
        support |= wires
        if split < local and not split & used:
            selected.append(i)
            if len(selected) == 4:
                break
    return selected


def _rank_rules(
    gates: list[Rule], splits: list[int], local: int, rank: int
) -> tuple[Rule, ...]:
    """Project each owned split onto exactly one of its two branches."""
    zeros = (0.0,) * 16
    result = []
    for gate, split in zip(gates, splits, strict=True):
        owner_bit = split // local
        if owner_bit:
            gate = (
                replace(gate, factor=zeros)
                if rank & owner_bit
                else replace(gate, branch=zeros)
            )
        result.append(gate)
    return tuple(result)


class ShardedPauliPlan:
    """Prepare one exact Pauli readout. CPU mode mirrors the CUDA rank slices."""

    def __init__(
        self,
        program: CircuitIR,
        label: str,
        *,
        devices: tuple[int, ...],
        backend: str = "cuda",
        layout: str = "dense",
    ) -> None:
        ir = ensure_circuit_ir(program)
        if layout not in ("dense", "sparse"):
            raise ValidationError("Expected dense or sparse layout")
        limit = 1024 if layout == "sparse" else 32
        if not 1 <= ir.n_wires <= limit:
            raise CapabilityError(f"Sharded readout supports 1 to {limit} qubits")
        if (
            not isinstance(label, str)
            or len(label) != ir.n_wires
            or not re.fullmatch("[IXZY]+", label)
        ):
            raise ValidationError("Expected one uppercase Pauli letter per qubit")
        if backend not in ("cpu", "cuda"):
            raise ValidationError("Expected cpu or cuda backend")
        ranks = len(devices)
        if (
            not ranks
            or ranks & (ranks - 1)
            or any(type(d) is not int or d < 0 for d in devices)
            or len(set(devices)) != ranks
        ):
            raise ValidationError(
                "Expected a power of two distinct nonnegative device indices"
            )
        if backend == "cpu":
            try:
                import numpy
            except ImportError as exc:
                raise CapabilityError("The CPU mirror requires NumPy") from exc
            self._np = numpy
        self.devices = tuple(devices)
        self.backend = backend
        self.initial = sum(_ALPHABET.index(c) << (2 * i) for i, c in enumerate(label))
        steps = tuple(reversed(tuple(rules(ir))))
        gates, split, peer, size = _compile(
            steps, self.initial, sparse=layout == "sparse"
        )
        if size < ranks:
            raise CapabilityError(
                "Rank boundaries would create empty coordinate intervals"
            )
        self.size = size
        self.local = size // ranks
        self._sparse: list[SparsePauliPlan] = []
        self._seeds: list[Any] = []
        if layout == "sparse":
            if any(p >= self.local for p in peer):
                raise CapabilityError(
                    "Sparse ranks need independent splits untouched by later merges"
                )
            self._label = label
            selected = _block_splits(gates, split, peer, self.local)
            if backend == "cuda":
                try:
                    import cupy as cp
                except ImportError as exc:
                    raise CapabilityError("CUDA sharding requires CuPy") from exc
                if max(devices) >= cp.cuda.runtime.getDeviceCount():
                    raise CapabilityError("A requested CUDA device is unavailable")
            for rank, d in enumerate(devices):
                steps = _rank_rules(gates, split, self.local, rank)
                if backend == "cpu":
                    plan = SparsePauliPlan._from_rules(ir.n_wires, steps, backend)
                else:
                    with cp.cuda.Device(d):
                        plan = SparsePauliPlan._from_rules(ir.n_wires, steps, backend)
                        if selected and plan._frontier is not None:
                            plan._blocks = 1 << len(selected)
                            for bit, gate in enumerate(selected):
                                plan._modes[gate] = 1 | (4 << bit)
                        self._seeds.append(
                            cp.asarray(
                                [_words(self.initial, plan._words)], dtype=cp.uint64
                            )
                        )
                        cp.cuda.get_current_stream().synchronize()
                self._sparse.append(plan)
            return
        self._cuts = tuple(
            (i, p) for i, p in enumerate(peer, 1) if p >= min(256, self.local)
        )
        self._transfers = sum(p >= self.local for p in peer)
        # Local XOR offsets never cross a power-of-two chunk of this size.
        local_bits = max((p & (self.local - 1) for p in peer), default=0).bit_length()
        self._chunk = min(self.local, max(65536, 1 << local_bits))
        self._gates = gates
        self._split = split
        self._peer = peer
        self._cuda: list[tuple[Any, tuple[Any, ...]]] = []
        self._stages = _compact_stages(split, peer, self.local) if self._cuts else ()
        if backend == "cuda":
            try:
                import cupy as cp
            except ImportError as exc:
                raise CapabilityError("CUDA sharding requires CuPy") from exc
            from flagquantum.simulation.kernels.pauli_sharded import (
                compact_kernel,
                staged_kernel,
                tile_kernel,
            )

            if max(devices) >= cp.cuda.runtime.getDeviceCount():
                raise CapabilityError("A requested CUDA device is unavailable")
            for partner in {p // self.local for _, p in self._cuts if p >= self.local}:
                for rank, d in enumerate(devices):
                    if not cp.cuda.runtime.deviceCanAccessPeer(
                        d, devices[rank ^ partner]
                    ):
                        raise CapabilityError(
                            "CUDA peer access is required between XOR partners"
                        )
                    if self._stages:
                        with cp.cuda.Device(d):
                            try:
                                cp.cuda.runtime.deviceEnablePeerAccess(
                                    devices[rank ^ partner]
                                )
                            except cp.cuda.runtime.CUDARuntimeError as exc:
                                if exc.status != 704:
                                    raise
            lookup = _key_table(gates, split) if self._stages else []
            for d in devices:
                with cp.cuda.Device(d):
                    args: tuple[Any, ...] = (
                        cp.asarray([(g.a, g.b) for g in gates], dtype=cp.int32),
                        cp.asarray([g.delta for g in gates], dtype=cp.uint8),
                        cp.asarray([g.factor for g in gates], dtype=cp.float64),
                        cp.asarray([g.branch for g in gates], dtype=cp.float64),
                        cp.asarray([g.generator for g in gates], dtype=cp.uint64),
                        cp.asarray(split, dtype=cp.uint32),
                        cp.asarray(peer, dtype=cp.uint32),
                    )
                    if self._stages:
                        args += (cp.asarray(lookup, dtype=cp.uint64),)
                        kernel = compact_kernel()
                    else:
                        kernel = staged_kernel() if self._cuts else tile_kernel()
                    self._cuda.append((kernel, args))
                    cp.cuda.get_current_stream().synchronize()

    @classmethod
    def autotune(
        cls,
        program: CircuitIR,
        label: str,
        *,
        devices: tuple[int, ...],
    ) -> tuple[ShardedPauliPlan, dict[int, float]]:
        """Time feasible power-of-two prefixes once for repeated CUDA readouts.

        Return the fastest prepared plan and median seconds by device count.
        Explicit construction always honors the requested device tuple.
        """
        if (
            not devices
            or any(type(d) is not int or d < 0 for d in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValidationError("Expected distinct nonnegative device indices")
        try:
            import cupy as cp
        except ImportError as exc:
            raise CapabilityError("CUDA sharding requires CuPy") from exc
        if max(devices) >= cp.cuda.runtime.getDeviceCount():
            raise CapabilityError("A requested CUDA device is unavailable")
        timings: dict[int, float] = {}
        best = None
        error: Exception | None = None
        for exponent in range(len(devices).bit_length()):
            ranks = 1 << exponent
            pool = cp.cuda.MemoryPool()
            try:
                # Keep plan tables on the caller's allocator. Only temporary
                # readout storage belongs to the per-trial pool.
                candidate = cls(program, label, devices=devices[:ranks])
                with cp.cuda.using_allocator(pool.malloc):
                    candidate.readout()
                    candidate.readout()
                    samples = []
                    for _ in range(5):
                        start = time.perf_counter()
                        candidate.readout()
                        samples.append(time.perf_counter() - start)
                timings[ranks] = statistics.median(samples)
                if best is None or timings[ranks] < timings[len(best.devices)]:
                    best = candidate
            except (CapabilityError, cp.cuda.memory.OutOfMemoryError) as exc:
                error = exc.with_traceback(None)
            finally:
                for d in devices[:ranks]:
                    with cp.cuda.Device(d):
                        pool.free_all_blocks()
        if best is None:
            raise CapabilityError("No feasible CUDA device prefix") from error
        return best, timings

    def _mirror(self) -> list[tuple[float, int]]:
        """Keep separate rows for each simulated rank and exchange XOR slices."""
        np = self._np
        ranks = np.arange(len(self.devices), dtype=np.uint64)[:, None]
        columns = np.arange(self._chunk, dtype=np.uint64)[None, :]
        count = np.zeros(len(self.devices), dtype=np.int64)
        total = np.zeros(len(self.devices), dtype=np.float64)
        for lo in range(0, self.local, self._chunk):
            slots = ranks * self.local + lo + columns
            keys = np.full(slots.shape, self.initial, dtype=np.uint64)
            values = np.ones(slots.shape, dtype=np.float64)
            for g, split, peer in zip(
                self._gates, self._split, self._peer, strict=True
            ):
                index = ((keys >> g.a) & 3) | (((keys >> g.b) & 3) << 2)
                primary = values * np.asarray(g.factor)[index]
                if peer:
                    extra = values * np.asarray(g.branch)[index]
                    values = (
                        primary
                        + extra[
                            ranks ^ (peer // self.local),
                            columns ^ (peer & (self.local - 1)),
                        ]
                    )
                elif split:
                    second = (slots & split) != 0
                    values = np.where(
                        second, values * np.asarray(g.branch)[index], primary
                    )
                    keys[second] ^= np.uint64(g.generator)
                else:
                    values = primary
                    delta = np.asarray(g.delta, dtype=np.uint64)[index]
                    keys ^= ((delta & 3) << g.a) ^ ((delta >> 2) << g.b)
            count += np.count_nonzero(values, axis=1)
            total += np.where((keys & 0x5555555555555555) == 0, values, 0.0).sum(axis=1)
        return [(float(v), int(c)) for v, c in zip(total, count, strict=True)]

    def _sparse_readout(self) -> ShardedReadout:
        """Queue all bounded prefixes first. Larger frontiers resume locally."""
        pending = []
        if self.backend == "cuda":
            import cupy as cp

            for d, plan, seed in zip(
                self.devices, self._sparse, self._seeds, strict=True
            ):
                with cp.cuda.Device(d):
                    pending.append(plan._launch_frontier(seed))
        slices = []
        readback = 0
        for rank, (d, plan) in enumerate(zip(self.devices, self._sparse, strict=True)):
            if self.backend == "cpu":
                result = plan.readout(self._label)
            else:
                with cp.cuda.Device(d):
                    seed = self._seeds[rank]
                    prefix = pending[rank]
                    # The general kernel updates its input keys in place.
                    result = plan._finish(seed if prefix else seed.copy(), prefix)
                    readback += 48 * plan._blocks if prefix else 8
            start = rank * self.local
            slices.append(
                RankSlice(
                    rank,
                    d,
                    start,
                    start + self.local,
                    result.term_count,
                    result.expectation,
                    None,
                )
            )
        ranks = len(slices)
        return ShardedReadout(
            expectation=math.fsum(r.expectation for r in slices),
            term_count=sum(r.term_count for r in slices),
            world_size=ranks,
            local_world_size=ranks,
            node_count=1,
            rank_placement=tuple(slices),
            distribution_semantics=(
                "sharded_across_ranks" if ranks > 1 else "single_device_fast_path"
            ),
            intra_node_communication_bytes=readback,
            inter_node_communication_bytes=0,
            collective_counts={"host_sum": 1},
            p2p_counts={},
            network_backend="cuda_host_readback" if pending else "cpu_mirror",
        )

    def readout(self) -> ShardedReadout:
        """Launch all local shards before reducing their scalar pairs on the host."""
        if self._sparse:
            return self._sparse_readout()
        ranks = len(self.devices)
        slices = []
        pending: list[Any] = []
        mirror = self._mirror() if self.backend == "cpu" else []
        blocks = (self.local + 255) // 256
        if self.backend == "cuda":
            import cupy as cp
        if self.backend == "cuda" and self._stages:
            from flagquantum.simulation.kernels.pauli_sharded import run_compact

            pending = run_compact(
                self.devices, self._cuda, self.initial, self.local, self._stages
            )
        elif self.backend == "cuda" and self._cuts:
            from flagquantum.simulation.kernels.pauli_sharded import run_segments

            pending = run_segments(
                self.devices,
                self._cuda,
                self.initial,
                self.local,
                len(self._gates),
                self._cuts,
            )
        elif self.backend == "cuda":
            for rank, d in enumerate(self.devices):
                with cp.cuda.Device(d):
                    kernel, args = self._cuda[rank]
                    partial = cp.empty((blocks, 2), dtype=cp.float64)
                    kernel(
                        (blocks,),
                        (256,),
                        (
                            cp.uint64(self.initial),
                            cp.uint32(rank * self.local),
                            cp.uint32(self.local),
                            *args,
                            cp.int32(len(self._gates)),
                            partial,
                        ),
                    )
                    pending.append(partial.sum(axis=0))
        for rank, d in enumerate(self.devices):
            start = rank * self.local
            if self.backend == "cuda":
                with cp.cuda.Device(d):
                    val, num = pending[rank].get()
                total, count = float(val), int(num)
                stride = 32 if self._cuts else 0
                if self._stages:
                    stride = 16 if self._transfers else 8
                workspace = blocks * 16 + 16 + stride * self.local
            else:
                total, count = mirror[rank]
                workspace = self._chunk * 24
            slices.append(
                RankSlice(rank, d, start, start + self.local, count, total, workspace)
            )
        return ShardedReadout(
            expectation=math.fsum(s.expectation for s in slices),
            term_count=sum(s.term_count for s in slices),
            world_size=ranks,
            local_world_size=ranks,
            node_count=1,
            rank_placement=tuple(slices),
            distribution_semantics=(
                "sharded_across_ranks" if ranks > 1 else "single_device_fast_path"
            ),
            intra_node_communication_bytes=(16 * ranks if self.backend == "cuda" else 0)
            + 8 * self.size * self._transfers,
            inter_node_communication_bytes=0,
            collective_counts={"host_sum": 1},
            p2p_counts=(
                {"coefficient_vectors": ranks * self._transfers}
                if self._transfers
                else {}
            ),
            network_backend=(
                (
                    ("cuda_peer_read" if self._stages else "cuda_peer_copy")
                    if self._transfers
                    else "cuda_host_readback"
                )
                if self.backend == "cuda"
                else "cpu_mirror"
            ),
        )
