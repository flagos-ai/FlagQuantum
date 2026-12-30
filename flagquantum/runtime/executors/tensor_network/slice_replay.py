"""Replay one local forward and its explicit pullback with fresh gate values."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import groupby
from threading import local

import torch

from flagquantum.compute.local.pytorch import (
    CUDAGraphReplay,
    CUDAPlatformRuntime,
    CUDAStream,
    capture_cuda_graph,
    cuda_can_isolate_warmup,
    cuda_free_bytes,
    cuda_graph_device,
    cuda_stream_is_capturing,
    cuda_warmup_pool,
    cuda_warmup_stream,
)
from flagquantum.simulation.tensor_network.contraction import _slice_nodes
from flagquantum.simulation.tensor_network.models import (
    DEFAULT_WRITE_WEIGHT,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.stages import kahan_add, pair_equation

from .compiled_execution import (
    CompiledTNReverseSchedule,
    _compile_validated_forward,
    _compile_validated_reverse,
    _execute_validated_forward,
    _OperandStacks,
    _propagate_compiled_cotangents,
    _StageSums,
)
from .cpu_pair import _grid_three_m, cpu_pullback, matrix_pair_with_tape
from .distributed_dag import DistributedTNContractionDAG
from .finite_checks import _count_nonfinite_tensors
from .matrix_replay import (
    MatrixBatch,
    execute_matrix_batches,
    forward_matrix_batches,
    plan_matrix_batches,
    shared_matrix_batches,
    split_large_matrix_batches,
)
from .reverse_dag import (
    DistributedTNReverseDAG,
    DistributedTNReverseRecord,
    DistributedTNReverseResult,
    _propagate_cotangents,
)


def _pack_cotangents(
    tensors: Sequence[torch.Tensor], prefix: torch.Size
) -> torch.Tensor:
    """Flatten consecutive gate gradients in replay order.

    A permuted gate may need a separate copy just to reshape it. Concatenate
    equal shapes first so one strided copy handles a whole run. Keep the
    operands at most four-dimensional for the CUDA batched cat kernel.
    """
    pieces: list[torch.Tensor] = []
    for shape, group in groupby(tensors, key=lambda t: t.shape):
        block = list(group)
        rank = len(shape) - len(prefix)
        if (
            len(block) < 3
            or not 2 <= rank <= 4
            or all(t.is_contiguous() for t in block)
        ):
            pieces.extend(t.reshape(*prefix, -1) for t in block)
        elif prefix and rank == 4:
            # A slice axis would make a two-qubit gate rank five. Unbind
            # the views and concatenate all gates of each slice in turn.
            rows = zip(*(t.unbind() for t in block), strict=True)
            flat = torch.cat([v for row in rows for v in row])
            pieces.append(flat.reshape(*prefix, -1))
        else:
            pieces.append(torch.cat(block, dim=len(prefix)).reshape(*prefix, -1))
    return torch.cat(pieces, dim=-1)


@dataclass(frozen=True)
class _ReplayLayout:
    """Immutable metadata for one validated sliced contraction."""

    keys: tuple[str, ...]
    shapes: tuple[torch.Size, ...]
    elements: int
    input_bytes: int
    tape_bytes: int

    @classmethod
    def from_dag(cls, dag: DistributedTNContractionDAG) -> _ReplayLayout:
        leaves = [v for v in dag.values if v.producer_id is None]
        shapes = tuple(torch.Size(v.shape) for v in leaves)
        return cls(
            tuple(v.value_id for v in leaves),
            shapes,
            sum(shape.numel() for shape in shapes),
            sum(v.nbytes for v in leaves),
            sum(v.nbytes for v in dag.values),
        )


@dataclass(frozen=True)
class _Snapshot:
    """The output and every leaf cotangent share a single replay clone."""

    keys: tuple[str, ...]
    shapes: tuple[torch.Size, ...]
    output_shape: torch.Size
    schedule: CompiledTNReverseSchedule | None = None
    shared_inputs: frozenset[str] = frozenset()

    sums: _StageSums | None = None

    batches: tuple[MatrixBatch, ...] = ()
    shared_batches: tuple[MatrixBatch, ...] = ()

    def _execution_order(self, reverse: DistributedTNReverseDAG) -> tuple[str, ...]:
        if self.batches:
            return tuple(
                pair.record.reverse_id
                for batch in reversed(self.batches)
                for pair in batch.pairs
            )
        if self.schedule is None:
            return tuple(record.reverse_id for record in reverse.records)
        return tuple(
            op
            for stage in self.schedule.stages
            for bucket in stage
            for op in bucket.reverse_ids
        )

    def inputs(self, packed: torch.Tensor) -> dict[str, torch.Tensor]:
        chunks = packed.split_with_sizes(
            [shape.numel() for shape in self.shapes], dim=-1
        )
        return {
            key: part.view((*packed.shape[:-1], *shape))
            for key, part, shape in zip(self.keys, chunks, self.shapes, strict=True)
        }

    def execute(
        self,
        dag: DistributedTNContractionDAG,
        reverse: DistributedTNReverseDAG,
        packed: torch.Tensor,
    ) -> torch.Tensor:
        if self.batches:
            output, gradients = execute_matrix_batches(
                self.batches, self.inputs(packed), dag.output_value_id
            )
            if output.shape != self.output_shape:
                raise RuntimeError("unexpected matrix replay output shape")
            return _pack_cotangents(
                [output, *(gradients[key] for key in self.keys)], torch.Size()
            )
        # Carry the leading slice axis through all contractions. Same-shape
        # operation buckets stack on a separate axis before the slice axis.
        if self.sums is not None and (
            self.schedule is None
            or (packed.ndim != 1 and not (packed.ndim == 2 and len(packed) == 2))
        ):
            raise ValueError("stage sums require one or two compiled slices per rank")
        batched = packed.ndim == 2
        prefix = packed.shape[:-1]
        # Keep the forward matrix layouts for the two adjoint products
        # when reordering large real or complex operands would require copies.
        matrix_tape = (
            self.schedule is not None
            and (not batched or self.sums is not None)
            and packed.dtype in (torch.complex128, torch.float64)
        )
        stacks: _OperandStacks = {}
        if self.schedule is not None:
            outputs = {r.reverse_id: r.output_value_id for r in reverse.records}
            stacks = {
                tuple(outputs[r] for r in bucket.reverse_ids): None
                for stage in self.schedule.stages
                for bucket in stage
                if len(bucket.reverse_ids) > 1
            }
        tape = _execute_validated_forward(
            dag,
            self.inputs(packed),
            matrix_tape=matrix_tape,
            stacks=stacks,
            slice_axis=batched,
            shared_inputs=self.shared_inputs,
            sums=self.sums,
        )
        output = tape[dag.output_value_id]
        if self.schedule is None:
            gradients, executed, accumulated = _propagate_cotangents(
                dag, reverse, tape, torch.ones_like(output)
            )
        else:
            gradients, executed, accumulated = _propagate_compiled_cotangents(
                dag,
                reverse,
                tape,
                schedule=self.schedule,
                slice_axis=batched,
                cpu_bmm=matrix_tape,
                sums=self.sums,
                stacks=stacks,
            )
        if (
            accumulated
            or len(executed) != len(reverse.records)
            or tuple(executed) != self._execution_order(reverse)
            or output.shape != prefix + self.output_shape
        ):
            raise RuntimeError("slice replay requires a complete pair contraction tree")
        return _pack_cotangents(
            [output, *(gradients[key] for key in self.keys)], prefix
        )

    def execute_shared(
        self,
        dag: DistributedTNContractionDAG,
        reverse: DistributedTNReverseDAG,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        """Stream row-dependent branches and pull back each common branch once."""
        shared = self.inputs(rows[0])
        shared = {k: v for k, v in shared.items() if k in self.shared_inputs}
        fixed: list[DistributedTNReverseRecord] = []
        varying: list[DistributedTNReverseRecord] = []

        def forward(
            record: DistributedTNReverseRecord, tape: dict[str, torch.Tensor]
        ) -> None:
            a, b = record.input_value_ids
            eq = pair_equation(
                record.left_labels, record.right_labels, record.output_labels
            )
            tape[record.output_value_id], tape[a], tape[b] = matrix_pair_with_tape(
                eq, tape[a], tape[b]
            )

        def backward(
            records: list[DistributedTNReverseRecord],
            tape: dict[str, torch.Tensor],
            grads: dict[str, torch.Tensor],
        ) -> None:
            for record in reversed(records):
                a, b = record.input_value_ids
                left, right, out = (
                    record.left_labels,
                    record.right_labels,
                    record.output_labels,
                )
                grads[a], grads[b] = cpu_pullback(
                    pair_equation(out, right, left),
                    pair_equation(left, out, right),
                    grads.pop(record.output_value_id),
                    tape.pop(a),
                    tape.pop(b),
                )

        if self.shared_batches:
            common = {
                pair.record.output_value_id
                for batch in self.shared_batches
                for pair in batch.pairs
            }
            varying = [
                op
                for op in reversed(reverse.records)
                if op.output_value_id not in common
            ]
            pullback = forward_matrix_batches(self.shared_batches, shared)
        else:
            for record in reversed(reverse.records):
                if all(k in shared for k in record.input_value_ids):
                    fixed.append(record)
                    forward(record, shared)
                else:
                    varying.append(record)
        # The contraction tree has a single consumer per edge. Only the
        # roots crossing into a varying branch need a summed cotangent.
        boundary = tuple(k for op in varying for k in op.input_value_ids if k in shared)
        if not varying:
            boundary = (dag.output_value_id,)
        seeds: dict[str, torch.Tensor] = {}
        results: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
        for row in rows.unbind():
            tape = self.inputs(row)
            tape.update((k, shared[k]) for k in boundary)
            for record in varying:
                forward(record, tape)
            # Retain the matrix layout selected by the first consumer so
            # subsequent rows need no repeated permutation of a large root.
            if not results:
                shared.update((k, tape[k]) for k in boundary)
            value = tape[dag.output_value_id]
            grads = {dag.output_value_id: torch.ones_like(value)}
            backward(varying, tape, grads)
            for key in boundary:
                seed = grads.pop(key)
                seeds[key] = seeds[key] + seed if key in seeds else seed
            results.append((value, grads))
        if self.shared_batches:
            pullback(seeds)
        else:
            backward(fixed, shared, seeds)
        # Identical slices of a leaf refer to the same source tensor. Route
        # the sum through its first view and zero the duplicate VJP slots.
        zero_row = self.inputs(torch.zeros_like(rows[0]))
        zeros = {key: zero_row[key] for key in seeds}
        packed = []
        for i, (value, grads) in enumerate(results):
            grads.update(zeros if i else seeds)
            packed.append(
                _pack_cotangents([value, *(grads[k] for k in self.keys)], torch.Size())
            )
        return torch.stack(packed)

    def execute_rows(
        self,
        dag: DistributedTNContractionDAG,
        reverse: DistributedTNReverseDAG,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorize independent slices only during warmup and capture."""
        if len(rows) == 1:
            return self.execute(dag, reverse, rows[0]).unsqueeze(0)

        if self.schedule is None:
            raise ValueError("paired replay needs a staged reverse schedule")
        return self.execute(dag, reverse, rows)

    def unpack(
        self, reverse: DistributedTNReverseDAG, result: torch.Tensor
    ) -> tuple[torch.Tensor, DistributedTNReverseResult]:
        output, flat = result.split_with_sizes(
            [self.output_shape.numel(), result.numel() - self.output_shape.numel()]
        )
        gradients = self.inputs(flat)
        # Only a failing check needs individual host reads for the exact count.
        nonfinite = 0
        if not bool(torch.isfinite(flat).all()):
            nonfinite = sum(
                int(not bool(torch.isfinite(g).all())) for g in gradients.values()
            )
        return output.view(self.output_shape), DistributedTNReverseResult(
            input_cotangents=gradients,
            reverse_dag_identity=reverse.identity,
            executed_reverse_ids=self._execution_order(reverse),
            accumulated_cotangent_count=0,
            nonfinite_cotangent_count=nonfinite,
        )


@dataclass(frozen=True)
class _Entry:
    key: tuple[str, str, torch.device]
    buffer: torch.Tensor
    graph: CUDAGraphReplay
    snapshot: _Snapshot
    local_rows: int
    deterministic: bool = False
    three_m: bool = False


_last: ContextVar[_Entry | None] = ContextVar("tn_local_slice_graph", default=None)


class _Warmup(local):
    """Reuse one synchronized side stream per thread to bound BLAS workspaces."""

    def __init__(self) -> None:
        self.stream: CUDAStream | None = None

    def for_device(self, device: torch.device) -> CUDAStream:
        if self.stream is None or self.stream.device != device:
            self.stream = CUDAPlatformRuntime().stream(device)
        return self.stream


_warmup = _Warmup()


_PACKED_REPLAY_LIMIT = 4096
_PREPARED_GRID_LIMIT = 4608
_EIGHT_RANK_LIMIT = 5120
_EIGHT_RANK_TAPE_LIMIT = 38 * 1024**3
_SMALL_TAPE_LIMIT = 64 * 1024**2
_PACKED_TAPE_LIMIT = 768 * 1024**2
_STREAMED_COMPLEX_LIMIT = 2 * 1024**3
_LARGE_ROW_LIMIT = 5 * 1024**3
# This limit counts the complex128 DAG before conversion to real storage.
_SINGLE_REAL_TAPE_LIMIT = 12 * 1024**3
_STAGED_REAL_TAPE_LIMIT = 16 * 1024**3


def _capture_fits(device: torch.device, tape_bytes: int) -> bool:
    """Allow larger local tapes only with ample space for graph temporaries."""
    return tape_bytes <= 32 * 1024**2 or (
        tape_bytes <= _SMALL_TAPE_LIMIT and cuda_free_bytes(device) >= 32 * tape_bytes
    )


# Per-rank FP64 free memory floors for the five-stage grid. Isolated
# capture reserved 22, 16, 13 and 11 GiB respectively (twice for complex).
# Prefer the shallowest reconstruction that leaves room for scratch.
_CHECKPOINT_GIB = {0: 27, 1: 20, 2: 17, 4: 14}


def _checkpoint_depth(free: int, real: bool) -> int:
    for depth, gib in _CHECKPOINT_GIB.items():
        if free >= gib * (1 if real else 2) * 1024**3:
            return depth
    return 4  # The width guard rejects even the smallest footprint.


def _capture_width(
    packed: torch.Tensor,
    tape_bytes: int,
    *,
    staged: bool = False,
    wide: bool = False,
    isolate_warmup: bool = False,
    extended: bool = False,
    checkpoint_depth: int = 0,
    large_row: bool = False,
) -> int:
    """Bound the combined tape and preserve the single-slice memory guard."""
    if extended:
        # Five stages keep four 1 GiB boundaries live in both directions.
        # The measured peaks (43/22 GiB) include the reverse scratch.
        if not (
            staged
            and wide
            and isolate_warmup
            and packed.ndim == 2
            and len(packed) == 1
            and packed.dtype in (torch.float64, torch.complex128)
            and tape_bytes <= _EIGHT_RANK_TAPE_LIMIT
        ):
            return 0
        required = (
            _CHECKPOINT_GIB[checkpoint_depth]
            * (2 if packed.is_complex() else 1)
            * 1024**3
        )
        return int(cuda_free_bytes(packed.device) >= required)
    if (
        staged
        and wide
        and isolate_warmup
        and packed.ndim == 2
        and len(packed) in (1, 2)
        and packed.dtype in (torch.float64, torch.complex128)
        and tape_bytes <= _STAGED_REAL_TAPE_LIMIT
    ):
        # Warmup and capture no longer coexist. The tape estimate is
        # per row in complex128 bytes, even for structurally real grids.
        physical = tape_bytes if packed.is_complex() else (tape_bytes + 1) // 2
        overhead = 4 * 1024**3
        if len(packed) == 2:
            # Budget both rows plus 3/8 extra for reverse scratch. Keep
            # fixed headroom for exchanges, workspaces and fragmentation
            # even when the paired tape is smaller than the measured grid.
            physical *= 2
            floor = 44 if packed.is_complex() else 24
            required = max(floor * 1024**3, (11 * physical + 7) // 8 + overhead)
        else:
            required = min(12 * physical, 2 * physical + overhead)
        return len(packed) if cuda_free_bytes(packed.device) >= required else 0
    # Two rows require an isolated warmup and a bounded wide grid.
    if staged and packed.ndim == 2 and len(packed) == 2:
        return 0
    if staged and packed.dtype == torch.complex128:
        if packed.ndim != 2 or len(packed) != 1:
            return 0
        if tape_bytes <= _SINGLE_REAL_TAPE_LIMIT // 2:
            return int(cuda_free_bytes(packed.device) >= 12 * tape_bytes)
        return int(
            wide
            and tape_bytes <= _STAGED_REAL_TAPE_LIMIT
            and cuda_free_bytes(packed.device) >= 72 * 1024**3
        )
    if staged and tape_bytes > _SINGLE_REAL_TAPE_LIMIT:
        # A single staged FP64 row stores at most 8 GiB, half the
        # complex128 DAG estimate. Reserve at least eight further tapes
        # for adjoints, stage boundaries, capture and solver workspaces.
        return int(
            packed.ndim == 2
            and len(packed) == 1
            and packed.dtype == torch.float64
            and tape_bytes <= _STAGED_REAL_TAPE_LIMIT
            and cuda_free_bytes(packed.device) >= 6 * _SINGLE_REAL_TAPE_LIMIT
        )
    # A packed replay can stream multiple assignments through one graph.
    # Keep one row for larger contractions and reserve room for the
    # reverse pass, staged operands, workspaces and the training process.
    # A single verified real assignment needs neither a slice axis nor
    # extra rows. Its FP64 forward tape is half the complex128 estimate.
    # Leave at least eleven more tapes free for backward and capture.
    if tape_bytes > _PACKED_TAPE_LIMIT:
        # A complex row occupies the full logical tape. Stream through
        # one graph only and leave space for capture and reverse scratch.
        if packed.dtype == torch.complex128:
            if large_row and tape_bytes > _STREAMED_COMPLEX_LIMIT:
                # Keep one row live with at least twelve tapes of headroom
                # for the reverse graph, allocator pools and workspaces.
                return int(
                    packed.ndim == 2
                    and len(packed) == 1
                    and tape_bytes <= _LARGE_ROW_LIMIT
                    and cuda_free_bytes(packed.device) >= 64 * 1024**3
                )
            return int(
                packed.ndim == 2
                and len(packed) == 1
                and tape_bytes <= _STREAMED_COMPLEX_LIMIT
                and cuda_free_bytes(packed.device)
                >= max(64 * _PACKED_TAPE_LIMIT, 32 * tape_bytes)
            )
        return int(
            len(packed) == 1
            and packed.dtype == torch.float64
            and tape_bytes <= _SINGLE_REAL_TAPE_LIMIT
            and cuda_free_bytes(packed.device) >= 6 * tape_bytes
        )
    if tape_bytes > _SMALL_TAPE_LIMIT:
        return int(
            tape_bytes <= _PACKED_TAPE_LIMIT
            and packed.dtype in (torch.float64, torch.complex128)
            and cuda_free_bytes(packed.device) >= 64 * tape_bytes
        )
    if not _capture_fits(packed.device, tape_bytes):
        return 0
    # The DAG counts complex128 elements. Two verified FP64 slices fit
    # in the same logical tape before checking for a wider staged replay.
    return 2 if packed.dtype == torch.float64 and len(packed) % 2 == 0 else 1


def _shared_output_bytes(
    dag: DistributedTNContractionDAG, shared_inputs: frozenset[str]
) -> int:
    """Count only intermediates expanded from one row by the staged forward."""
    operations = {op.operation_id: op for op in dag.operations}
    shared = set(shared_inputs)
    for stage in _compile_validated_forward(dag).stages:
        for bucket in stage:
            # A single cut-dependent operand disables reuse for the whole bucket.
            group = [operations[key] for key in bucket.operation_ids]
            if all(key in shared for op in group for key in op.input_value_ids):
                shared.update(op.output_value_id for op in group)
    return sum(
        v.nbytes
        for v in dag.values
        if v.producer_id is not None and v.value_id in shared
    )


def _four_rows_fit(device: torch.device, row_bytes: int, shared_bytes: int) -> bool:
    """Budget shared forward storage and independent reverse temporaries."""
    combined = 4 * row_bytes
    return (
        combined - 3 * shared_bytes <= 64 * 1024**2
        and cuda_free_bytes(device) >= 32 * combined
    )


def _streaming_saves_work(total: int, saved: int) -> bool:
    """Use the same minimum saving for planning and streamed capture."""
    return total > 0 and 16 * saved >= total


def _reuse_streamed_tree(
    dag: DistributedTNContractionDAG, shared_inputs: frozenset[str], width: int
) -> bool:
    """Amortize the unrolled graph and boundary adjoints over enough saved work."""
    shared = set(shared_inputs)
    total = saved = 0
    for op in dag.operations:
        cost = op.estimated_cost + DEFAULT_WRITE_WEIGHT * op.intermediate_elements
        total += cost
        if shared.issuperset(op.input_value_ids):
            shared.add(op.output_value_id)
            saved += cost
    # Each group still evaluates one copy of every common subtree.
    return _streaming_saves_work(width * total, (width - 1) * saved)


def _capture_slice(
    dag: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    keys: tuple[str, ...],
    shapes: tuple[torch.Size, ...],
    packed: torch.Tensor,
    shared_inputs: frozenset[str],
) -> _Entry | None:
    device = packed.device
    # Query driver memory on a cache miss only. Replays reuse the pool.
    tape_bytes = sum(value.nbytes for value in dag.values)
    # Budget one live row before considering sequential reuse. Keep the
    # full row count on the entry so the width check remains stable.
    capture_rows = packed[:1] if tape_bytes > _PACKED_TAPE_LIMIT else packed
    # The large complex tape budget covers one live row, including
    # when a wider process group leaves exactly one slice on each rank.
    bounded_rows = (
        len(packed) in (1, 2, 4, 8, 16)
        and packed.numel() <= 262144
        and all(len(v.shape) <= 25 for v in dag.values)
    )
    width = _capture_width(capture_rows, tape_bytes, large_row=bounded_rows)
    batchable = all(len(value.shape) <= 24 for value in dag.values)
    if width == 2 and not batchable:
        width = 1
    if not width:
        return None
    dag.validate()
    # A small graph may widen to four rows below. Budget the largest
    # possible width before selecting a compatible reverse schedule.
    rows = (
        4
        if batchable and tape_bytes <= _SMALL_TAPE_LIMIT and len(packed) % 4 == 0
        else width
    )
    schedule = _compile_validated_reverse(dag, reverse, rows)
    snapshot = _Snapshot(
        keys,
        shapes,
        torch.Size(dag.values[-1].shape),
        schedule if schedule.kernel_launch_count < 2 * len(reverse.records) else None,
        shared_inputs,
    )
    if snapshot.schedule is None:
        width = 1
    elif (
        batchable
        and tape_bytes <= _SMALL_TAPE_LIMIT
        and len(packed) % 4 == 0
        and packed.dtype in (torch.float64, torch.complex128)
    ):
        # FP64 payloads come from complex128 DAGs. Only shared intermediate
        # outputs are expanded views. Inputs and reverse seeds remain distinct.
        divisor = 2 if packed.dtype == torch.float64 else 1
        row_bytes = tape_bytes // divisor
        shared = (
            _shared_output_bytes(dag, shared_inputs) // divisor
            if row_bytes > 16 * 1024**2 and shared_inputs
            else 0
        )
        if _four_rows_fit(device, row_bytes, shared):
            width = 4
    group_width = min(4, len(packed))
    stream_shared = (
        _PACKED_TAPE_LIMIT < tape_bytes <= _LARGE_ROW_LIMIT
        and bounded_rows
        and len(packed) > 1
        and bool(shared_inputs)
        and packed.dtype == torch.complex128
        and _reuse_streamed_tree(dag, shared_inputs, group_width)
    )
    if stream_shared:
        width = group_width
        capture_rows = packed
        if (
            len(dag.operations) >= 1024
            and not torch.are_deterministic_algorithms_enabled()
        ):
            fixed = shared_matrix_batches(
                plan_matrix_batches(dag, reverse), shared_inputs
            )
            snapshot = replace(snapshot, shared_batches=fixed)
    # A streamed group without enough shared work replays a single row
    # repeatedly. Batch independent products inside that row, keeping the
    # same per-matrix copy bound as a rank with one assignment.
    large_row = (
        bounded_rows
        and len(packed) <= 4
        and packed.dtype == torch.complex128
        and _PACKED_TAPE_LIMIT < tape_bytes <= _LARGE_ROW_LIMIT
    )
    if (
        width == 1
        and (large_row or (len(packed) in (1, 2) and tape_bytes <= _PACKED_TAPE_LIMIT))
        and len(dag.operations) >= 1024
        and packed.dtype in (torch.float64, torch.complex128)
        and snapshot.schedule is not None
        and not torch.are_deterministic_algorithms_enabled()
    ):
        batches = plan_matrix_batches(dag, reverse)
        if large_row:
            batches = split_large_matrix_batches(batches)
        snapshot = replace(snapshot, batches=batches)
    buffer = capture_rows[:width].clone()

    def execute() -> torch.Tensor:
        if stream_shared:
            return snapshot.execute_shared(dag, reverse, buffer)
        return snapshot.execute_rows(dag, reverse, buffer)

    warm = _warmup.for_device(device)
    # Avoid retaining scratch from one shape in the default allocator
    # when a subsequent grid needs the full driver memory budget.
    isolate = (
        device.type == "cuda"
        and tape_bytes > _SMALL_TAPE_LIMIT
        and cuda_can_isolate_warmup()
    )
    with (
        cuda_warmup_stream(warm),
        cuda_warmup_pool(device) if isolate else nullcontext(),
    ):
        execute()
        warm.synchronize()
    graph = capture_cuda_graph(device, (buffer,), execute, warmed=True)
    if graph is None:
        return None
    return _Entry(
        (dag.identity, reverse.identity, device),
        buffer,
        graph,
        snapshot,
        len(packed),
        torch.are_deterministic_algorithms_enabled(),
    )


def _replay_payload(
    packed: torch.Tensor,
    dag: DistributedTNContractionDAG | None,
    *,
    extended: bool = False,
) -> torch.Tensor:
    """Use FP64 only for finite real operands with the implicit unit seed.

    Leave complex64 alone to avoid lower-precision float32 matmul modes.
    Reserve one axis for staged pairs. Capture already forces a one-row
    graph when a rank-25 operand leaves no room for a slice axis.
    Only a single compact row in the extended sweep can use rank 26.
    A matching FP64 capture already checked the DAG ranks. In that case
    pass None and still check the current upload size and values.
    """
    rows = len(packed) if packed.ndim == 2 else 1
    axes = 26 if extended and rows == 1 else 25
    if (
        packed.dtype == torch.complex128
        and packed.numel() <= min(65536 * rows, 262144)
        and (dag is None or all(len(value.shape) <= axes for value in dag.values))
        and bool(torch.isfinite(packed.real).all() & (packed.imag == 0).all())
    ):
        return packed.real.contiguous()
    return packed


def _can_replay(
    dag: DistributedTNContractionDAG,
    inputs: Mapping[str, torch.Tensor],
) -> bool:
    return _replay_enabled(
        dag,
        next(iter(inputs.values())),
        inputs.values(),
        None,
    )


def _replay_enabled(
    dag: DistributedTNContractionDAG,
    first: torch.Tensor,
    tensors: Iterable[torch.Tensor],
    tape_bytes: int | None,
    *,
    staged: bool = False,
    extended: bool = False,
) -> bool:
    limit = _PREPARED_GRID_LIMIT if staged else _PACKED_REPLAY_LIMIT
    budget = _STAGED_REAL_TAPE_LIMIT if staged else _SINGLE_REAL_TAPE_LIMIT
    if extended and staged:
        limit, budget = _EIGHT_RANK_LIMIT, _EIGHT_RANK_TAPE_LIMIT
    device, dtype = first.device, first.dtype
    return not (
        device.type != "cuda"
        or dtype not in (torch.complex64, torch.complex128)
        or not 32 <= len(dag.operations) <= (1024 if tape_bytes is None else limit)
        or (sum(v.nbytes for v in dag.values) if tape_bytes is None else tape_bytes)
        > (_SMALL_TAPE_LIMIT if tape_bytes is None else budget)
        or torch.is_inference_mode_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or torch.are_deterministic_algorithms_enabled()
        or cuda_stream_is_capturing(device)
        or any(
            t.device != device or t.dtype != dtype or t.layout != torch.strided
            for t in tensors
        )
    )


def _run_packed(
    dag: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    keys: tuple[str, ...],
    shapes: tuple[torch.Size, ...],
    packed: torch.Tensor,
    shared_inputs: frozenset[str] = frozenset(),
) -> tuple[_Snapshot, list[torch.Tensor], bool, int] | None:
    """Share one layout check and one real-input decision across local rows."""
    device = packed.device
    with cuda_graph_device(device, "cannot nest TN slice replay"), torch.no_grad():
        entry = _last.get()
        if (
            entry is None
            or entry.three_m != _grid_three_m.get()
            or entry.key != (dag.identity, reverse.identity, device)
            or entry.buffer.dtype not in (packed.dtype, packed.real.dtype)
            or len(packed) % len(entry.buffer) != 0
            or entry.deterministic != torch.are_deterministic_algorithms_enabled()
            or (
                len(packed) > 2
                and len(packed) != entry.local_rows
                and entry.snapshot.batches
            )
            # A smaller rank group may now own four rows. Reconsider width
            # once, even when the old graph still divides the new workload.
            or (len(packed) % 4 == 0 and entry.local_rows % 4 != 0)
            or shared_inputs != entry.snapshot.shared_inputs
            or keys != entry.snapshot.keys
            or shapes != entry.snapshot.shapes
        ):
            entry = None
        # A complex graph handles either payload. Once a nonreal slice
        # appears, keep it to avoid recapturing on alternating slices.
        if entry is None or not entry.buffer.is_complex():
            packed = _replay_payload(packed, dag if entry is None else None)
        if entry is None or entry.buffer.dtype != packed.dtype:
            entry = None
            _last.set(None)
            entry = _capture_slice(dag, reverse, keys, shapes, packed, shared_inputs)
            if entry is None:
                return None
            entry = replace(entry, three_m=_grid_three_m.get())
            _last.set(entry)
        width = len(entry.buffer)
        results: list[torch.Tensor] = []
        for start in range(0, len(packed), width):
            rows = packed[start : start + width]
            batch = entry.graph.replay(upload=(entry.buffer, rows))
            results.extend(batch.unbind())
        return entry.snapshot, results, not packed.is_complex(), width


def _replay_slice(
    dag: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    inputs: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, DistributedTNReverseResult, bool] | None:
    """Cache only a bounded, static local contraction. Never capture collectives."""
    if not _can_replay(dag, inputs) or any(t.requires_grad for t in inputs.values()):
        return None
    packed = torch.cat([t.reshape(-1) for t in inputs.values()])
    replay = _run_packed(
        dag,
        reverse,
        tuple(inputs),
        tuple(t.shape for t in inputs.values()),
        packed.unsqueeze(0),
    )
    if replay is None:
        return None
    snapshot, results, real, _ = replay
    output, explicit = snapshot.unpack(reverse, results[0].to(packed.dtype))
    return output, explicit, real


def _pack_gate_run(gates: Sequence[torch.Tensor]) -> torch.Tensor:
    """Flatten a run of uncut gates with fewer differentiable views.

    Concatenating equal shapes along the first axis preserves gate order.
    Only group long differentiable runs where this also removes backward
    nodes. Keep scalars and short or fixed runs on the single-cat path.
    """
    pieces = []
    for _, group in groupby(gates, key=lambda t: t.shape):
        block = list(group)
        first = block[0]
        if len(block) >= 4 and first.ndim and first.requires_grad:
            pieces.append(torch.cat(block).reshape(-1))
        elif len(block) >= 4 and all(t is first for t in block):
            pieces.extend([first.reshape(-1)] * len(block))
        else:
            pieces.extend(t.reshape(-1) for t in block)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def _pack_expectation_slices(
    nodes: Sequence[TensorNetworkNode],
    assignments: Sequence[Sequence[tuple[int, int]]],
    ket_count: int,
) -> torch.Tensor:
    """Pack a fresh Pauli expectation built from a known ket and its conjugate.

    Only the builder's caller can establish this relationship. Equal values,
    names or storage do not imply that two gates share an autograd graph.
    For each untouched run, accumulate both cotangents on a flat block before
    splitting them back into gates. A cut on either side ends the run.
    """
    selections = [dict(record) for record in assignments]
    cuts = set(selections[0])
    ket: list[list[torch.Tensor]] = [[] for _ in selections]
    bra: list[list[torch.Tensor]] = [[] for _ in selections]
    shared: list[torch.Tensor] = []

    def flush() -> None:
        if shared:
            block = _pack_gate_run(shared)
            conjugate = block.conj_physical()
            for left, right in zip(ket, bra, strict=True):
                left.append(block)
                right.append(conjugate)
            shared.clear()

    for a, b in zip(nodes[:ket_count], nodes[ket_count : 2 * ket_count], strict=True):
        if cuts.isdisjoint(a.labels) and cuts.isdisjoint(b.labels):
            shared.append(a.tensor)
            continue
        flush()
        for left, right, selection in zip(ket, bra, selections, strict=True):
            x, y = _slice_nodes((a, b), selection)
            left.append(x.tensor.reshape(-1))
            right.append(y.tensor.reshape(-1))
    flush()
    rows = []
    for left, right, selection in zip(ket, bra, selections, strict=True):
        tail = _slice_nodes(nodes[2 * ket_count :], selection)
        rows.append(torch.cat([*left, *right, *(n.tensor.reshape(-1) for n in tail)]))
    return rows[0].unsqueeze(0) if len(rows) == 1 else torch.stack(rows)


def _pack_local_slices(
    nodes: Sequence[TensorNetworkNode],
    assignments: Sequence[Sequence[tuple[int, int]]],
) -> torch.Tensor:
    """Flatten each uncut run once while keeping the gate graph differentiable."""
    selections = [dict(row) for row in assignments]
    cuts = set(selections[0])
    rows: list[list[torch.Tensor]] = [[] for _ in selections]
    shared: list[torch.Tensor] = []
    conjugated = False

    def flush() -> None:
        if shared:
            block = torch.cat(shared)
            if conjugated:
                block = block.conj_physical()
            for row in rows:
                row.append(block)
            shared.clear()

    for node in nodes:
        if cuts.isdisjoint(node.labels):
            # Concatenating lazy conjugate views would materialize one
            # copy per gate. Conjugate a whole run after packing instead.
            tensor = node.tensor
            if tensor.is_conj() != conjugated:
                flush()
                conjugated = tensor.is_conj()
            shared.append((tensor.conj() if conjugated else tensor).reshape(-1))
            continue
        flush()
        for row, selection in zip(rows, selections, strict=True):
            selected = _slice_nodes((node,), selection)[0]
            row.append(selected.tensor.reshape(-1))
    flush()
    if len(rows) == 1:
        return torch.cat(rows[0]).unsqueeze(0)
    return torch.stack([torch.cat(row) for row in rows])


def _pullback_diagnostics(
    seeds_finite: torch.Tensor,
    gradients: Sequence[torch.Tensor | None],
) -> tuple[bool, int]:
    """Read the seed flag and small scalar gradient flags in one transfer."""
    active = [g for g in gradients if g is not None]
    device = seeds_finite.device
    # Grid training differentiates one angle vector. Read both flags in
    # one transfer while retaining the per-tensor diagnostic convention.
    if (
        len(active) == 1
        and active[0].device == device
        and active[0].layout == torch.strided
    ):
        flags = torch.stack((seeds_finite.reshape(()), torch.isfinite(active[0]).all()))
        seeds_ok, gradient_ok = flags.tolist()
        return bool(seeds_ok), int(not gradient_ok)
    if 0 < len(active) <= 1024 and all(
        g.ndim == 0
        and g.device == device
        and g.layout == torch.strided
        and g.dtype == active[0].dtype
        for g in active
    ):
        flags = torch.isfinite(torch.stack(active))
        checks = torch.cat((seeds_finite.view(1), flags)).tolist()
        return bool(checks[0]), checks[1:].count(False)
    return bool(seeds_finite), _count_nonfinite_tensors(active)


def _pack_scalar_gradients(
    value: torch.Tensor,
    parameters: Sequence[torch.Tensor],
    gradients: Sequence[torch.Tensor | None],
) -> torch.Tensor | None:
    """Stage a reduction vector while the queued gate pullback is running."""
    if not 0 < len(gradients) <= 16384 or value.numel() != 1:
        return None
    dtype, device = value.real.dtype, value.device
    if dtype not in (torch.float32, torch.float64):
        return None
    active = []
    zero = None
    for p, g in zip(parameters, gradients, strict=True):
        item = p if g is None else g
        if (
            item.ndim != 0
            or item.dtype != dtype
            or item.device != device
            or item.layout != torch.strided
        ):
            return None
        if g is None:
            if zero is None:
                zero = item.new_zeros(())
            g = zero
        active.append(g)
    return torch.stack(active)


def _packed_pullback(
    snapshot: _Snapshot,
    results: Sequence[torch.Tensor],
    packed: torch.Tensor,
    parameters: Sequence[torch.Tensor],
    *,
    gate_vjp: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[
    torch.Tensor, tuple[torch.Tensor | None, ...], int, int, torch.Tensor | None
]:
    """Consume one flat cotangent per replay without splitting every leaf."""
    width = snapshot.output_shape.numel()
    total = results[0][:width].view(snapshot.output_shape).to(packed.dtype)
    if len(results) == 1:
        seeds = results[0][width:].unsqueeze(0).to(packed.dtype)
    else:
        # The second Kahan add starts with zero compensation. Its
        # correction is only needed when a third value follows.
        if len(results) == 2:
            total = total + results[1][:width].view(snapshot.output_shape).to(
                packed.dtype
            )
        else:
            compensation = torch.zeros_like(total)
            for result in results[1:]:
                value = result[:width].view(snapshot.output_shape).to(packed.dtype)
                total, compensation = kahan_add(total, compensation, value)
        seeds = torch.stack([result[width:] for result in results]).to(packed.dtype)
    # Enqueue the gate VJP before reading the device flag. This keeps
    # replay and backward on the same stream without a host wait between.
    finite = torch.isfinite(seeds).all()
    gradients: tuple[torch.Tensor | None, ...]
    if gate_vjp is not None:
        (angles,) = parameters
        gradients = (gate_vjp(angles, seeds),)
    else:
        gradients = torch.autograd.grad(
            torch.vdot(seeds.flatten(), packed.flatten()).real,
            parameters,
            allow_unused=True,
            retain_graph=True,
        )
    vector = _pack_scalar_gradients(total, parameters, gradients)
    if vector is None:
        seeds_finite, bad_gradients = _pullback_diagnostics(finite, gradients)
    else:
        # Read both diagnostics together. Unused parameters have finite
        # zero slots in the vector and retain None in the public tuple.
        flags = torch.cat((finite.view(1), torch.isfinite(vector))).tolist()
        seeds_finite, bad_gradients = bool(flags[0]), flags[1:].count(False)
    nonfinite = 0
    if not seeds_finite:
        nonfinite = sum(
            int(not bool(torch.isfinite(g).all()))
            for row in seeds.unbind()
            for g in snapshot.inputs(row).values()
        )
    return total, gradients, nonfinite, bad_gradients, vector


def _shared_slice_inputs(
    nodes: Sequence[TensorNetworkNode],
    layout: _ReplayLayout,
    assignments: Sequence[Sequence[tuple[int, int]]],
) -> frozenset[str]:
    # A one-row graph has no slice axis on which to share inputs.
    # Streamed captures share only within each upload of up to four rows.
    shared: frozenset[str] = frozenset()
    grouped = (
        len(assignments) in (2, 4, 8, 16)
        and _PACKED_TAPE_LIMIT < layout.tape_bytes <= _LARGE_ROW_LIMIT
    )
    if len(assignments) > 1 and (layout.tape_bytes <= _PACKED_TAPE_LIMIT or grouped):
        # Both callers validate the label order. Rank ownership can
        # fix some sliced bonds for every row of this capture.
        cuts = {
            label
            for i, (label, value) in enumerate(assignments[0])
            if any(
                row[i][1] != (assignments[j - j % 4][i][1] if grouped else value)
                for j, row in enumerate(assignments)
            )
        }
        shared = frozenset(
            key
            for key, node in zip(layout.keys, nodes, strict=True)
            if cuts.isdisjoint(node.labels)
        )
    return shared


def _replay_local_slices(
    dag: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    nodes: Sequence[TensorNetworkNode],
    layout: _ReplayLayout,
    assignments: Sequence[Sequence[tuple[int, int]]],
    parameters: Sequence[torch.Tensor],
    *,
    ket_count: int = 0,
) -> (
    tuple[
        torch.Tensor,
        tuple[torch.Tensor | None, ...],
        int,
        int,
        bool,
        int,
        torch.Tensor | None,
    ]
    | None
):
    """Replay a bounded set of slices and seed a single gate pullback."""
    # The schedule matched the sliced labels, shapes and dtypes. Check
    # the device and storage layout of the fresh operands on every call.
    if (
        not torch.is_grad_enabled()
        or not parameters
        or (
            layout.tape_bytes > _PACKED_TAPE_LIMIT
            and nodes[0].tensor.dtype != torch.complex128
        )
        or not any(node.tensor.requires_grad for node in nodes)
        or not _replay_enabled(
            dag, nodes[0].tensor, (n.tensor for n in nodes), layout.tape_bytes
        )
        or any(
            tuple(k for k, _ in row) != tuple(k for k, _ in assignments[0])
            for row in assignments
        )
    ):
        return None
    packed = (
        _pack_expectation_slices(nodes, assignments, ket_count)
        if ket_count
        else _pack_local_slices(nodes, assignments)
    )
    shared = _shared_slice_inputs(nodes, layout, assignments)
    replay = _run_packed(
        dag, reverse, layout.keys, layout.shapes, packed.detach(), shared
    )
    if replay is None:
        return None
    snapshot, results, real, width = replay
    value, gradients, nonfinite, bad_gradients, vector = _packed_pullback(
        snapshot, results, packed, parameters
    )
    return value, gradients, nonfinite, bad_gradients, real, width, vector


def _replay_chunked_slices(
    dag: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    nodes: Sequence[TensorNetworkNode],
    layout: _ReplayLayout,
    assignments: Sequence[Sequence[tuple[int, int]]],
    parameters: Sequence[torch.Tensor],
    *,
    ket_count: int = 0,
) -> (
    tuple[
        torch.Tensor,
        tuple[torch.Tensor | None, ...],
        int,
        int,
        bool,
        int,
        torch.Tensor | None,
    ]
    | None
):
    """Reduce independent packed VJPs without retaining earlier leaf batches."""
    total = correction = None
    sums: list[torch.Tensor | None] = [None] * len(parameters)
    errors: list[torch.Tensor | None] = [None] * len(parameters)
    nonfinite = 0
    mode = None
    for offset in range(0, len(assignments), 16):
        chunk = _replay_local_slices(
            dag,
            reverse,
            nodes,
            layout,
            assignments[offset : offset + 16],
            parameters,
            ket_count=ket_count,
        )
        if chunk is None:
            return None
        value, gradients, bad, _, real, width, _ = chunk
        if mode is not None and mode != (real, width):
            # The caller reports one capture width for the entire rank.
            return None
        mode = (real, width)
        total, correction = kahan_add(total, correction, value)
        nonfinite += bad
        for i, gradient in enumerate(gradients):
            if gradient is not None:
                sums[i], errors[i] = kahan_add(sums[i], errors[i], gradient)
    if total is None or mode is None:
        return None
    vector = _pack_scalar_gradients(total, parameters, sums)
    bad_gradients = (
        _count_nonfinite_tensors([g for g in sums if g is not None])
        if vector is None
        else int((~torch.isfinite(vector)).sum().item())
    )
    return total, tuple(sums), nonfinite, bad_gradients, *mode, vector
