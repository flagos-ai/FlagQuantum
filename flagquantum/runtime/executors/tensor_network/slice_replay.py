"""Replay one local forward and its explicit pullback with fresh gate values."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from flagquantum.compute.local.pytorch import (
    CUDAGraphReplay,
    CUDAPlatformRuntime,
    capture_cuda_graph,
    cuda_free_bytes,
    cuda_graph_device,
    cuda_stream_is_capturing,
    cuda_warmup_stream,
)

from .compiled_execution import (
    CompiledTNReverseSchedule,
    _compile_validated_reverse,
    _propagate_compiled_cotangents,
    execute_compiled_tn_forward_with_tape,
)
from .distributed_dag import DistributedTNContractionDAG
from .reverse_dag import (
    DistributedTNReverseDAG,
    DistributedTNReverseResult,
    _propagate_cotangents,
)


@dataclass(frozen=True)
class _Snapshot:
    """The output and every leaf cotangent share a single replay clone."""

    keys: tuple[str, ...]
    shapes: tuple[torch.Size, ...]
    output_shape: torch.Size
    schedule: CompiledTNReverseSchedule | None = None

    def _execution_order(self, reverse: DistributedTNReverseDAG) -> tuple[str, ...]:
        if self.schedule is None:
            return tuple(record.reverse_id for record in reverse.records)
        return tuple(
            op
            for stage in self.schedule.stages
            for bucket in stage
            for op in bucket.reverse_ids
        )

    def inputs(self, packed: torch.Tensor) -> dict[str, torch.Tensor]:
        chunks = packed.split_with_sizes([shape.numel() for shape in self.shapes])
        return {
            key: part.view(shape)
            for key, part, shape in zip(self.keys, chunks, self.shapes, strict=True)
        }

    def execute(
        self,
        dag: DistributedTNContractionDAG,
        reverse: DistributedTNReverseDAG,
        packed: torch.Tensor,
    ) -> torch.Tensor:
        tape = execute_compiled_tn_forward_with_tape(dag, self.inputs(packed))
        output = tape[dag.output_value_id]
        if self.schedule is None:
            gradients, executed, accumulated = _propagate_cotangents(
                dag, reverse, tape, torch.ones_like(output)
            )
        else:
            gradients, executed, accumulated = _propagate_compiled_cotangents(
                dag, reverse, tape, schedule=self.schedule
            )
        if (
            accumulated
            or len(executed) != len(reverse.records)
            or tuple(executed) != self._execution_order(reverse)
            or output.shape != self.output_shape
        ):
            raise RuntimeError("slice replay requires a complete pair contraction tree")
        return torch.cat(
            [output.reshape(-1), *(gradients[key].reshape(-1) for key in self.keys)]
        )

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


_last: ContextVar[_Entry | None] = ContextVar("tn_local_slice_graph", default=None)


def _capture_fits(device: torch.device, tape_bytes: int) -> bool:
    """Allow larger local tapes only with ample space for graph temporaries."""
    return tape_bytes <= 32 * 1024**2 or (
        tape_bytes <= 64 * 1024**2 and cuda_free_bytes(device) >= 32 * tape_bytes
    )


def _capture_slice(
    dag: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    inputs: Mapping[str, torch.Tensor],
    packed: torch.Tensor,
) -> _Entry | None:
    device = packed.device
    # Query driver memory on a cache miss only. Replays reuse the pool.
    if not _capture_fits(device, sum(value.nbytes for value in dag.values)):
        return None
    schedule = _compile_validated_reverse(dag, reverse)
    snapshot = _Snapshot(
        tuple(inputs),
        tuple(t.shape for t in inputs.values()),
        torch.Size(dag.values[-1].shape),
        schedule if schedule.kernel_launch_count < 2 * len(reverse.records) else None,
    )
    buffer = packed.clone()

    def execute() -> torch.Tensor:
        return snapshot.execute(dag, reverse, buffer)

    warm = CUDAPlatformRuntime().stream(device)
    with cuda_warmup_stream(warm):
        execute()
    warm.synchronize()
    graph = capture_cuda_graph(device, (buffer,), execute, warmed=True)
    if graph is None:
        return None
    return _Entry((dag.identity, reverse.identity, device), buffer, graph, snapshot)


def _replay_payload(
    packed: torch.Tensor, dag: DistributedTNContractionDAG
) -> torch.Tensor:
    """Use FP64 only for finite real operands with the implicit unit seed.

    Leave complex64 alone to avoid lower-precision float32 matmul modes.
    Reserve one axis for staged pairs within the native einsum rank limit.
    """
    if (
        packed.dtype == torch.complex128
        and packed.numel() <= 65536
        and all(len(value.shape) <= 24 for value in dag.values)
        and bool(torch.isfinite(packed.real).all() & (packed.imag == 0).all())
    ):
        return packed.real.contiguous()
    return packed


def _replay_slice(
    dag: DistributedTNContractionDAG,
    reverse: DistributedTNReverseDAG,
    inputs: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, DistributedTNReverseResult, bool] | None:
    """Cache only a bounded, static local contraction. Never capture collectives."""
    first = next(iter(inputs.values()))
    device = first.device
    if (
        device.type != "cuda"
        or first.dtype not in (torch.complex64, torch.complex128)
        or not 32 <= len(dag.operations) <= 1024
        or sum(value.nbytes for value in dag.values) > 64 * 1024**2
        or torch.is_inference_mode_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or torch.are_deterministic_algorithms_enabled()
        or cuda_stream_is_capturing(device)
        or any(
            t.device != device
            or t.dtype != first.dtype
            or t.layout != torch.strided
            or t.requires_grad
            for t in inputs.values()
        )
    ):
        return None
    with cuda_graph_device(device, "cannot nest TN slice replay"), torch.no_grad():
        packed = torch.cat([t.reshape(-1) for t in inputs.values()])
        entry = _last.get()
        if (
            entry is None
            or entry.key != (dag.identity, reverse.identity, device)
            or entry.buffer.dtype not in (packed.dtype, packed.real.dtype)
            or tuple(inputs) != entry.snapshot.keys
            or tuple(t.shape for t in inputs.values()) != entry.snapshot.shapes
        ):
            entry = None
        # A complex graph handles either payload. Once a nonreal slice
        # appears, keep it to avoid recapturing on alternating slices.
        if entry is None or not entry.buffer.is_complex():
            packed = _replay_payload(packed, dag)
        if entry is None or entry.buffer.dtype != packed.dtype:
            entry = None
            _last.set(None)
            entry = _capture_slice(dag, reverse, inputs, packed)
            if entry is None:
                return None
            _last.set(entry)
        result = entry.graph.replay(upload=(entry.buffer, packed))
        output, explicit = entry.snapshot.unpack(reverse, result.to(first.dtype))
        return output, explicit, not packed.is_complex()
