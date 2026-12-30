"""Capture local spatial intervals and exchange their transfer matrices."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local.graph_segments import _capture_segments, _GraphSegments
from flagquantum.compute.local.pytorch import (
    CUDAEvent,
    cuda_can_isolate_warmup,
    cuda_current_stream_handle,
    cuda_free_bytes,
    cuda_graph_device,
    cuda_stream_is_capturing,
    cuda_timing_event,
    record_cuda_event,
)
from flagquantum.simulation.tensor_network.chain_transfer import (
    ChainTransfer,
    transfer_pullback,
)

from .sliced_reverse import SlicedTNExplicitReverseResult
from .staged_replay import _agree
from .training_cone import TrainingCone, _GridAngles, _GridLayout


@dataclass(frozen=True)
class _Interval:
    grid: _GridLayout
    rank: int
    world: int
    local_world_size: int
    stream: int
    identity: str
    # Replay uses device pointers to the constant bit tables and angle
    # offsets. Their lifetime must include every launch of both graphs.
    transfer: ChainTransfer
    graphs: _GraphSegments


_cached: ContextVar[_Interval | None] = ContextVar("tn_chain_interval", default=None)


@dataclass
class ChainReplay:
    interval: _Interval
    group: Any
    start: CUDAEvent
    end: CUDAEvent

    def exchange(self, boundary: torch.Tensor) -> None:
        record_cuda_event(self.start, self.interval.graphs.stream)
        # Keep the send buffer disjoint from the all-gather output.
        local = boundary[self.interval.rank].clone()
        gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        gather(boundary.view(-1), local.view(-1), group=self.group)
        record_cuda_event(self.end, self.interval.graphs.stream)

    def seconds(self) -> float:
        elapsed: Callable[[CUDAEvent], float] = self.start.elapsed_time
        return elapsed(self.end) / 1000.0

    def run(self, angles: torch.Tensor) -> SlicedTNExplicitReverseResult:
        part = self.interval
        output = part.graphs.replay(angles.detach(), self.exchange)
        grad = output[1:]
        bad = int((~torch.isfinite(grad)).sum().item())
        pairs = part.transfer.width // 2
        # Count logical pair transfers, the binary merges between pairs,
        # and the global products. Backward visits the local prefix only
        # through its matrix and the subsequent products.
        return SlicedTNExplicitReverseResult(
            value=output[:1],
            parameter_gradients=(grad,),
            slice_count=1,
            forward_operation_count=2 * pairs - 1 + part.world - 1,
            reverse_operation_count=2 * pairs - 1 + part.world - max(part.rank, 1),
            nonfinite_cotangent_count=0,
            nonfinite_parameter_gradient_count=bad,
            saved_tape_bytes=0,
            rematerialized_operation_count=0,
            peak_slice_tensor_bytes=max(
                (
                    4 * pairs * self.payload_bytes
                    if part.world == 2 and part.transfer.depth > 10
                    else part.transfer.transfer_count * part.transfer.matrix_bytes
                ),
                part.world * self.payload_bytes,
            ),
            cuda_graph_replays=2,
            packed_gate_pullbacks=1,
            execution_semantics="open_chain_transfer",
        )

    @property
    def payload_bytes(self) -> int:
        return self.interval.graphs.boundaries[0][0].nbytes


def prepare_chain(
    cone: TrainingCone,
    batch: _GridAngles | None,
    rank: int,
    world: int,
    group: Any,
    *,
    local_world_size: int,
) -> ChainReplay | None:
    device = cone.device
    if (
        batch is None
        or not torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.are_deterministic_algorithms_enabled()
        or cuda_stream_is_capturing(device)
        or cuda_free_bytes(device) < 2**30
    ):
        _agree("", device, world, group)
        return None
    stream = cuda_current_stream_handle(device)
    item = _cached.get()
    if (
        item is None
        or item.grid is not batch.grid
        or item.rank != rank
        or item.world != world
        or item.local_world_size != local_world_size
        or item.stream != stream
        or item.graphs.buffer.device != device
    ):
        width = cone.program.n_wires // world
        transfer = ChainTransfer.build(
            cone.program,
            batch.grid.order,
            batch.grid.z,
            rank * width,
            (rank + 1) * width,
            device,
        )
        if transfer is None:
            _agree("", device, world, group)
            return None
        token = sha256(
            repr(
                (
                    "chain-vectors-v1" if world == 2 else "chain-transfer-v1",
                    batch.grid.key,
                    batch.grid.order,
                    batch.grid.z,
                    world,
                    local_world_size,
                )
            ).encode()
        ).hexdigest()
        if not _agree(token, device, world, group):
            return None

        def execute(
            buffer: torch.Tensor, split: Callable[[torch.Tensor], torch.Tensor]
        ) -> torch.Tensor:
            angles = buffer.detach().requires_grad_()
            local = transfer.boundary(angles, vector=world == 2)
            blocks = local.real.new_zeros((world, *local.shape, 2))
            blocks[rank].copy_(torch.view_as_real(local.detach()))
            peers = torch.view_as_complex(split(blocks))
            return transfer_pullback(angles, local, peers, rank)

        # Release the previous interval and its private pool before
        # allocating the new graph. Do not flush caller-owned caches.
        _cached.set(None)
        item = None
        with cuda_graph_device(device, "cannot nest chain replay"):
            graphs = _capture_segments(
                batch.indices.new_zeros(len(batch.ordered), dtype=torch.float64),
                execute,
                isolate_warmup=cuda_can_isolate_warmup(),
            )
        item = _Interval(
            batch.grid, rank, world, local_world_size, stream, token, transfer, graphs
        )
        _cached.set(item)
    elif not _agree(item.identity, device, world, group):
        return None
    return ChainReplay(item, group, cuda_timing_event(), cuda_timing_event())
