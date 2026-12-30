"""Capture ordered CUDA graph segments with caller-owned work between launches."""

from __future__ import annotations

from _thread import LockType
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Protocol

import torch

from .pytorch import (
    CUDAStream,
    create_cuda_graph,
    cuda_create_stream,
    cuda_current_stream,
    cuda_warmup_pool,
    cuda_warmup_stream,
)


class _Segment(Protocol):
    def replay(self) -> None: ...
    def capture_begin(self, *, pool: Any = None, capture_error_mode: str) -> None: ...
    def capture_end(self) -> None: ...
    def pool(self) -> Any: ...


@dataclass
class _GraphSegments:
    stream: CUDAStream
    buffer: torch.Tensor
    graphs: list[_Segment]
    boundaries: list[torch.Tensor]
    output: torch.Tensor
    _lock: LockType = field(default_factory=Lock)

    def replay(
        self, payload: torch.Tensor, exchange: Callable[[torch.Tensor], None]
    ) -> torch.Tensor:
        """Keep pool reuse, uploads and interleaved operations on one stream."""
        caller = cuda_current_stream(payload.device)
        with self._lock, cuda_warmup_stream(self.stream):
            payload.record_stream(self.stream)
            self.buffer.copy_(payload)
            for graph, boundary in zip(self.graphs[:-1], self.boundaries, strict=True):
                graph.replay()
                exchange(boundary)
            self.graphs[-1].replay()
            result = self.output.clone()
            caller.wait_stream(self.stream)
            result.record_stream(caller)
            return result


def _capture_segments(
    payload: torch.Tensor,
    execute: Callable[
        [torch.Tensor, Callable[[torch.Tensor], torch.Tensor]], torch.Tensor
    ],
    *,
    isolate_warmup: bool = False,
) -> _GraphSegments:
    """Keep communication and process-group lifetimes outside the cached graphs."""
    stream = cuda_create_stream(payload.device)
    graphs: list[_Segment] = []
    boundaries: list[torch.Tensor] = []
    recording = False

    def split(value: torch.Tensor) -> torch.Tensor:
        nonlocal recording
        # An in-place operation must never change a saved operand or a
        # sibling in the same contraction bucket.
        buffer = value.clone(memory_format=torch.contiguous_format)
        if recording:
            recording = False
            graphs[-1].capture_end()
            boundaries.append(buffer)
            graph = create_cuda_graph()
            graphs.append(graph)
            graph.capture_begin(
                pool=graphs[0].pool(), capture_error_mode="thread_local"
            )
            recording = True
        return buffer

    with cuda_warmup_stream(stream):
        payload.record_stream(stream)
        buffer = payload.clone()
        # The upload buffer and captured segments outlive the temporary pool.
        with cuda_warmup_pool(payload.device) if isolate_warmup else nullcontext():
            execute(buffer, split)
            stream.synchronize()
        graphs.append(create_cuda_graph())
        graphs[0].capture_begin(capture_error_mode="thread_local")
        recording = True
        try:
            output = execute(buffer, split)
        finally:
            if recording:
                graphs[-1].capture_end()
                recording = False
    return _GraphSegments(stream, buffer, graphs, boundaries, output)
