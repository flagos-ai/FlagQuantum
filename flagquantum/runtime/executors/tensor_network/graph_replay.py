"""Explicit CUDA graph replay for fixed tensor-network inference paths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from flagquantum.compute.local.pytorch import (
    CUDAGraphReplay,
    CUDAPlatformRuntime,
    capture_cuda_graph,
    cuda_graph_device,
    cuda_warmup_stream,
)
from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.stages import execute_pair_steps


@dataclass(frozen=True)
class _Layout:
    device: torch.device
    dtype: torch.dtype
    slots: tuple[tuple[str, tuple[int, ...], torch.Size], ...]

    @classmethod
    def from_nodes(cls, nodes: Sequence[TensorNetworkNode]) -> _Layout:
        if len(nodes) < 2:
            raise ValueError("graph replay requires at least two nodes")
        first = nodes[0].tensor
        if first.dtype not in (torch.complex64, torch.complex128):
            raise ValueError("graph replay requires complex64 or complex128 tensors")
        slots = []
        for node in nodes:
            tensor = node.tensor
            if tensor.requires_grad:
                raise ValueError("graph replay is inference-only")
            if (
                tensor.device != first.device
                or tensor.dtype != first.dtype
                or tensor.layout != torch.strided
                or tensor.ndim != len(node.labels)
                or not tensor.numel()
            ):
                raise ValueError(
                    "expected nonempty strided tensors with matching device and dtype and one label per axis"
                )
            slots.append((node.name, node.labels, tensor.shape))
        return cls(first.device, first.dtype, tuple(slots))

    def pack(self, nodes: Sequence[TensorNetworkNode]) -> torch.Tensor:
        if self != _Layout.from_nodes(nodes):
            raise ValueError("graph input layout differs from capture")
        return torch.cat([node.tensor.reshape(-1) for node in nodes])

    def bind(self, buffer: torch.Tensor) -> tuple[TensorNetworkNode, ...]:
        offset = 0
        nodes = []
        for name, labels, shape in self.slots:
            chunk = buffer.narrow(0, offset, shape.numel())
            nodes.append(TensorNetworkNode(chunk.view(shape), labels, name))
            offset += shape.numel()
        return tuple(nodes)


class PairGraph:
    """Own graph input storage and return an independent output on every replay."""

    def __init__(
        self, layout: _Layout, buffer: torch.Tensor, capture: CUDAGraphReplay
    ) -> None:
        self._layout = layout
        self._buffer = buffer
        self._capture = capture

    def pack(self, nodes: Sequence[TensorNetworkNode]) -> torch.Tensor:
        """Snapshot updated node values in the captured order."""
        return self._layout.pack(nodes)

    @torch.no_grad()
    def replay(self, packed: torch.Tensor) -> torch.Tensor:
        """Upload a flat snapshot from pack() and execute the captured path."""
        if (
            packed.requires_grad
            or packed.device != self._buffer.device
            or packed.dtype != self._buffer.dtype
            or packed.shape != self._buffer.shape
            or packed.layout != torch.strided
            or not packed.is_contiguous()
        ):
            raise ValueError("expected a matching packed inference tensor")
        with cuda_graph_device(
            self._buffer.device, "cannot replay inside CUDA capture"
        ):
            return self._capture.replay(upload=(self._buffer, packed))

    def run(self, nodes: Sequence[TensorNetworkNode]) -> torch.Tensor:
        """Validate, pack and replay fresh inputs."""
        return self.replay(self.pack(nodes))


def capture_pair_steps(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    steps: Sequence[PairContractionStep],
) -> PairGraph:
    """Warm and capture a path once. Use ordinary execution for autograd."""
    layout = _Layout.from_nodes(nodes)
    if layout.device.type != "cuda":
        raise ValueError("pair graph capture requires CUDA")
    if len(steps) != len(nodes) - 1:
        raise ValueError("expected one pair per contraction")
    with (
        cuda_graph_device(layout.device, "cannot prepare inside CUDA capture"),
        torch.no_grad(),
        torch.inference_mode(False),
    ):
        buffer = layout.pack(nodes)
        fixed = layout.bind(buffer)

        def execute() -> torch.Tensor:
            return execute_pair_steps(fixed, output_labels, steps).contiguous()

        warm = CUDAPlatformRuntime().stream(layout.device)
        with cuda_warmup_stream(warm):
            execute()
        warm.synchronize()
        capture = capture_cuda_graph(layout.device, (buffer,), execute, warmed=True)
        if capture is None:
            raise RuntimeError("CUDA graph capture declined this contraction path")
        return PairGraph(layout, buffer, capture)
