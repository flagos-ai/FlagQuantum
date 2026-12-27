"""Explicit CUDA graph replay for fixed tensor-network paths."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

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
    def from_nodes(
        cls, nodes: Sequence[TensorNetworkNode], *, training: bool = False
    ) -> _Layout:
        if len(nodes) < 2:
            raise ValueError("graph replay requires at least two nodes")
        first = nodes[0].tensor
        if first.dtype not in (torch.complex64, torch.complex128):
            raise ValueError("graph replay requires complex64 or complex128 tensors")
        slots = []
        for node in nodes:
            tensor = node.tensor
            if tensor.requires_grad and not training:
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

    def pack(
        self, nodes: Sequence[TensorNetworkNode], *, training: bool = False
    ) -> torch.Tensor:
        if self != _Layout.from_nodes(nodes, training=training):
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
    """Warm and capture a path once. For inference only."""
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

        return PairGraph(layout, buffer, _capture(buffer, execute))


def _capture(
    buffer: torch.Tensor, execute: Callable[[], torch.Tensor]
) -> CUDAGraphReplay:
    device = buffer.device
    warm = CUDAPlatformRuntime().stream(device)
    with cuda_warmup_stream(warm):
        execute()
    warm.synchronize()
    capture = capture_cuda_graph(device, (buffer,), execute, warmed=True)
    if capture is None:
        raise RuntimeError("CUDA graph capture declined this contraction path")
    return capture


def _pair_vjp(
    layout: _Layout,
    buffer: torch.Tensor,
    shape: torch.Size,
    output_labels: Sequence[int],
    steps: Sequence[PairContractionStep],
) -> torch.Tensor:
    # Recompute from the saved snapshot. No activations alias a subsequent replay.
    nodes = tuple(
        replace(n, tensor=n.tensor.detach().requires_grad_())
        for n in layout.bind(buffer)
    )
    seed = buffer[-shape.numel() :].view(shape)
    output = execute_pair_steps(nodes, output_labels, steps)
    grads = torch.autograd.grad(
        output, tuple(n.tensor for n in nodes), grad_outputs=seed
    )
    return torch.cat([g.reshape(-1) for g in grads])


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, packed: torch.Tensor, handle: TrainingPairGraph
    ) -> torch.Tensor:
        ctx.save_for_backward(packed)
        ctx.handle = handle
        return handle._forward.replay(packed.detach())

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        if torch.is_grad_enabled():
            raise RuntimeError("training replay supports first-order gradients only")
        (packed,) = ctx.saved_tensors
        handle: TrainingPairGraph = ctx.handle
        payload = torch.cat((packed, grad.reshape(-1)))
        with cuda_graph_device(payload.device, "cannot replay inside CUDA capture"):
            return handle._reverse.replay(upload=(handle._buffer, payload)), None


@dataclass(frozen=True)
class TrainingPairGraph:
    """First-order execution with one independent snapshot per pending backward."""

    _layout: _Layout
    _forward: PairGraph
    _buffer: torch.Tensor
    _reverse: CUDAGraphReplay

    def run(self, nodes: Sequence[TensorNetworkNode]) -> torch.Tensor:
        """Keep packing in eager autograd to propagate shared parameter gradients."""
        return self._run_packed(self._layout.pack(nodes, training=True))

    def _run_packed(self, packed: torch.Tensor) -> torch.Tensor:
        """Replay a snapshot already in this graph's captured slot order."""
        apply = cast(
            Callable[[torch.Tensor, TrainingPairGraph], torch.Tensor], _Replay.apply
        )
        return apply(packed, self)


def capture_training_pair_steps(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    steps: Sequence[PairContractionStep],
) -> TrainingPairGraph:
    """Capture fixed forward and recomputed vector-Jacobian product graphs."""
    layout = _Layout.from_nodes(nodes, training=True)
    detached = tuple(replace(n, tensor=n.tensor.detach()) for n in nodes)
    forward = capture_pair_steps(detached, output_labels, steps)
    with (
        cuda_graph_device(layout.device, "cannot prepare inside CUDA capture"),
        torch.inference_mode(False),
        torch.enable_grad(),
    ):
        output = forward._capture.output
        buffer = torch.cat((layout.pack(detached), output.new_zeros(output.numel())))

        def execute() -> torch.Tensor:
            return _pair_vjp(layout, buffer, output.shape, output_labels, steps)

        reverse = _capture(buffer, execute)
        return TrainingPairGraph(layout, forward, buffer, reverse)
