"""CUDA graph capture for fixed-topology noisy circuits with changing angles."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import CircuitIR

from .local import _local_density
from .replay import (
    _Entry,
    _freeze,
    _fuse_steps,
    _Rotation,
    _rotation_matrices,
    _validate_static,
)


@dataclass(frozen=True)
class _TrainingPlan:
    graph: torch.cuda.CUDAGraph
    owner: torch.cuda.Stream
    angles: torch.Tensor
    value: torch.Tensor
    gradient: torch.Tensor
    # Keep all external device allocations referenced by the graph alive.
    entries: tuple[_Entry, ...]
    objective: Callable[[torch.Tensor], torch.Tensor]

    def __call__(self, angles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            angles.shape != self.angles.shape
            or angles.device != self.angles.device
            or angles.dtype != torch.float32
        ):
            raise ValueError("expected a CUDA float32 vector matching the angle slots")
        if torch.cuda.current_stream(self.angles.device) != self.owner:
            raise RuntimeError("density training must run on its preparation stream")
        with torch.no_grad(), torch.cuda.device(self.angles.device):
            self.angles.copy_(angles)
            self.graph.replay()
            return self.value.clone(), self.gradient.clone()


def prepare_density_training(
    ir: CircuitIR,
    *,
    parameter_indices: Sequence[int],
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device | str = "cuda",
    fuse: bool = True,
) -> _TrainingPlan:
    """Capture first-order value and gradient for a static complex64 density IR.

    The callable accepts one CUDA float32 angle per selected RX, RY or RZ.
    Its two independent outputs are detached. The caller owns optimizer updates.
    The objective must return a real scalar, be safe for CUDA graph capture and
    use only the density and fixed inputs. It runs during warmup and capture.
    """
    target, slots, names = _validate_static(ir, device, 1, parameter_indices)
    if not slots:
        raise ValueError("density training requires at least one angle")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("density training requires autograd")
    with torch.cuda.device(target), torch.enable_grad():
        owner = torch.cuda.current_stream()
        target = owner.device
        entries = tuple(_freeze(ir, target, 1, slots))
        angles = torch.zeros(
            len(slots), device=target, dtype=torch.float32, requires_grad=True
        )
        dim = 1 << ir.n_wires

        def execute() -> tuple[torch.Tensor, torch.Tensor]:
            rotations = _rotation_matrices(angles[:, None], names)
            steps: list[_Entry] = []
            segment: list[_Entry] = []
            for entry in entries:
                if isinstance(entry, _Rotation):
                    segment.append((False, entry.wire, (rotations[entry.slot],)))
                elif isinstance(entry, tuple) and not entry[0]:
                    segment.append(entry)
                else:
                    # Keep the Kraus sum outside differentiable unitary fusion.
                    steps.extend(_fuse_steps(segment) if fuse else segment)
                    segment.clear()
                    steps.append(entry)
            steps.extend(_fuse_steps(segment) if fuse else segment)
            rho = torch.zeros((1, dim, dim), device=target, dtype=torch.complex64)
            rho[0, 0, 0].fill_(1)
            for step in steps:
                assert isinstance(step, tuple)
                channel, wires, matrices = step
                rho = _local_density(rho, matrices, wires, ir.n_wires, channel=channel)
            value = loss_fn(rho)
            if (
                value.ndim != 0
                or not value.is_floating_point()
                or value.device != target
            ):
                raise ValueError("density objective must return a real CUDA scalar")
            (gradient,) = torch.autograd.grad(value, angles)
            # Scalar views may otherwise retain the full final density.
            return value.detach().clone(), gradient.detach()

        stream = torch.cuda.Stream()
        stream.wait_stream(owner)
        with torch.cuda.stream(stream):
            execute()
        owner.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            value, gradient = execute()
        return _TrainingPlan(graph, owner, angles, value, gradient, entries, loss_fn)
