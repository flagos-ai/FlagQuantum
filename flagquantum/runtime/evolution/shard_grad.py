"""First-order distributed adjoints for the density hierarchy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from flagquantum.simulation.dynamics.dqme.evolution import Problem
from flagquantum.simulation.dynamics.dqme.generator import Operator
from flagquantum.simulation.dynamics.dqme.shard import Partition

from ..distributed.context import TorchDistributedContext


def _scope(ctx: Any) -> TorchDistributedContext:
    c: TorchDistributedContext = ctx.scope
    # CUDA autograd may run on a worker without the caller's contextvars.
    # Use the process group retained by forward, never a new default group.
    if (
        not dist.is_initialized()
        or c.process_group is None
        or dist.get_rank(c.process_group) != c.rank
    ):
        raise RuntimeError("run backward inside the original fq.distributed scope")
    return c


def _sum(gradient: torch.Tensor, group: Any) -> torch.Tensor:
    grad = (
        gradient.resolve_conj()
        .resolve_neg()
        .clone(memory_format=torch.contiguous_format)
    )
    dist.all_reduce(torch.view_as_real(grad), group=group)
    return grad


class _Replicated(torch.autograd.Function):
    """Sum contributions from disjoint local equations exactly once."""

    @staticmethod
    def forward(
        ctx: Any, c: TorchDistributedContext, inputs: torch.Tensor
    ) -> torch.Tensor:
        ctx.scope = c
        return inputs

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[None, torch.Tensor]:
        return None, _sum(gradient, _scope(ctx).process_group)


class _Receive(torch.autograd.Function):
    """Transpose a completed sparse exchange, swapping its split sizes."""

    @staticmethod
    def forward(
        ctx: Any,
        c: TorchDistributedContext,
        part: Partition,
        sent: torch.Tensor,
        received: torch.Tensor,
    ) -> torch.Tensor:
        ctx.scope = c
        ctx.part = part
        return received

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[None, None, torch.Tensor, None]:
        c = _scope(ctx)
        part: Partition = ctx.part
        output = gradient.new_empty(sum(part.outgoing), *gradient.shape[1:])
        dist.all_to_all_single(
            torch.view_as_real(output),
            torch.view_as_real(gradient.resolve_conj().resolve_neg().contiguous()),
            list(part.outgoing),
            list(part.incoming),
            group=c.process_group,
        )
        # The forward index_select accumulates repeated sends in its backward.
        return None, None, output, None


class _Readout(torch.autograd.Function):
    """A replicated physical loss seeds only the owner of the vacuum row."""

    @staticmethod
    def forward(
        ctx: Any, c: TorchDistributedContext, trajectory: torch.Tensor
    ) -> torch.Tensor:
        ctx.scope = c
        group = c.process_group
        src = 0 if group is None else dist.get_global_rank(group, 0)
        output = trajectory.clone()
        dist.broadcast(torch.view_as_real(output), src=src, group=group)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[None, torch.Tensor]:
        c = _scope(ctx)
        # Only the vacuum owner consumes the loss seed. Reducing to that
        # rank avoids broadcasting the result of an all-reduce to every peer.
        total = (
            gradient.resolve_conj()
            .resolve_neg()
            .clone(memory_format=torch.contiguous_format)
        )
        group = c.process_group
        owner = dist.get_global_rank(group, 0) if group is not None else 0
        dist.reduce(torch.view_as_real(total), dst=owner, group=group)
        return None, total.div_(c.world_size) if c.rank == 0 else total.zero_()


def bind_inputs(p: Problem, c: TorchDistributedContext) -> Problem:
    """Pack small physical inputs so every rank uses the same reduction order."""
    # Keep the state connected on every rank for reverse halo exchanges.
    # Packing fixed operators would give them artificial gradients whenever
    # a bath parameter is trainable, retaining products at every RK stage.
    operators = (p.hamiltonian, *p.couplings)
    inputs = (
        p.initial,
        *(v for v in (*p.coefficients, *p.collapse) if v.requires_grad),
        *(v for v in operators if isinstance(v, torch.Tensor) and v.requires_grad),
    )
    packed = torch.cat([v.reshape(-1) for v in inputs])
    # Older PyTorch releases do not annotate Function.apply.
    replicate: Callable[[TorchDistributedContext, torch.Tensor], torch.Tensor] = (
        _Replicated.apply
    )
    shared = replicate(c, packed)
    pieces = iter(
        chunk.view_as(v)
        for chunk, v in zip(
            torch.split(shared, [v.numel() for v in inputs]), inputs, strict=True
        )
    )

    def tensor(v: torch.Tensor) -> torch.Tensor:
        return next(pieces) if v.requires_grad else v

    def restore(op: Operator) -> Operator:
        return tensor(op) if isinstance(op, torch.Tensor) else op

    eta, right, gamma = p.coefficients

    return replace(
        p,
        initial=next(pieces),
        coefficients=(tensor(eta), tensor(right), tensor(gamma)),
        collapse=tuple(tensor(v) for v in p.collapse),
        hamiltonian=restore(p.hamiltonian),
        couplings=tuple(restore(op) for op in p.couplings),
    )


def receive(
    c: TorchDistributedContext,
    part: Partition,
    sent: torch.Tensor,
    received: torch.Tensor,
) -> torch.Tensor:
    exchange: Callable[
        [TorchDistributedContext, Partition, torch.Tensor, torch.Tensor], torch.Tensor
    ] = _Receive.apply
    return exchange(c, part, sent, received)


def readout(c: TorchDistributedContext, trajectory: torch.Tensor) -> torch.Tensor:
    collect: Callable[[TorchDistributedContext, torch.Tensor], torch.Tensor] = (
        _Readout.apply
    )
    return collect(c, trajectory)
