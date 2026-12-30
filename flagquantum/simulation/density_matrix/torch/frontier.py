"""Exact conditional density matrices with early computational-basis readout."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
from torch.autograd.function import once_differentiable

from .packed_grad import _Step
from .replay import _rotation_matrices


# Each event applies one channel or reads a qubit (negative event -qubit-1).
class _Plan(NamedTuple):
    events: tuple[int, ...]
    order: tuple[int, ...]
    batches: int


def _plan(steps: tuple[_Step, ...], n: int, world: int) -> _Plan | None:
    """Compare natural, reverse and greedy readout orders under a per-batch budget."""
    if not 1 <= n <= 24 or world not in (1, 4, 8):
        return None
    if len(steps) > 256:
        return None
    # Bit sets describe each qubit's causal predecessors and their support.
    gates = [0] * n
    support = [1 << i for i in range(n)]
    masks = []
    for i, (wires, _, _) in enumerate(steps):
        mask = sum(1 << q for q in wires)
        masks.append(mask)
        deps = 1 << i
        for q in wires:
            mask |= support[q]
            deps |= gates[q]
        for q in wires:
            support[q], gates[q] = mask, deps

    remaining = list(range(n))
    greedy = []
    live = seen = finished = 0
    while remaining:
        q = min(
            remaining,
            key=lambda w: (
                ((support[w] | live) & ~finished).bit_count(),
                (gates[w] & ~seen).bit_count(),
            ),
        )
        greedy.append(q)
        remaining.remove(q)
        finished |= 1 << q
        seen |= gates[q]
        live = (live | support[q]) & ~finished

    # Larger outputs require a separate, still bounded workspace. Never
    # fall through to full density storage for a 19-24 qubit program.
    scale = 8 if n > 18 else 1
    best = None
    best_cost = None
    for order in dict.fromkeys(
        (tuple(range(n)), tuple(reversed(range(n))), tuple(greedy))
    ):
        events = []
        live = seen = 0
        costs = []
        for q in order:
            pending = gates[q] & ~seen
            seen |= pending
            sizes = []
            while pending:
                bit = pending & -pending
                pending ^= bit
                i = bit.bit_length() - 1
                events.append(i)
                live |= masks[i]
                sizes.append(4 ** live.bit_count())
            sizes.append(4 ** (live | (1 << q)).bit_count())
            live &= ~(1 << q)
            events.append(-q - 1)
            costs.append((max(sizes), sum(sizes)))
        for batches in (1, 2, 4, 8, 16, 32, 64):
            if batches > 8 * scale:
                break
            if batches * world > 1 << n:
                break
            factors = [max(1, (1 << j) // (world * batches)) for j in range(n)]
            peak = max(f * c[0] for f, c in zip(factors, costs, strict=True))
            total = sum(f * c[1] for f, c in zip(factors, costs, strict=True))
            if peak > scale * (1 << 22) or total > scale * (1 << 24):
                continue
            score = (batches, total, peak)
            if best_cost is None or score < best_cost:
                best = _Plan(tuple(events), order, batches)
                best_cost = score
            break
    return best


def _restore(values: torch.Tensor, plan: _Plan) -> torch.Tensor:
    """Undo the readout permutation, including the rank and batch prefix bits."""
    n = len(plan.order)
    return (
        values.view((2,) * n)
        .permute(tuple(plan.order.index(i) for i in range(n)))
        .reshape(-1)
    )


def _channel(ops: torch.Tensor) -> torch.Tensor:
    """Return the Kraus sum in interleaved (row, column) qubit order."""
    transfer = torch.einsum("kai,kbj->abij", ops, ops.conj())
    if ops.shape[-1] == 2:
        return transfer.reshape(4, 4)
    return transfer.reshape((2,) * 8).permute(0, 2, 1, 3, 4, 6, 5, 7).reshape(16, 16)


def _probabilities(
    angles: torch.Tensor,
    steps: tuple[_Step, ...],
    names: tuple[str, ...],
    plan: _Plan,
    rank: int,
    world: int,
) -> torch.Tensor:
    rotations = _rotation_matrices(angles[:, None], names)
    split = world.bit_length() - 1
    # Build constants on device so a CUDA graph has no host copy dependencies.
    dtype = torch.complex128 if angles.dtype == torch.float64 else torch.complex64
    zero = torch.zeros(4, device=angles.device, dtype=dtype)
    zero[0].fill_(1)
    diagonal = torch.arange(0, 4, 3, device=angles.device)
    # Axis 0 batches the retained classical results in qubit order.
    rho = zero[:1]
    active: list[int] = []
    read = 0
    for event in plan.events:
        if event < 0:
            q = -event - 1
            if q not in active:
                rho = rho.unsqueeze(-1) * zero
                active.append(q)
            axis = active.index(q) + 1
            active.remove(q)
            if read < split:
                bit = (rank >> (split - read - 1)) & 1
                rho = rho.select(axis, 3 * bit)
            else:
                rho = rho.index_select(axis, diagonal).movedim(axis, 1).flatten(0, 1)
            read += 1
            continue
        wires, ops, slot = steps[event]
        for q in wires:
            if q not in active:
                rho = rho.unsqueeze(-1) * zero
                active.append(q)
        axes = [active.index(q) + 1 for q in wires]
        other = [q for q in active if q not in wires]
        rho = rho.movedim(axes, list(range(-len(wires), 0)))
        shape = rho.shape
        matrix = _channel(ops if slot is None else rotations[slot])
        rho = (rho.reshape(-1, matrix.shape[1]) @ matrix.T).reshape(shape)
        active = other + list(wires)
    return rho.real.contiguous()


class _FrontierProbabilities(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        angles: torch.Tensor,
        steps: tuple[_Step, ...],
        names: tuple[str, ...],
        plan: _Plan,
    ) -> torch.Tensor:
        import torch.distributed as dist

        world = dist.get_world_size()
        rank = dist.get_rank()
        ctx.program = steps, names, plan, rank, world
        ctx.save_for_backward(angles)
        local = torch.cat(
            [
                _probabilities(
                    angles,
                    steps,
                    names,
                    plan,
                    rank * plan.batches + i,
                    world * plan.batches,
                )
                for i in range(plan.batches)
            ]
        )
        if world == 1:
            return local
        result = local.new_empty(local.numel() * world)
        dist.all_gather_into_tensor(result, local)
        return result

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, upstream: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        import torch.distributed as dist

        (angles,) = ctx.saved_tensors
        steps, names, plan, rank, world = ctx.program
        grad = torch.zeros_like(angles)
        with torch.enable_grad():
            theta = angles.detach().requires_grad_()
            for i, weight in enumerate(upstream.chunk(world)[rank].chunk(plan.batches)):
                p = _probabilities(
                    theta,
                    steps,
                    names,
                    plan,
                    rank * plan.batches + i,
                    world * plan.batches,
                )
                (partial,) = torch.autograd.grad(p, theta, weight)
                grad.add_(partial)
        if world > 1:
            dist.all_reduce(grad)
        return grad, None, None, None
