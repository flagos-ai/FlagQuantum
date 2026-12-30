"""First-order collective reverse mode for the sharded Pauli representation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
from torch.autograd.function import once_differentiable

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.simulation.density_matrix.dispatch import _packed_density_launcher

from .frontier import _FrontierProbabilities, _plan, _restore
from .packed_grad import _inner, _Step
from .replay import _freeze, _Rotation, _rotation_matrices, _validate_static
from .sharded import _TILE, _available_memory, _exchange, _map_for, _pauli, _zero_state


def _checkpoint_budget(available: int, width: int, size: int, limit: int) -> int:
    shard_bytes = 8 * width * size
    spare = available - 2 * shard_bytes - min(size, _TILE) * 512 - 2**30
    if spare < 0:
        raise RuntimeError("insufficient memory for sharded backward and scratch")
    return min(limit, spare // shard_bytes)


def _checkpoint_positions(steps: tuple[_Step, ...], budget: int) -> tuple[int, ...]:
    positions = [i for i, step in enumerate(steps) if step[2] is not None]
    count = min(budget, max(0, len(positions) - 1))
    return tuple(
        positions[i * len(positions) // (count + 1)] for i in range(1, count + 1)
    )


def _support_bits(steps: tuple[_Step, ...], n: int) -> tuple[int, ...]:
    # Untouched high qubits are still in |0><0|, even after noisy channels.
    return tuple(
        sorted({n - 3 - w for wires, _, _ in steps for w in wires if w < n - 2})
    )


def _packed_support(bits: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Expand a compact lower triangle into the original packed addresses."""
    dim = 1 << len(bits)
    index = torch.arange(dim, device=device)
    states = torch.zeros_like(index)
    for i, bit in enumerate(bits):
        states |= ((index >> i) & 1) << bit
    row, col = torch.tril_indices(dim, dim, device=device)
    high = states[row]
    return high * (high + 1) // 2 + states[col]


def _snapshot_plan(
    steps: tuple[_Step, ...], n: int, limit: int, available: int, width: int, size: int
) -> tuple[tuple[int, tuple[int, ...] | None], ...]:
    dense_budget = _checkpoint_budget(available, width, size, limit)
    spare = available - 16 * width * size - min(size, _TILE) * 512 - 2**30
    plan: list[tuple[int, tuple[int, ...] | None]] = []
    for pos in _checkpoint_positions(steps, limit):
        bits = _support_bits(steps[:pos], n)
        # Bound index construction and scatter overhead on nearly dense states.
        if len(bits) <= 10 and len(bits) < n - 2:
            dim = 1 << len(bits)
            spare -= 8 * (width + 1) * (dim * (dim + 1) // 2)
            plan.append((pos, bits))
        else:
            spare -= 8 * width * size
            plan.append((pos, None))
        if spare < 0:
            return tuple((i, None) for i in _checkpoint_positions(steps, dense_budget))
    return tuple(plan)


def _run(
    data: torch.Tensor,
    steps: tuple[_Step, ...],
    n: int,
    launch: Callable[..., None],
    *,
    derivative: torch.Tensor | None = None,
    adjoint: bool = False,
) -> None:
    """Compose consecutive low-register transfers, including a final derivative."""
    pending = None
    for i, (wires, ops, _) in enumerate(reversed(steps) if adjoint else steps):
        difference = derivative is not None and i == len(steps) - 1
        if derivative is not None and difference:
            ops = derivative
        elif adjoint:
            ops = ops.mH.resolve_conj().contiguous()
        if min(wires) < n - 2:
            if pending is not None:
                _exchange(data, pending, None, n)
                pending = None
            if max(wires) < n - 2:
                for matrix in data.unbind():
                    launch(matrix, ops, wires, n - 2, difference=difference)
            else:
                maps, bit = _map_for(ops, wires, n)
                _exchange(data, maps, bit, n)
            continue
        if difference:
            plus, _ = _map_for(ops[:1], wires, n)
            minus, _ = _map_for(ops[1:], wires, n)
            maps = (plus - minus) * 0.5
        else:
            maps, _ = _map_for(ops, wires, n)
        pending = maps if pending is None else maps @ pending
    if pending is not None:
        _exchange(data, pending, None, n)


def _block_indices(
    n: int, active: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    """Group computational basis labels by the untouched spectator bits."""
    spectators = tuple(i for i in range(n) if i not in active)
    return (
        torch.arange(1 << n, device=device)
        .view((2,) * n)
        .permute(spectators + active)
        .reshape(-1, 1 << len(active))
    )


def _diagonal_blocks(
    data: torch.Tensor, labels: torch.Tensor, rank: int
) -> torch.Tensor:
    """Reconstruct this rank's Pauli contribution to each principal block."""
    high = labels[:, ::4] >> 2
    r, c = high[:, :, None], high[:, None, :]
    row = torch.maximum(r, c)
    coeff = data[:, row * (row + 1) // 2 + torch.minimum(r, c)]
    coeff = torch.where(r < c, coeff.conj(), coeff)
    width = data.shape[0]
    basis = _pauli(data.device)[rank * width : (rank + 1) * width]
    d = labels.shape[1]
    return torch.einsum("kbxy,kij->bxiyj", coeff, basis).reshape(-1, d, d).contiguous()


def _block_evolution(
    rho: torch.Tensor,
    active: tuple[int, ...],
    steps: tuple[_Step, ...],
    angles: torch.Tensor,
    names: tuple[str, ...],
) -> torch.Tensor:
    """Apply the same small channel to every spectator-conditioned density."""
    rotations = _rotation_matrices(angles[:, None], names)
    d = rho.shape[-1]
    labels = torch.arange(d, device=rho.device)
    for wires, ops, slot in steps:
        if slot is not None:
            ops = rotations[slot]
        local = torch.zeros_like(labels)
        mask = d - 1
        for wire in wires:
            bit = len(active) - 1 - active.index(wire)
            local = 2 * local + ((labels >> bit) & 1)
            mask ^= 1 << bit
        rest = labels & mask
        matrices = ops[:, local[:, None], local[None, :]] * (
            rest[:, None] == rest[None, :]
        )
        rho = sum((m @ rho @ m.mH for m in matrices.unbind()), torch.zeros_like(rho))
    return rho.diagonal(dim1=-2, dim2=-1).real.contiguous()


class _BlockProbabilities(torch.autograd.Function):
    """Distribute spectator sectors once after the last fixed prefix gate."""

    @staticmethod
    def forward(
        ctx: Any,
        angles: torch.Tensor,
        blocks: torch.Tensor,
        labels: torch.Tensor,
        active: tuple[int, ...],
        steps: tuple[_Step, ...],
        names: tuple[str, ...],
    ) -> torch.Tensor:
        import torch.distributed as dist

        rank = dist.get_rank()
        world = dist.get_world_size()
        local = torch.empty_like(blocks.chunk(world)[rank])
        dist.reduce_scatter_tensor(
            torch.view_as_real(local), torch.view_as_real(blocks)
        )
        p = _block_evolution(local, active, steps, angles, names)
        full = torch.empty(labels.shape, dtype=p.dtype, device=p.device)
        dist.all_gather_into_tensor(full, p)
        ctx.save_for_backward(angles, local, labels.chunk(world)[rank])
        ctx.program = active, steps, names
        return (
            torch.empty_like(full)
            .flatten()
            .scatter_(0, labels.flatten(), full.flatten())
        )

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, upstream: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        import torch.distributed as dist

        angles, local, labels = ctx.saved_tensors
        active, steps, names = ctx.program
        with torch.enable_grad():
            theta = angles.detach().requires_grad_()
            p = _block_evolution(local, active, steps, theta, names)
            (grad,) = torch.autograd.grad(p, theta, upstream[labels])
        dist.all_reduce(grad)
        return grad, None, None, None, None, None


def _try_blocks(
    angles: torch.Tensor, steps: tuple[_Step, ...], names: tuple[str, ...], n: int
) -> torch.Tensor | None:
    import torch.distributed as dist

    first = next(i for i, step in enumerate(steps) if step[2] is not None)
    suffix = steps[first:]
    active = tuple(sorted({n - 2, n - 1}.union(*(set(w) for w, _, _ in suffix))))
    world = dist.get_world_size()
    # Bound local autograd storage and keep equal nonempty spectator batches.
    if len(active) > 4 or len(suffix) > 64 or (1 << (n - len(active))) < world:
        return None
    launch = _packed_density_launcher(requires_backward=True)
    if launch is None:
        raise RuntimeError("packed Triton kernel unavailable")
    rank = dist.get_rank()
    width = 16 // world
    dim = 1 << (n - 2)
    size = dim * (dim + 1) // 2
    device = angles.device
    free = torch.tensor([_available_memory(device)], device=device, dtype=torch.int64)
    dist.all_reduce(free, op=dist.ReduceOp.MIN)
    if free.item() < 8 * width * size + min(size, _TILE) * 512 + 2**30:
        raise RuntimeError("insufficient memory for prefix shard and block exchange")
    data = torch.zeros((width, size), device=device, dtype=torch.complex64)
    _zero_state(data, rank)
    _run(data, steps[:first], n, launch)
    labels = _block_indices(n, active, device)
    blocks = _diagonal_blocks(data, labels, rank)
    del data
    return cast(
        torch.Tensor,
        _BlockProbabilities.apply(  # type: ignore[no-untyped-call]
            angles, blocks, labels, active, suffix, names
        ),
    )


class _ShardedProbabilities(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        angles: torch.Tensor,
        steps: tuple[_Step, ...],
        names: tuple[str, ...],
        n: int,
        max_checkpoints: int,
    ) -> torch.Tensor:
        import torch.distributed as dist

        rank = dist.get_rank()
        width = 16 // dist.get_world_size()
        launch = _packed_density_launcher(requires_backward=True)
        if launch is None:
            raise RuntimeError("packed Triton kernel unavailable")
        dim = 1 << (n - 2)
        size = dim * (dim + 1) // 2
        device = angles.device
        free = torch.tensor(
            [_available_memory(device)], device=device, dtype=torch.int64
        )
        dist.all_reduce(free, op=dist.ReduceOp.MIN)
        plan = _snapshot_plan(
            steps,
            n,
            max_checkpoints if ctx.needs_input_grad[0] else 0,
            int(free.item()),
            width,
            size,
        )
        data = torch.zeros((width, size), device=device, dtype=torch.complex64)
        _zero_state(data, rank)
        snapshots = []
        indices = []
        start = 0
        for stop, bits in plan:
            _run(data, steps[start:stop], n, launch)
            address = None if bits is None else _packed_support(bits, device)
            indices.append(address)
            snapshots.append(
                data.clone() if address is None else data.index_select(1, address)
            )
            start = stop
        _run(data, steps[start:], n, launch)
        index = torch.arange(dim, device=device)
        diag = index * (index + 3) // 2
        signs = (
            _pauli(device)[rank * width : (rank + 1) * width]
            .diagonal(dim1=-2, dim2=-1)
            .real.contiguous()
        )
        probabilities = (data[:, diag].real.T @ signs).contiguous()
        dist.all_reduce(probabilities)
        ctx.save_for_backward(angles, diag, signs, *snapshots, *indices)
        ctx.positions = tuple(pos for pos, _ in plan)
        ctx.program = steps, names, n, launch
        return probabilities.flatten()

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, upstream: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        import torch.distributed as dist

        angles, diag, signs, *saved = ctx.saved_tensors
        positions = ctx.positions
        snapshots, indices = saved[: len(positions)], saved[len(positions) :]
        steps, names, n, launch = ctx.program
        rank = dist.get_rank()
        dim = 1 << (n - 2)
        effect = torch.zeros(
            (signs.shape[0], dim * (dim + 1) // 2),
            device=angles.device,
            dtype=torch.complex64,
        )
        # Tr(P_i P_j) = 4 delta_ij. Each rank receives the same loss cotangent.
        effect[:, diag] = (signs @ upstream.reshape(-1, 4).T / 4).to(torch.complex64)
        scratch = torch.empty_like(effect)
        gradient = torch.zeros_like(angles)
        shifted = _rotation_matrices(
            angles[:, None] + angles.new_tensor([torch.pi / 2, -torch.pi / 2]), names
        )
        end = len(steps)
        checkpoint = len(positions) - 1
        for pos in range(len(steps) - 1, -1, -1):
            slot = steps[pos][2]
            if slot is None:
                continue
            _run(effect, steps[pos + 1 : end], n, launch, adjoint=True)
            end = pos + 1
            while checkpoint >= 0 and positions[checkpoint] > pos:
                checkpoint -= 1
            if checkpoint >= 0:
                start = positions[checkpoint]
                address = indices[checkpoint]
                if address is None:
                    scratch.copy_(snapshots[checkpoint])
                else:
                    scratch.zero_()
                    scratch.index_copy_(1, address, snapshots[checkpoint])
            else:
                start = 0
                scratch.zero_()
                _zero_state(scratch, rank)
            _run(
                scratch,
                steps[start : pos + 1],
                n,
                launch,
                derivative=shifted[slot].contiguous(),
            )
            for e, s in zip(effect.unbind(), scratch.unbind(), strict=True):
                gradient[slot] += 4 * _inner(e, s, diag)
        dist.all_reduce(gradient)
        return gradient, None, None, None, None


def _compile_steps(
    ir: CircuitIR, angles: torch.Tensor, slots: dict[int, int], names: tuple[str, ...]
) -> tuple[_Step, ...]:
    frozen = _freeze(ir, angles.device, 1, slots)
    steps: list[_Step] = []
    with torch.no_grad():
        rotations = _rotation_matrices(angles[:, None], names)
        for entry in frozen:
            if isinstance(entry, _Rotation):
                if len(entry.wire) != 1 or not 0 <= entry.wire[0] < ir.n_wires:
                    raise ValueError("invalid rotation target")
                steps.append(
                    (entry.wire, rotations[entry.slot].contiguous(), entry.slot)
                )
                continue
            assert isinstance(entry, tuple)
            _, wires, gates = entry
            if (
                len(wires) not in (1, 2)
                or len(set(wires)) != len(wires)
                or min(wires) < 0
                or max(wires) >= ir.n_wires
                or len(gates) > (4 if len(wires) == 1 else 2)
            ):
                raise ValueError("unsupported sharded training operation")
            steps.append(
                (
                    wires,
                    torch.stack([m.reshape(1 << len(wires), -1) for m in gates]),
                    None,
                )
            )
    return tuple(steps)


def sharded_probabilities(
    ir: CircuitIR,
    angles: torch.Tensor,
    *,
    parameter_indices: Sequence[int],
    max_checkpoints: int = 3,
) -> torch.Tensor:
    """Collective probabilities and first derivatives of selected Pauli rotations.

    All NCCL ranks must call forward and backward with identical circuits,
    angles, checkpoint limit and objective. A bounded early readout schedule
    is tried for more than four trainable qubits. Short suffixes on at most four
    layout qubits use principal blocks. Otherwise max_checkpoints=0 replays
    from the initial density without retaining snapshots.
    Do not sum the returned gradient across ranks again.
    """
    import torch.distributed as dist

    if type(max_checkpoints) is not int or max_checkpoints < 0:
        raise ValueError("max_checkpoints must be a nonnegative integer")
    if (
        not dist.is_initialized()
        or dist.get_backend() != "nccl"
        or dist.get_world_size() not in (1, 4, 8)
    ):
        raise RuntimeError("sharded gradients require one, four or eight NCCL ranks")
    device = torch.device("cuda", torch.get_device_module("cuda").current_device())
    _, slots, names = _validate_static(
        ir, device, 1, parameter_indices, allow_double=True
    )
    double = ir.dtype == "complex128"
    if (
        not slots
        or angles.device != device
        or angles.shape != (len(slots),)
        or angles.dtype != (torch.float64 if double else torch.float32)
    ):
        raise ValueError("expected one local CUDA angle per slot matching IR precision")
    if not 3 <= ir.n_wires <= 24:
        raise ValueError("sharded gradients support 3 through 24 wires")
    program = _compile_steps(ir, angles, slots, names)
    frontier_only = double or ir.n_wires > 18 or dist.get_world_size() == 1
    if (
        frontier_only
        or len({wires[0] for wires, _, slot in program if slot is not None}) > 4
    ):
        plan = _plan(program, ir.n_wires, dist.get_world_size())
        if plan is not None:
            return _restore(
                _FrontierProbabilities.apply(  # type: ignore[no-untyped-call]
                    angles, program, names, plan
                ),
                plan,
            )
    if frontier_only:
        raise ValueError(
            "circuit exceeds the early readout budget; full density fallback disabled"
        )
    result = _try_blocks(angles, program, names, ir.n_wires)
    if result is not None:
        return result
    return cast(
        torch.Tensor,
        _ShardedProbabilities.apply(  # type: ignore[no-untyped-call]
            angles, program, names, ir.n_wires, max_checkpoints
        ),
    )
