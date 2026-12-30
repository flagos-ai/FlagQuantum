"""Experimental two-, four- and eight-rank density inference using packed Pauli coefficients."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.simulation.density_matrix.dispatch import _packed_density_launcher

from .packed import _LocalStep, _packed_program
from .replay import _freeze, _validate_static

_TILE = 1 << 23


def _available_memory(device: torch.device) -> int:
    # Previous steps leave reusable shards in the CUDA caching allocator.
    backend = torch.get_device_module(device)
    cached = backend.memory_reserved(device) - backend.memory_allocated(device)
    return int(backend.mem_get_info(device)[0] + cached)


def _pauli(device: torch.device, dtype: torch.dtype = torch.complex64) -> torch.Tensor:
    single = torch.tensor(
        [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
        device=device,
        dtype=dtype,
    )
    return torch.einsum("aij,bkl->abikjl", single, single).reshape(16, 4, 4)


def _transfer(
    ops: torch.Tensor, qubits: tuple[int, ...], n: int
) -> tuple[int | None, torch.Tensor]:
    """Map the final two qubits to Pauli coordinates, optionally with a high control."""
    high = [w for w in qubits if w < n - 2]
    control = high[0] if high else None
    device = ops.device
    eye = torch.eye(2, device=device, dtype=ops.dtype)

    def embed(m: torch.Tensor, q: int) -> torch.Tensor:
        return (
            torch.kron(m.contiguous(), eye)
            if q == n - 2
            else torch.kron(eye, m.contiguous())
        )

    maps = []
    for op in ops:
        if len(qubits) == 1:
            maps.append([embed(op, qubits[0])])
            continue
        if qubits[0] > qubits[1]:
            op = op.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4)
        if control is None:
            maps.append([op])
        else:
            if op[:2, 2:].any() or op[2:, :2].any():
                raise ValueError("mixed gates must preserve the high control bit")
            maps.append(
                [embed(op[:2, :2], max(qubits)), embed(op[2:, 2:], max(qubits))]
            )
    basis = _pauli(device, ops.dtype)
    transfer = []
    for i in range(len(maps[0])):
        for j in range(len(maps[0])):
            transformed = sum(
                (a[i] @ basis @ a[j].mH for a in maps), torch.zeros_like(basis)
            )
            transfer.append(basis.flatten(1).conj() @ transformed.flatten(1).T / 4)
    return control, torch.stack(transfer)


def _sectors(start: int, size: int, bit: int, device: torch.device) -> torch.Tensor:
    index = torch.arange(start, start + size, device=device, dtype=torch.int64)
    row = ((torch.sqrt(index.double() * 8 + 1) - 1) / 2).long()
    col = index - row * (row + 1) // 2
    return 2 * ((row & bit) != 0).long() + ((col & bit) != 0).long()


def _mixed_map(ops: torch.Tensor, qubits: tuple[int, ...], n: int) -> torch.Tensor:
    """Use the basis P_k x E_ij on the low pair and one selected high bit."""
    device = ops.device
    eye = torch.eye(2, dtype=ops.dtype, device=device)
    units = torch.eye(4, dtype=ops.dtype, device=device).reshape(4, 2, 2)
    basis = torch.einsum("kij,lab->klaibj", _pauli(device, ops.dtype), units).reshape(
        64, 8, 8
    )
    result = torch.zeros_like(basis)
    for op in ops:
        if qubits[0] > qubits[1]:
            op = op.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4)
        full = torch.kron(op.contiguous(), eye)
        if max(qubits) == n - 1:
            full = full.reshape((2,) * 6).permute(0, 2, 1, 3, 5, 4).reshape(8, 8)
        result += full @ basis @ full.mH
    return basis.flatten(1).conj() @ result.flatten(1).T / 4


def _map_for(
    ops: torch.Tensor, qubits: tuple[int, ...], n: int
) -> tuple[torch.Tensor, int | None]:
    if min(qubits) < n - 2:
        high = qubits.index(min(qubits))
        idx = torch.arange(4, device=ops.device) >> (1 - high) & 1
        if ops[:, idx[:, None] != idx[None, :]].any():
            return _mixed_map(ops, qubits, n), 1 << (n - 3 - min(qubits))
    control, maps = _transfer(ops, qubits, n)
    return maps, None if control is None else 1 << (n - 3 - control)


def _transpose_tiles(values: torch.Tensor) -> torch.Tensor:
    """Exchange coefficient ownership for spectator ranges, or the reverse."""
    import torch.distributed as dist

    recv = torch.empty_like(values)
    dist.all_to_all_single(torch.view_as_real(recv), torch.view_as_real(values))
    return recv


def _transform(
    source: torch.Tensor, maps: torch.Tensor, bit: int | None, start: int
) -> torch.Tensor:
    import torch.distributed as dist

    world = dist.get_world_size()
    rows, size = source.shape
    chunk = (size + world - 1) // world
    padded = (
        torch.nn.functional.pad(source, (0, chunk * world - size))
        if size % world
        else source
    )
    send = padded.view(rows, world, chunk).transpose(0, 1).contiguous()
    joined = _transpose_tiles(send).view(world * rows, chunk)
    if maps.ndim == 2:
        result = maps @ joined
    elif bit is None:
        result = maps[0] @ joined
    else:
        sector = _sectors(start + dist.get_rank() * chunk, chunk, bit, source.device)
        result = maps[0] @ joined
        for i in range(1, 4):
            torch.where(sector == i, maps[i] @ joined, result, out=result)
    received = _transpose_tiles(result.view(world, rows, chunk))
    return received.transpose(0, 1).reshape(rows, -1)[:, :size]


def _mixed_indices(
    start: int, size: int, bit: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Enumerate each unordered pair of spectators once. Pull both orientations
    # of the selected high bit into a four-entry local matrix.
    idx = torch.arange(start, start + size, device=device)
    r = ((torch.sqrt(8 * idx.double() + 1) - 1) / 2).long()
    c = idx - r * (r + 1) // 2
    r = (r + (r & -bit))[None, :] + idx.new_tensor([0, 0, bit, bit])[:, None]
    c = (c + (c & -bit))[None, :] + idx.new_tensor([0, bit, 0, bit])[:, None]
    hi = torch.maximum(r, c)
    return hi * (hi + 1) // 2 + torch.minimum(r, c), r < c


def _exchange(data: torch.Tensor, maps: torch.Tensor, bit: int | None, n: int) -> int:
    import torch.distributed as dist

    world = dist.get_world_size()
    mixed = maps.ndim == 2
    dim = 1 << (n - 3)
    length = dim * (dim + 1) // 2 if mixed else data.shape[1]
    block = _TILE // 8 if mixed else _TILE
    sent = 0
    for start in range(0, length, block):
        size = min(block, length - start)
        if mixed:
            assert bit is not None
            index, upper = _mixed_indices(start, size, bit, data.device)
            values = data[:, index]
            source = torch.where(upper, values.conj(), values).flatten(0, 1)
            out = _transform(source, maps, bit, start).view(data.shape[0], 4, size)
            # Separate writes make the lower orientation win when a diagonal
            # spectator block aliases its own conjugate.
            for i in range(4):
                data[:, index[i]] = torch.where(upper[i], out[:, i].conj(), out[:, i])
            del out, values, index, upper
        else:
            source = data[:, start : start + size].contiguous()
            data[:, start : start + size].copy_(_transform(source, maps, bit, start))
        sent += (
            2
            * (world - 1)
            * source.shape[0]
            * ((size + world - 1) // world)
            * data.element_size()
        )
        del source
    return sent


def _zero_state(data: torch.Tensor, rank: int) -> None:
    width = data.shape[0]
    for i in (0, 3, 12, 15):
        if i // width == rank:
            data[i % width, 0].fill_(0.25)


@dataclass(frozen=True)
class DensityShard:
    """Rank-local packed high-register Hermitian coefficients owned by this rank."""

    storage: torch.Tensor
    n_qubits: int
    rank: int
    exchange_bytes: int
    exchanges: int

    def trace(self) -> torch.Tensor:
        """Every rank participates. Only the identity coefficient contributes."""
        import torch.distributed as dist

        value = torch.zeros((), device=self.storage.device, dtype=torch.float64)
        if self.rank == 0:
            index = torch.arange(1 << (self.n_qubits - 2), device=self.storage.device)
            value.copy_(
                4
                * self.storage[0, index * (index + 3) // 2].real.sum(
                    dtype=torch.float64
                )
            )
        dist.all_reduce(value)
        return value

    def rows(self, start: int, stop: int) -> torch.Tensor:
        """Collect the same bounded row range on every participating rank."""
        import torch.distributed as dist

        d = 1 << (self.n_qubits - 2)
        if not 0 <= start <= stop <= 4 * d or stop - start > 128:
            raise ValueError("read at most 128 valid rows per collective")
        device = self.storage.device
        r = torch.arange(start, stop, device=device)
        row = r[:, None] >> 2
        col = torch.arange(d, device=device)[None, :]
        high = torch.maximum(row, col)
        index = high * (high + 1) // 2 + torch.minimum(row, col)
        coeff = self.storage[:, index]
        coeff = torch.where(row < col, coeff.conj(), coeff)
        width = self.storage.shape[0]
        basis = _pauli(device, self.storage.dtype)[
            self.rank * width : (self.rank + 1) * width
        ]
        result = torch.einsum("kij,kil->ijl", coeff, basis[:, r % 4, :]).contiguous()
        dist.all_reduce(torch.view_as_real(result))
        return result.reshape(stop - start, 4 * d)


def _schedule_transfers(steps: list[_LocalStep], n: int) -> list[_LocalStep]:
    """Delay Pauli transfers across disjoint high-register operations.

    A conditional transfer is diagonal in its high control. Stop before
    any operation touching that control. A general crossing operation
    mixes the high sectors and always ends the current group.
    """
    result: list[_LocalStep] = []
    pending: _LocalStep | None = None
    for wires, matrix, bit in steps:
        if wires:
            if pending is not None and pending[2] is not None:
                control = n - 2 - pending[2].bit_length()
                if control in wires:
                    result.append(pending)
                    pending = None
            result.append((wires, matrix, bit))
        elif matrix.ndim == 2:
            if pending is not None:
                result.append(pending)
                pending = None
            result.append((wires, matrix, bit))
        else:
            if pending is not None:
                _, previous, prior_bit = pending
                if prior_bit is None or bit is None or bit == prior_bit:
                    matrix = matrix @ previous
                    if bit is None:
                        bit = prior_bit
                else:
                    result.append(pending)
            pending = ((), matrix, bit)
    if pending is not None:
        result.append(pending)
    return result


def sharded_density_from_ir(ir: CircuitIR, *, fuse: bool = True) -> DensityShard:
    """Execute identical static IR on two, four or eight initialized NCCL ranks, one GPU per rank."""
    import torch.distributed as dist

    if (
        not dist.is_initialized()
        or dist.get_world_size() not in (2, 4, 8)
        or dist.get_backend() != "nccl"
    ):
        raise RuntimeError("sharded density requires two, four or eight NCCL ranks")
    rank = dist.get_rank()
    width = 16 // dist.get_world_size()
    device = torch.device("cuda", torch.get_device_module("cuda").current_device())
    _validate_static(ir, device, 1, (), allow_double=True)
    dtype = torch.complex128 if ir.dtype == "complex128" else torch.complex64
    n = ir.n_wires
    if not 3 <= n <= 18:
        raise ValueError("sharded density requires 3 to 18 wires")
    launch = _packed_density_launcher(dtype=ir.dtype)
    if launch is None:
        raise RuntimeError("packed Triton kernel unavailable")
    program: list[_LocalStep] = []
    for entry in _freeze(ir, device, 1, {}):
        assert isinstance(entry, tuple)
        _, wires, gates = entry
        if (
            len(wires) not in (1, 2)
            or len(set(wires)) != len(wires)
            or min(wires) < 0
            or max(wires) >= n
            or len(gates) > (4 if len(wires) == 1 else 2)
        ):
            raise ValueError("unsupported sharded density operation")
        ops = torch.stack([m.reshape(1 << len(wires), -1) for m in gates])
        if max(wires) < n - 2:
            program.append((wires, ops, None))
        else:
            maps, bit = _map_for(ops, wires, n)
            program.append(((), maps, bit))
    if fuse:
        program = _schedule_transfers(program, n)
    if fuse and dtype == torch.complex128:
        program = _packed_program(program, n - 2)
    dim = 1 << (n - 2)
    size = dim * (dim + 1) // 2
    free = torch.tensor([_available_memory(device)], device=device, dtype=torch.int64)
    dist.all_reduce(free, op=dist.ReduceOp.MIN)
    itemsize = dtype.itemsize
    # Allow for tile packing, both transposes, and intermediate contractions.
    scratch = min(size, _TILE) * max(512, 12 * width * itemsize)
    if free.item() < itemsize * width * size + scratch + 2**30:
        raise RuntimeError("insufficient free memory for packed shards and exchange")
    data = torch.zeros((width, size), device=device, dtype=dtype)
    # |00><00| = (II + IZ + ZI + ZZ) / 4.
    _zero_state(data, rank)
    sent = count = 0
    for wires, matrices, bit in program:
        if wires:
            for shard in data.unbind():
                if matrices.ndim == 1:
                    launch(shard, matrices, wires, n - 2, diagonal=True)
                else:
                    launch(shard, matrices, wires, n - 2)
        else:
            sent += _exchange(data, matrices, bit, n)
            count += 1
    return DensityShard(data, n, rank, sent, count)
