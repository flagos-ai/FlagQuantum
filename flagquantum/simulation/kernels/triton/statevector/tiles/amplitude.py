"""Register-resident sequential gates on small CUDA statevector tiles."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
import triton.language as tl

from ..aot.launch import launch_runtime_tile_aot
from ..runtime_tile_aot import runtime_tile_aot_function

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _tile_index(
    base: tl.tensor, lane: tl.constexpr, physical_bits: tl.tuple, width: tl.constexpr
) -> tl.tensor:
    index = base
    for local_bit in tl.static_range(width):
        index |= ((lane >> local_bit) & 1) << physical_bits[local_bit]
    return index


@jit(do_not_specialize=["bit0", "bit1", "bit2"])
def _apply_amplitude_tile(
    state: tl.tensor,
    matrices: tl.tuple,
    output: tl.tensor,
    bit0: tl.tensor,
    bit1: tl.tensor,
    bit2: tl.tensor,
    width: tl.constexpr,
    operations: tl.constexpr,
    block: tl.constexpr,
) -> None:
    group = tl.program_id(0) * block + tl.arange(0, block)
    physical_bits = (bit0, bit1, bit2)
    base = group
    # Insert zeros in ascending address-bit order to map each independent tile.
    for local_bit in tl.static_range(width):
        mask = (1 << physical_bits[local_bit]) - 1
        base = (base & mask) | ((base & ~mask) << 1)

    real = ()  # type: tuple[tl.tensor, ...]
    imag = ()  # type: tuple[tl.tensor, ...]
    for lane in tl.static_range(1 << width):
        index = _tile_index(base, lane, physical_bits, width)
        real += (tl.load(state + 2 * index),)
        imag += (tl.load(state + 2 * index + 1),)

    for op in tl.static_range(len(operations)):
        next_real = ()  # type: tuple[tl.tensor, ...]
        next_imag = ()  # type: tuple[tl.tensor, ...]
        for row in tl.static_range(0, len(operations[op]), 8):
            if operations[op][row + 1] == -1:
                next_real += (real[operations[op][row]],)
                next_imag += (imag[operations[op][row]],)
            else:
                ar = 0.0
                ai = 0.0
                for term in tl.static_range(row, row + 8, 2):
                    if operations[op][term] >= 0:
                        mr = tl.load(matrices[op] + operations[op][term + 1])
                        mi = tl.load(matrices[op] + operations[op][term + 1] + 1)
                        ar += (
                            mr * real[operations[op][term]]
                            - mi * imag[operations[op][term]]
                        )
                        ai += (
                            mr * imag[operations[op][term]]
                            + mi * real[operations[op][term]]
                        )
                next_real += (ar,)
                next_imag += (ai,)
        real, imag = next_real, next_imag

    for lane in tl.static_range(1 << width):
        index = _tile_index(base, lane, physical_bits, width)
        tl.store(output + 2 * index, real[lane])
        tl.store(output + 2 * index + 1, imag[lane])


@jit
def _runtime_tile_matrix(
    real: tl.tensor,
    imag: tl.tensor,
    data: tl.tensor,
    lane: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    arity: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    row = (lane >> first) & 1
    base = lane & ~(1 << first)
    if arity == 2:
        row = (row << 1) | ((lane >> second) & 1)
        base = base & ~(1 << second)
    next_real = tl.full(real.shape, 0.0, tl.float32)
    next_imag = tl.full(imag.shape, 0.0, tl.float32)
    for column in tl.static_range(1 << arity):
        if arity == 1:
            source = base | (column << first)
        else:
            source = base | ((column >> 1) << first) | ((column & 1) << second)
        indices = tl.broadcast_to(source[None, :], real.shape)
        ar = tl.gather(real, indices, axis=1)
        ai = tl.gather(imag, indices, axis=1)
        offset = 2 * (row * (1 << arity) + column)
        mr = tl.load(data + offset)[None, :]
        mi = tl.load(data + offset + 1)[None, :]
        next_real += mr * ar - mi * ai
        next_imag += mr * ai + mi * ar
    return next_real, next_imag


@jit
def _runtime_full_matrix(
    real: tl.tensor, imag: tl.tensor, data: tl.tensor, lane: tl.tensor
) -> tuple[tl.tensor, tl.tensor]:
    out_real = tl.full(real.shape, 0.0, tl.float32)
    out_imag = tl.full(imag.shape, 0.0, tl.float32)
    for column in tl.range(0, 8, loop_unroll_factor=1):
        indices = tl.full(real.shape, 0, tl.int32) + column
        ar = tl.gather(real, indices, axis=1)
        ai = tl.gather(imag, indices, axis=1)
        offset = 2 * (lane * 8 + column)
        mr = tl.load(data + offset)[None, :]
        mi = tl.load(data + offset + 1)[None, :]
        out_real += mr * ar - mi * ai
        out_imag += mr * ai + mi * ar
    return out_real, out_imag


@jit(do_not_specialize=["bit0", "bit1", "bit2", "length"])
def _apply_runtime_amplitude_tile(
    state: tl.tensor,
    matrices: tl.tensor,
    gates: tl.tensor,
    output: tl.tensor,
    bit0: tl.tensor,
    bit1: tl.tensor,
    bit2: tl.tensor,
    length: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    group = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.arange(0, 1 << width)
    physical_bits = (bit0, bit1, bit2)
    base = group
    offsets = tl.full((1 << width,), 0, tl.int32)
    for local_bit in tl.static_range(width):
        bit = physical_bits[local_bit]
        mask = (1 << bit) - 1
        base = (base & mask) | ((base & ~mask) << 1)
        offsets |= ((lane >> local_bit) & 1) << bit
    index = base[:, None] | offsets[None, :]
    real = tl.load(state + 2 * index)
    imag = tl.load(state + 2 * index + 1)

    for op in range(length):
        kind = tl.load(gates + 4 * op)
        first = tl.load(gates + 4 * op + 1)
        second = tl.load(gates + 4 * op + 2)
        data = matrices + tl.load(gates + 4 * op + 3)
        if kind == 2:  # CNOT.
            source = lane ^ (((lane >> first) & 1) << second)
            indices = tl.broadcast_to(source[None, :], real.shape)
            real = tl.gather(real, indices, axis=1)
            imag = tl.gather(imag, indices, axis=1)
        elif kind == 3:  # Two-qubit diagonal.
            row = (((lane >> first) & 1) << 1) | ((lane >> second) & 1)
            mr = tl.load(data + 10 * row)[None, :]
            mi = tl.load(data + 10 * row + 1)[None, :]
            real, imag = mr * real - mi * imag, mr * imag + mi * real
        elif kind == 0:
            real, imag = _runtime_tile_matrix(real, imag, data, lane, first, second, 1)
        elif width == 3 and kind == 4:
            real, imag = _runtime_full_matrix(real, imag, data, lane)
        else:
            real, imag = _runtime_tile_matrix(real, imag, data, lane, first, second, 2)

    tl.store(output + 2 * index, real)
    tl.store(output + 2 * index + 1, imag)


@jit(do_not_specialize=["bit0", "bit1", "bit2"])
def _apply_precomposed_matrix3(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    bit0: tl.tensor,
    bit1: tl.tensor,
    bit2: tl.tensor,
    block: tl.constexpr,
) -> None:
    group = tl.program_id(0) * block + tl.arange(0, block)
    bits = (bit0, bit1, bit2)
    base = group
    for local_bit in tl.static_range(3):
        bit = bits[local_bit]
        mask = (1 << bit) - 1
        base = (base & mask) | ((base & ~mask) << 1)
    lane = tl.arange(0, 8)
    offsets = tl.full((8,), 0, tl.int32)
    for local_bit in tl.static_range(3):
        bit = bits[local_bit]
        offsets |= ((lane >> local_bit) & 1) << bit
    index = base[:, None] | offsets[None, :]
    real = tl.load(state + 2 * index)
    imag = tl.load(state + 2 * index + 1)

    out_real = tl.full(real.shape, 0.0, tl.float32)
    out_imag = tl.full(imag.shape, 0.0, tl.float32)
    for column in tl.static_range(8):
        indices = tl.full(real.shape, column, tl.int32)
        ar = tl.gather(real, indices, axis=1)
        ai = tl.gather(imag, indices, axis=1)
        offset = 2 * (lane * 8 + column)
        mr = tl.load(matrix + offset)[None, :]
        mi = tl.load(matrix + offset + 1)[None, :]
        out_real += mr * ar - mi * ai
        out_imag += mr * ai + mi * ar
    tl.store(output + 2 * index, out_real)
    tl.store(output + 2 * index + 1, out_imag)


@jit(do_not_specialize=["bit0", "bit1", "bit2"])
def _apply_strided_matrix3(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    bit0: tl.tensor,
    bit1: tl.tensor,
    bit2: tl.tensor,
    block: tl.constexpr,
) -> None:
    # On higher index bits, neighboring groups give coalesced accesses.
    base = tl.program_id(0) * block + tl.arange(0, block)
    bits = (bit0, bit1, bit2)
    for local_bit in tl.static_range(3):
        bit = bits[local_bit]
        mask = (1 << bit) - 1
        base = (base & mask) | ((base & ~mask) << 1)
    real = ()  # type: tuple[tl.tensor, ...]
    imag = ()  # type: tuple[tl.tensor, ...]
    for lane in tl.static_range(8):
        index = _tile_index(base, lane, bits, 3)
        real += (tl.load(state + 2 * index),)
        imag += (tl.load(state + 2 * index + 1),)
    for row in tl.static_range(8):
        out_real = tl.full((block,), 0.0, tl.float32)
        out_imag = tl.full((block,), 0.0, tl.float32)
        for column in tl.static_range(8):
            offset = 2 * (row * 8 + column)
            mr = tl.load(matrix + offset)
            mi = tl.load(matrix + offset + 1)
            out_real += mr * real[column] - mi * imag[column]
            out_imag += mr * imag[column] + mi * real[column]
        index = _tile_index(base, row, bits, 3)
        tl.store(output + 2 * index, out_real)
        tl.store(output + 2 * index + 1, out_imag)


@lru_cache(maxsize=512)
def _runtime_gate_table(
    operands: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    device: torch.device,
) -> torch.Tensor:
    rows = []
    offset = 0
    for bits, name in zip(operands, gate_names, strict=True):
        if len(bits) == 3:
            kind = 4
        else:
            kind = 2 if name == "cx" else 3 if name in {"cz", "rzz"} else len(bits) - 1
        rows.append((kind, bits[0], bits[-1], offset))
        offset += 2 * (1 << (2 * len(bits)))
    # Blocking publication lets concurrent streams share the immutable descriptors.
    return torch.tensor(rows, dtype=torch.int32).to(device)


def _lane_terms(
    lane: int, local_bits: tuple[int, ...], gate_name: str
) -> tuple[tuple[int, int], ...]:
    """Return source lanes and interleaved matrix offsets for one output lane."""
    if gate_name == "cx":
        control, target = local_bits
        return ((lane ^ (((lane >> control) & 1) << target), -1),)

    dim = 1 << len(local_bits)
    offsets: tuple[int, ...] = (0, 1 << local_bits[0])
    if len(local_bits) == 2:
        high = 1 << local_bits[1]
        offsets = (0, high, offsets[1], high | offsets[1])
    mask = offsets[-1]
    row = offsets.index(lane & mask)
    if gate_name in {"cz", "rzz"}:
        return ((lane, 2 * (row * dim + row)),)
    return tuple(
        ((lane & ~mask) | offset, 2 * (row * dim + column))
        for column, offset in enumerate(offsets)
    )


@lru_cache(maxsize=512)
def _tile_operations(
    width: int, operands: tuple[tuple[int, ...], ...], gate_names: tuple[str, ...]
) -> tuple[tuple[int, ...], ...]:
    # Four source/offset pairs per row keep the constexpr table flat in Triton.
    operations = []
    for local_bits, name in zip(operands, gate_names, strict=True):
        entries: list[int] = []
        for lane in range(1 << width):
            terms = _lane_terms(lane, local_bits, name)
            for source, offset in (*terms, *((-1, 0),) * (4 - len(terms))):
                entries.extend((source, offset))
        operations.append(tuple(entries))
    return tuple(operations)


def _launch_runtime_tiles(
    state: torch.Tensor,
    output: torch.Tensor,
    packed: torch.Tensor,
    bits: tuple[int, ...],
    operands: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
) -> None:
    groups = state.numel() >> len(bits)
    block = min(64, groups)
    gates = _runtime_gate_table(operands, gate_names, state.device)
    aot = (
        runtime_tile_aot_function(state.device, len(bits))
        if block == 64
        and state.dtype == packed.dtype == torch.complex64
        and state.is_contiguous()
        and packed.is_contiguous()
        else None
    )
    if aot is not None:
        launch_runtime_tile_aot(
            aot, state, packed, gates, output, bits, len(operands), groups // block
        )
        return
    _apply_runtime_amplitude_tile[(groups // block,)](
        torch.view_as_real(state),
        torch.view_as_real(packed),
        gates,
        torch.view_as_real(output),
        bits[0],
        bits[1],
        bits[2] if len(bits) == 3 else 0,
        len(operands),
        width=len(bits),
        block=block,
    )


def try_launch_dense_tile_aot(
    state: torch.Tensor,
    matrix: torch.Tensor,
    qubits: tuple[int, ...],
    *,
    allow_inplace: bool = False,
) -> torch.Tensor | None:
    """Try the matrix-only artifact without marking the shared tile warm."""
    if (
        len(qubits) == 3
        and state.numel() >= 512
        and state.dtype == matrix.dtype == torch.complex64
        and state.is_contiguous()
        and matrix.is_contiguous()
    ):
        n_qubits = state.numel().bit_length() - 1
        bits = tuple(n_qubits - wire - 1 for wire in reversed(qubits))
        if (
            allow_inplace
            and state.is_cuda
            and state.device == matrix.device
            and not (state.requires_grad or matrix.requires_grad)
            and not (
                state.is_conj() or state.is_neg() or matrix.is_conj() or matrix.is_neg()
            )
            and matrix.shape == (8, 8)
            and state.numel() == 1 << n_qubits
            and 0 <= bits[0] < bits[1] < bits[2] < n_qubits <= 30
        ):
            state_ptr, matrix_ptr = state.data_ptr(), matrix.data_ptr()
            if (
                state_ptr + state.nbytes <= matrix_ptr
                or matrix_ptr + matrix.nbytes <= state_ptr
            ):
                kind: Literal["inplace", "inplace-strided"] = (
                    "inplace-strided" if bits[0] >= 3 else "inplace"
                )
                inplace = runtime_tile_aot_function(state.device, 3, kind=kind)
                if inplace is not None:
                    from ..aot.launch import launch_inplace_tile_aot

                    launch_inplace_tile_aot(
                        inplace, state, matrix, bits, state.numel() // 512, kind=kind
                    )
                    torch.autograd.graph.increment_version(state)
                    return state
        strided = (
            runtime_tile_aot_function(state.device, 3, kind="strided")
            if bits[0] >= 3
            else None
        )
        dense_aot = strided or runtime_tile_aot_function(state.device, 3, kind="dense")
        if dense_aot is not None:
            from ..aot.launch import launch_dense_tile_aot

            output = torch.empty_like(state)
            launch_dense_tile_aot(
                dense_aot,
                state,
                matrix,
                output,
                bits,
                state.numel() // 512,
                strided=strided is not None,
            )
            return output
    return None


def launch_shared_dense_region(
    state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
) -> torch.Tensor:
    n_qubits = state.numel().bit_length() - 1
    bits = tuple(n_qubits - wire - 1 for wire in reversed(qubits))
    output = torch.empty_like(state)
    operands = (tuple(reversed(range(len(bits)))),)
    _launch_runtime_tiles(state, output, matrix, bits, operands, ("unitary",))
    return output


def launch_dense_region(
    state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
) -> torch.Tensor:
    """Apply a precomposed matrix on sorted qubits."""
    offline = try_launch_dense_tile_aot(state, matrix, qubits)
    if offline is not None:
        return offline
    return launch_shared_dense_region(state, matrix, qubits)


def runtime_tile_has_disk_binary(device: torch.device, width: int) -> bool:
    """Probe the exact CUDA tile specialization without compiling or launching."""
    try:
        import triton
        from triton._C.libtriton import get_cache_invalidating_env_vars

        # The binder and disk cache layout are specific to this wheel.
        if (
            triton.__version__ != "3.7.1"
            or triton.knobs.cache.manager_class is not None
            or triton.knobs.compilation.always_compile
            or triton.knobs.runtime.add_stages_inspection_hook is not None
            or triton.knobs.runtime.jit_cache_hook is not None
        ):
            return False
        cache_dir = Path(triton.knobs.cache.dir)
        if not cache_dir.is_dir():
            return False
        # CUDA driver helpers can populate an otherwise empty cache. Avoid
        # deriving a compiler key when a small cache has no runtime tile.
        entries = tuple(islice(cache_dir.iterdir(), 8))
        if len(entries) < 8 and not any(
            (entry / "__grp___apply_runtime_amplitude_tile.json").is_file()
            for entry in entries
        ):
            return False
        kernel = _apply_runtime_amplitude_tile
        device_index = device.index
        if device_index is None:
            return False
        with torch.accelerator.device_index(device_index):
            _, _, target, backend, binder = kernel.device_caches[device_index]
            if target.backend != "cuda":
                return False
            floats = triton.runtime.MockTensor(torch.float32)
            gates = triton.runtime.MockTensor(torch.int32)
            kwargs = {
                "width": width,
                "block": 64,
                "debug": kernel.debug or triton.knobs.runtime.debug,
                "instrumentation_mode": triton.knobs.compilation.instrumentation_mode,
            }
            # Pointer arguments are aligned CUDA allocations. The physical
            # bits and gate count are excluded from specialization.
            bound, specialization, options = binder(
                floats, floats, gates, floats, 0, 1, 2, 1, **kwargs
            )
            options, signature, constants, attrs = kernel._pack_args(
                backend, kwargs, bound, specialization, options
            )
            source = kernel.ASTSource(kernel, signature, constants, attrs)
            key = triton.runtime.cache.get_cache_key(
                source, backend, options, get_cache_invalidating_env_vars()
            )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if not (cache_dir / triton.runtime.cache._base32(digest)).is_dir():
            return False
        name = source.name
        group = (
            triton.runtime.cache.get_cache_manager(digest).get_group(f"{name}.json")
            or {}
        )
        return f"{name}.json" in group and f"{name}.{backend.binary_ext}" in group
    except (
        AttributeError,
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        return False


def runtime_tile_has_reusable_binary(device: torch.device, width: int) -> bool:
    return runtime_tile_aot_function(
        device, width
    ) is not None or runtime_tile_has_disk_binary(device, width)


def launch_amplitude_tile(
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, ...],
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    *,
    runtime_gates: bool = False,
) -> torch.Tensor:
    """Apply a bounded, ordered word of matrices across two or three active qubits."""
    n_qubits = state.numel().bit_length() - 1
    wires = {wire for operands in qubits for wire in operands}
    active = {wire: index for index, wire in enumerate(sorted(wires, reverse=True))}
    bits = tuple(n_qubits - wire - 1 for wire in active)
    operands = tuple(tuple(active[wire] for wire in wires) for wires in qubits)
    output = torch.empty_like(state)
    groups = state.numel() >> len(bits)
    physical_bits = (bits[0], bits[1], bits[2] if len(bits) == 3 else 0)
    state_data = torch.view_as_real(state)
    output_data = torch.view_as_real(output)
    if runtime_gates:
        packed = torch.cat(tuple(matrix.reshape(-1) for matrix in matrices))
        _launch_runtime_tiles(state, output, packed, bits, operands, gate_names)
    else:
        block = min(128, groups)
        _apply_amplitude_tile[(groups // block,)](
            state_data,
            tuple(torch.view_as_real(matrix.contiguous()) for matrix in matrices),
            output_data,
            *physical_bits,
            width=len(bits),
            operations=_tile_operations(len(bits), operands, gate_names),
            block=block,
        )
    return output
