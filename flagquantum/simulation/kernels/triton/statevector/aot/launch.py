"""Pack kernel operands and submit on the current CUDA stream."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from typing import Any

from .catalog import (
    _ARTIFACTS,
    _FACTOR_SHARED,
    BLOCK,
    EXPANSION_BLOCK,
    FACTOR_QUAD_BLOCK,
    FACTOR_TRIPLE_BLOCK,
    FACTOR_TRIPLE_SHARED,
    PRODUCT_BLOCK,
    THREADS,
    WIDE_MATRIX_BLOCK,
    WideArtifactKind,
)


@lru_cache(maxsize=1)
def _driver() -> Any:
    driver = ct.CDLL("libcuda.so.1")
    ptr = ct.c_void_p
    driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ptr)]
    driver.cuModuleLoadData.argtypes = [ct.POINTER(ptr), ct.c_char_p]
    driver.cuModuleGetFunction.argtypes = [ct.POINTER(ptr), ptr, ct.c_char_p]
    driver.cuModuleUnload.argtypes = [ptr]
    driver.cuLaunchKernel.argtypes = [
        ptr,
        *([ct.c_uint] * 7),
        ptr,
        ct.POINTER(ptr),
        ptr,
    ]
    return driver


def pack_quad_bits(bits: tuple[int, ...]) -> tuple[int, ...]:
    ordered = tuple(sorted(bits))
    return tuple(
        sum(bit << (5 * index) for index, bit in enumerate(block))
        for block in (bits[:4], bits[4:], ordered[:4], ordered[4:])
    )


def pack_factor_bits(bits: tuple[int, ...]) -> tuple[int, int]:
    """Pack six five-bit positions into each of two runtime scalars."""
    factor_bits = sum(bit << (5 * index) for index, bit in enumerate(bits))
    ordered_bits = sum(bit << (5 * index) for index, bit in enumerate(sorted(bits)))
    return factor_bits, ordered_bits


def _path_operands(
    kind: WideArtifactKind,
    matrices: tuple[torch.Tensor, ...],
    bits: tuple[int, ...],
    size: int,
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
    """Map two ordered four-qubit groups to the canonical tile axes."""
    width = 4 if kind == "factor-ring" else 3
    if (
        len(bits) != 4 * width
        or len(matrices) != 2 * width
        or len(set(bits)) != 8
        or min(bits) < 0
        or max(bits) >= size.bit_length() - 1
        or size % (256 * FACTOR_QUAD_BLOCK)
    ):
        raise ValueError("Invalid eight-wire tile layout")
    operands = list(matrices)
    paths = []
    for start in (0, width):
        pairs = [bits[2 * i : 2 * i + 2] for i in range(start, start + width)]
        first, middle, last = pairs[:3]
        b, c = middle if middle[0] in first else middle[::-1]
        if b not in first:
            raise ValueError("Disconnected path")
        a = first[1 - first.index(b)]
        edges: tuple[tuple[int, int], ...]
        if kind == "factor-star" or (kind == "factor-mixed" and start == 0):
            d = last[1] if last[0] == b else last[0]
            path = (b, a, c, d)
            edges = ((b, a), (b, c), (b, d))
        else:
            d = last[1] if last[0] == c else last[0]
            path = (a, b, c, d)
            edges = ((a, b), (b, c), (c, d))
            if width == 4:
                edges += ((d, a),)
        paths.append(path)
        for i, (pair, edge) in enumerate(zip(pairs, edges, strict=True), start):
            if pair == edge:
                continue
            if pair != edge[::-1]:
                raise ValueError("Unexpected edge in four-wire tile")
            operands[i] = _reverse_pair(matrices[i])
    return tuple(operands), paths[1] + paths[0]


def _reverse_pair(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).contiguous().view(4, 4)


def _bridge_operands(
    matrices: tuple[torch.Tensor, ...], bits: tuple[int, ...], size: int
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
    """Place the connecting gates on the middle two bits of each nibble."""
    if (
        len(bits) != 12
        or len(matrices) != 6
        or len(set(bits[:8])) != 8
        or min(bits) < 0
        or max(bits) >= size.bit_length() - 1
        or size % (256 * FACTOR_QUAD_BLOCK)
    ):
        raise ValueError("Invalid eight-wire bridge layout")
    order = list(bits[:8])
    operands = list(matrices)
    for i, wire in enumerate(bits[8:]):
        start = 2 * i
        if wire not in bits[start : start + 2]:
            raise ValueError("Bridge gate must connect the two preceding pairs")
        if order[start + 1 - i % 2] != wire:
            order[start], order[start + 1] = order[start + 1], order[start]
            operands[i] = _reverse_pair(matrices[i])
    return tuple(operands), tuple(order)


def launch_wide_matrix_aot(
    function: ct.c_void_p,
    kind: WideArtifactKind,
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, ...],
    bits: tuple[int, ...],
) -> torch.Tensor:
    size = state.numel()
    output = torch.empty_like(state)
    if kind in {"phase-rotation", "parity-phases", "staggered"}:
        groups = (
            size
            // {
                "phase-rotation": 512,
                "parity-phases": 256,
                "staggered": 256 * FACTOR_QUAD_BLOCK,
            }[kind]
        )
        _launch(
            function,
            (state, *matrices, output),
            bits,
            groups,
            THREADS,
            shared_bytes=_FACTOR_SHARED.get(kind, 0),
        )
    elif kind in {"matrix1", "matrix2"}:
        launch_small_matrix_aot(function, state, matrices[0], output, bits)
    elif kind in (
        "factor-bridge",
        "factor-chain",
        "factor-star",
        "factor-mixed",
        "factor-ring",
    ):
        if kind == "factor-bridge":
            operands, order = _bridge_operands(matrices, bits, size)
        else:
            operands, order = _path_operands(kind, matrices, bits, size)
        _launch(
            function,
            (state, *operands, output),
            pack_quad_bits(order),
            size // (256 * FACTOR_QUAD_BLOCK),
            THREADS,
            shared_bytes=_FACTOR_SHARED[kind],
        )
    elif kind == "factor-quad":
        groups = size // 256
        _launch(
            function,
            (state, *matrices, output),
            (groups, *pack_quad_bits(bits)),
            groups // FACTOR_QUAD_BLOCK,
            THREADS,
            shared_bytes=_FACTOR_SHARED[kind],
        )
    elif kind == "factor-triple":
        groups = size // 64
        _launch(
            function,
            (state, *matrices, output),
            (groups, *pack_factor_bits(bits)),
            groups // FACTOR_TRIPLE_BLOCK,
            THREADS,
            shared_bytes=FACTOR_TRIPLE_SHARED,
        )
    else:
        groups = size >> (
            4 if kind == "factor-pair" else 2 if kind == "grouped-matrix" else 0
        )
        wide_scalar = kind in {"wide-matrix1", "wide-matrix2"}
        scalars = (groups, bits[0], 0) if kind == "wide-matrix1" else (groups, *bits)
        _launch(
            function,
            (state, *matrices, output),
            scalars,
            groups // WIDE_MATRIX_BLOCK,
            _ARTIFACTS[kind][2],
            first_scalar_int64=wide_scalar,
        )
    return output


def launch_indexed_product_aot(
    function: int,
    left: torch.Tensor,
    right: torch.Tensor,
    index_map: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    size = 1 << n_qubits
    state = torch.empty((1, size), dtype=left.dtype, device=left.device)
    stream = torch.get_device_module(left.device).current_stream(left.device)
    for operand in (left, right, index_map):
        operand.record_stream(stream)
    _launch(
        ct.c_void_p(function),
        (left, right, index_map, state),
        (n_qubits // 2,),
        size // PRODUCT_BLOCK,
        _ARTIFACTS["product-prefix"][2],
    )
    return state


def launch_product_expansion_aot(
    function: int,
    compact: torch.Tensor,
    index_map: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    size = 1 << n_qubits
    state = torch.empty((1, size), dtype=compact.dtype, device=compact.device)
    index_map.record_stream(
        torch.get_device_module(compact.device).current_stream(compact.device)
    )
    _launch(
        ct.c_void_p(function),
        (compact, index_map, state),
        (n_qubits // 2,),
        size // EXPANSION_BLOCK,
        _ARTIFACTS["product-expansion"][2],
    )
    return state


def launch_small_matrix_aot(
    function: ct.c_void_p,
    state: torch.Tensor,
    matrix: torch.Tensor,
    output: torch.Tensor,
    bits: tuple[int, ...],
) -> None:
    size = state.numel()
    first, second = bits if len(bits) == 2 else (bits[0], 0)
    threads = _ARTIFACTS["matrix1" if len(bits) == 1 else "matrix2"][2]
    _launch(
        function,
        (state, matrix, output),
        (size, first, second),
        (size + BLOCK - 1) // BLOCK,
        threads,
    )


def launch_runtime_tile_aot(
    function: ct.c_void_p,
    state: torch.Tensor,
    matrix: torch.Tensor,
    gates: torch.Tensor,
    output: torch.Tensor,
    bits: tuple[int, ...],
    length: int,
    grid: int,
) -> None:
    _launch(function, (state, matrix, gates, output), (*bits, length), grid, THREADS)


def launch_dense_tile_aot(
    function: ct.c_void_p,
    state: torch.Tensor,
    matrix: torch.Tensor,
    output: torch.Tensor,
    bits: tuple[int, ...],
    grid: int,
    *,
    strided: bool = False,
) -> None:
    threads = _ARTIFACTS["strided"][2] if strided else THREADS
    _launch(function, (state, matrix, output), bits, grid, threads)


def launch_inplace_tile_aot(
    function: ct.c_void_p,
    state: torch.Tensor,
    matrix: torch.Tensor,
    bits: tuple[int, ...],
    grid: int,
    *,
    kind: Literal["inplace", "inplace-strided"],
) -> None:
    _launch(function, (state, matrix), bits, grid, _ARTIFACTS[kind][2])


def _launch(
    function: ct.c_void_p,
    tensors: tuple[torch.Tensor, ...],
    scalar_arguments: tuple[int, ...],
    grid: int,
    threads: int,
    *,
    first_scalar_int64: bool = False,
    shared_bytes: int = 0,
) -> None:
    arguments = (
        *(ct.c_uint64(tensor.data_ptr()) for tensor in tensors),
        *(
            ct.c_int64(value) if first_scalar_int64 and i == 0 else ct.c_int32(value)
            for i, value in enumerate(scalar_arguments)
        ),
        ct.c_uint64(0),
        ct.c_uint64(0),
    )
    params = (ct.c_void_p * len(arguments))(
        *(ct.addressof(argument) for argument in arguments)
    )
    device = tensors[0].device
    with torch.get_device_module(device).device(device):
        stream = torch.get_device_module(device).current_stream(device)
        _submit(function, grid, threads, shared_bytes, stream.cuda_stream, params)
        for tensor in tensors:
            tensor.record_stream(stream)


def _submit(
    function: ct.c_void_p,
    grid: int,
    threads: int,
    shared_bytes: int,
    stream: int,
    params: ct.Array[ct.c_void_p],
) -> None:
    status = _driver().cuLaunchKernel(
        function,
        grid,
        1,
        1,
        threads,
        1,
        1,
        shared_bytes,
        stream,
        params,
        None,
    )
    if status:
        raise RuntimeError(
            f"offline Triton CUDA tile launch failed with status {status}"
        )
