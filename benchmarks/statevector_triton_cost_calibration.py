"""Measure warmed Triton statevector launch costs on one CUDA device."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from functools import partial
from statistics import median
from time import perf_counter

import torch
import triton

from flagquantum.simulation.statevector import triton_program as program


def launches(state: torch.Tensor) -> Iterator[tuple[str, int, Callable[[], object]]]:
    n = state.numel().bit_length() - 1
    matrix = torch.eye(2, dtype=state.dtype, device=state.device)
    dense = torch.eye(4, dtype=state.dtype, device=state.device)
    # Sample multiple positions for each number of low address bits (0 to 2).
    for low, wires in enumerate(((1, n // 2, n - 4), (n - 3, n - 2, n - 1))):
        for wire in wires:
            yield "matrix_1q", low, partial(program._launch, state, matrix, (wire,))
    layouts = (
        ((0, 1), (0, n - 4), (n // 2, n - 5)),
        ((0, n - 1), (n // 2, n - 2), (n - 4, n - 3)),
        ((n - 3, n - 2), (n - 3, n - 1), (n - 2, n - 1)),
    )
    for low, pairs in enumerate(layouts):
        for pair in pairs:
            yield "matrix_2q", low, partial(program._launch, state, dense, pair)
            yield (
                "two_local",
                low,
                partial(
                    program._launch_two_local_matrices, state, matrix, matrix, *pair
                ),
            )
            for control, target in (pair, pair[::-1]):
                yield (
                    "rz_cx_ry_cx",
                    low,
                    partial(
                        program._launch_rz_cx_ry_cx,
                        state,
                        matrix,
                        matrix,
                        control,
                        control,
                        target,
                    ),
                )
    for length in range(2, 9):
        for positions in (tuple(range(9)), (0, n - 1, 3, n - 3, 5, n - 5, 7, n - 7, 9)):
            pairs = tuple(
                zip(positions[:length], positions[1 : length + 1], strict=True)
            )
            yield (
                "diagonal_region",
                length,
                partial(
                    program._launch_diagonal_region, state, (dense,) * length, pairs
                ),
            )
            yield (
                "cx_region",
                length,
                partial(program._launch_cx_region, state, pairs, n),
            )
    yield "matrix_product", 0, partial(torch.matmul, matrix, matrix)


def tile_launches(
    state: torch.Tensor,
) -> Iterator[tuple[str, int, Callable[[], object]]]:
    from flagquantum.simulation.kernels.triton.statevector.amplitude_tile import (
        launch_amplitude_tile,
    )

    n = state.numel().bit_length() - 1
    matrix = torch.eye(2, dtype=state.dtype, device=state.device)
    dense = torch.eye(4, dtype=state.dtype, device=state.device)
    for width in (2, 3):
        for low in range(width + 1):
            for high in ((0, 1, 2), (0, n // 2, n - 4)):
                wires = high[: width - low] + tuple(range(n - low, n))
                rotations = tuple((wires[index % width],) for index in range(4))
                pairs = tuple(
                    (wires[index % width], wires[(index + 1) % width])
                    for index in range(8)
                )
                mixed = tuple(
                    rotations[index // 2] if index % 2 == 0 else pairs[index // 2]
                    for index in range(8)
                )
                mixed_names = ("ry", "cx", "rx", "cz", "ry", "rzz", "rx", "cx")
                for label, operands, names in (
                    ("short", mixed[:3], mixed_names[:3]),
                    ("mixed", mixed, mixed_names),
                    ("dense", pairs, ("",) * 8),
                ):
                    # The scheduler's width is the number of distinct active wires.
                    if label == "short" and width == 3:
                        operands = (rotations[0], pairs[1], rotations[2])
                    matrices = tuple(matrix if len(w) == 1 else dense for w in operands)
                    yield (
                        f"tile{width}_{label}",
                        low,
                        partial(
                            launch_amplitude_tile,
                            state,
                            matrices,
                            operands,
                            names,
                            runtime_gates=True,
                        ),
                    )


def dense_launches(
    state: torch.Tensor,
) -> Iterator[tuple[str, int, Callable[[], object]]]:
    from flagquantum.simulation.kernels.triton.statevector.amplitude_tile import (
        launch_dense_region,
    )

    n = state.numel().bit_length() - 1
    for width in (2, 3):
        matrix = torch.eye(1 << width, dtype=state.dtype, device=state.device)
        for low in range(width + 1):
            for high in ((0, 1, 2), (0, n // 2, n - 4)):
                wires = high[: width - low] + tuple(range(n - low, n))
                yield (
                    f"dense{width}",
                    low,
                    partial(launch_dense_region, state, matrix, wires),
                )


def measure(launch: Callable[[], object], device: torch.device, repeats: int) -> float:
    for _ in range(3):
        launch()
    torch.cuda.synchronize(device)
    samples = []
    batch = 16
    for _ in range(repeats):
        started = perf_counter()
        for _ in range(batch):
            launch()
        torch.cuda.synchronize(device)
        samples.append((perf_counter() - started) * 1e6 / batch)
    return median(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--qubits", type=int, nargs="+", default=[24, 25, 26, 27])
    parser.add_argument("--repeats", type=int, default=7)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--tiles-only", action="store_true")
    variants.add_argument("--dense-only", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or args.repeats < 3 or min(args.qubits) < 12:
        parser.error("use a CUDA device, at least three repeats and at least 12 qubits")
    with torch.cuda.device(device), torch.no_grad():
        print(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(device),
                    "torch": torch.__version__,
                    "triton": triton.__version__,
                    "method": "warmed launch wall time, 16 launches per synchronization",
                    "repeats": args.repeats,
                }
            ),
            flush=True,
        )
        for n_qubits in args.qubits:
            state = torch.zeros((1, 2**n_qubits), dtype=torch.complex64, device=device)
            samples: dict[tuple[str, int], list[float]] = {}
            generate = (
                dense_launches
                if args.dense_only
                else tile_launches
                if args.tiles_only
                else launches
            )
            for family, variant, launch in generate(state):
                samples.setdefault((family, variant), []).append(
                    measure(launch, device, args.repeats)
                )
            print(
                json.dumps(
                    {
                        "qubits": n_qubits,
                        "samples_us": {
                            f"{family}/{variant}": values
                            for (family, variant), values in samples.items()
                        },
                    }
                ),
                flush=True,
            )
            del state, launch


if __name__ == "__main__":
    main()
