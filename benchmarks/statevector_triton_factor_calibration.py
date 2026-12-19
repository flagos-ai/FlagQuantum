"""Measure statevector launch costs on an idle CUDA GPU with bundled kernels."""

import argparse
import json
from functools import partial
from random import Random
from statistics import median

import torch
import triton

import flagquantum.simulation.kernels.triton.statevector.aot.launch as cuda_launch
import flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot as aot
import flagquantum.simulation.statevector.triton.program as program
from benchmarks.statevector_triton_cost_calibration import measure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qubits", type=int, choices=range(22, 32))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    n = args.qubits
    device = torch.device(args.device)
    one, two = ("wide-matrix1", "wide-matrix2") if n > 30 else ("matrix1", "matrix2")
    variants = (
        one,
        two,
        "grouped-matrix",
        "factor-pair",
        "factor-triple",
        "factor-quad",
    )
    with torch.cuda.device(device), torch.no_grad():
        if torch.cuda.mem_get_info(device)[0] < 2 * (8 << n):
            raise RuntimeError("requires room for two complex64 statevectors")
        functions = aot.wide_matrix_aot_functions(device, variants)
        if functions is None:
            raise RuntimeError("requires the complete wide-matrices bundle")
        state = torch.zeros((1, 1 << n), dtype=torch.complex64, device=device)
        state[0, 0] = 1
        unary = torch.tensor(
            [[0.8, -0.6], [0.6, 0.8]], dtype=state.dtype, device=device
        )
        dense = torch.kron(unary, unary)
        rng = Random(479 + n)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        timings = {}

        def record(name, low, bits, launch):
            for _ in range(2):
                launch()
            torch.cuda.synchronize()
            samples = []
            for _ in range(7):
                start.record()
                for _ in range(2):
                    launch()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 500)
            timings.setdefault((name, low), []).append(median(samples))
            print(
                json.dumps(
                    {
                        "gpu": torch.cuda.get_device_name(device),
                        "qubits": n,
                        "family": name,
                        "low": low,
                        "physical_bits": bits,
                        "median_us": median(samples),
                    }
                ),
                flush=True,
            )

        product_us = measure(lambda: unary @ unary, device, 7)
        layouts = (
            ((3,), (n - 1,), (n // 2,)),
            ((0,), (1,), (2,)),
        )
        for low, layouts_for_count in enumerate(layouts):
            for bits in layouts_for_count:
                record(
                    "matrix_1q",
                    low,
                    bits,
                    partial(
                        cuda_launch.launch_wide_matrix_aot,
                        functions[one],
                        one,
                        state,
                        (unary,),
                        bits,
                    ),
                )
        layouts = (
            ((3, 4), (n - 1, n - 2), (7, n // 2)),
            ((0, 4), (1, n - 1), (2, 3)),
            ((0, 1), (0, 2), (1, 2)),
        )
        for low, layouts_for_count in enumerate(layouts):
            for bits in layouts_for_count:
                kind = "grouped-matrix" if low == 0 else two
                wires = tuple(n - 1 - bit for bit in bits)
                record(
                    "matrix_2q",
                    low,
                    bits,
                    partial(
                        cuda_launch.launch_wide_matrix_aot,
                        functions[kind],
                        kind,
                        state,
                        (dense,),
                        bits,
                    ),
                )
                record(
                    "two_local",
                    low,
                    bits,
                    partial(
                        program._launch_two_local_matrices, state, unary, unary, *wires
                    ),
                )
        for kind, count, buckets in (
            ("factor-pair", 2, 3),
            ("factor-triple", 3, 4),
            ("factor-quad", 4, 2),
        ):
            for low in range(buckets):
                for _ in range(3):
                    # Eight-wire buckets count active low bits. Four- and six-wire
                    # buckets count the consecutive active bits from bit zero.
                    min_high = 3 if kind == "factor-quad" else low + 1
                    high = rng.sample(range(min_high, n), count * 2 - low)
                    bits = list(range(low)) + high
                    rng.shuffle(bits)
                    packed = tuple(bits)
                    record(
                        kind,
                        low,
                        packed,
                        partial(
                            cuda_launch.launch_wide_matrix_aot,
                            functions[kind],
                            kind,
                            state,
                            (dense,) * count,
                            packed,
                        ),
                    )

        print(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(device),
                    "torch": torch.__version__,
                    "triton": triton.__version__,
                    "qubits": n,
                    "matrix_product": round(product_us),
                    "median_by_layout_us": {
                        family.replace("-", "_"): [
                            round(median(timings[family, low])) for low in range(count)
                        ]
                        for family, count in (
                            ("matrix_1q", 2),
                            ("matrix_2q", 3),
                            ("two_local", 3),
                            ("factor-pair", 3),
                            ("factor-triple", 4),
                            ("factor-quad", 2),
                        )
                    },
                }
            )
        )


if __name__ == "__main__":
    main()
