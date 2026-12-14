"""Compare slot and distillation limits for wide static Clifford+T programs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import flagquantum as fq
from flagquantum.compiler.basis_conversion import convert_basis
from flagquantum.core.ir import CircuitIR
from flagquantum.experimental.qec import estimate_surgery_resources


def _adder(bits: int) -> CircuitIR:
    """Ripple carry addition. Wires are carry, little-endian A, B and overflow."""
    c = fq.Circuit(2 * bits + 2)
    for i in range(1, bits + 1):
        c.cx(i, bits + i).cx(i, i - 1).ccx(i - 1, bits + i, i)
    c.cx(bits, 2 * bits + 1)
    for i in reversed(range(1, bits + 1)):
        c.ccx(i - 1, bits + i, i).cx(i, i - 1).cx(i - 1, bits + i)
    return convert_basis(
        c, gates=("h", "cx", "t", "tdg"), max_added_operations=28 * bits
    ).program


def _ising(width: int, steps: int = 4) -> CircuitIR:
    """First-order evolution with pi/4 ZZ and X rotations up to global phase."""
    c = fq.Circuit(width)
    for _ in range(steps):
        for parity in (0, 1):
            for q in range(parity, width - 1, 2):
                c.cx(q, q + 1).t(q + 1).cx(q, q + 1)
        for q in range(width):
            c.h(q).t(q).h(q)
    return c.to_ir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=[100, 1000])
    args = parser.parse_args()
    if args.output.exists() or any(w < 4 or w % 2 for w in args.widths):
        parser.error("provide a new output path and even widths >= 4")
    rows = []
    for width in args.widths:
        for name, ir in (
            ("ripple_carry", _adder(width // 2 - 1)),
            ("ising", _ising(width)),
        ):
            for slots, lanes in ((1, 1), (64, 1), (64, 8)):
                result = estimate_surgery_resources(
                    ir,
                    max_parallel=slots,
                    factory_counts=(8 * lanes, lanes),
                    cycle_ns=1000,
                )
                print(
                    name,
                    width,
                    slots,
                    lanes,
                    result["cycles"],
                    result["physical_qubits"],
                    flush=True,
                )
                rows.append(dict(algorithm=name, **result))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
