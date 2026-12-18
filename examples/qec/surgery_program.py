"""Compile static real Clifford circuits to serial lattice surgery with MWPM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import flagquantum as fq
from examples.qec.surgery_distance import _decode
from examples.qec.surgery_plan import _lower
from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.execution.program import _Register as _Register

if TYPE_CHECKING:
    import stim


def _compile_program(
    source: object, word: str, d: int, p: float
) -> tuple[stim.Circuit, int]:
    import stim

    ir, _ = _lower(ensure_circuit_ir(source))
    if type(d) is not int or d < 3 or d % 2 == 0 or not 0 <= p < 0.5:
        raise ValueError("require odd distance >=3 and noise in [0,0.5)")
    if len(word) != ir.n_wires or set(word) - set("IXZ") or not set(word) & set("XZ"):
        raise ValueError("choose one nontrivial IXZ word in wire order")
    ideal = stim.TableauSimulator()
    ideal.set_num_qubits(ir.n_wires)
    for op in ir:
        if op.name not in ("i", "x", "y", "z", "h", "cx"):
            raise CapabilityError(
                f"MWPM surgery does not support lowered gate {op.name}"
            )
        ideal.do(stim.CircuitInstruction(op.name.upper(), op.wires))
    sign = ideal.peek_observable_expectation(stim.PauliString(word))
    if not sign:
        raise CapabilityError("expected a deterministic output parity")
    reg = _Register(ir.n_wires, d, p)
    for op in ir:
        if op.name == "cx":
            reg.cx(*op.wires)
        else:
            reg.single(op.wires[0], op.name)
    parity = set()
    for q, axis in enumerate(word):
        if axis != "I":
            parity ^= reg.read(q, axis)
    reg.parity(parity, observable=True)
    # Stim reports deviations from a reference shot. Verify the absolute
    # logical sign before decoding so a systematic sign error cannot disappear.
    ideal_circuit = reg.c.without_noise()
    _, obs = ideal_circuit.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=ideal_circuit.reference_sample()[None, :],
        separate_observables=True,
    )
    if bool(obs[0, 0]) != (sign < 0):
        raise RuntimeError("physical reference parity disagrees with logical program")
    return reg.c, sign


def main() -> None:
    """Compile a source IR or rebuild the source from a saved protocol plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ir", type=Path)
    group.add_argument("--plan", type=Path)
    parser.add_argument("--observable", default="XXX")
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--noise", type=float, default=0.002)
    parser.add_argument("--shots", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if not 0 < args.noise < 0.5 or args.shots < 1 or not 0 <= args.seed < 2**64:
        parser.error(
            "require positive shots, noise in (0,0.5) and an unsigned 64-bit seed"
        )
    path = args.ir or args.plan
    if path:
        data = json.loads(path.read_text(encoding="utf-8"))
        source = CircuitIR.from_dict(data["source"] if args.plan else data)
    else:
        source = fq.Circuit(3).h(0).cx(0, 1).cx(1, 2).to_ir()
    c, sign = _compile_program(source, args.observable, args.distance, args.noise)
    result = _decode(c, args.shots, args.seed, decompose=True)
    if args.export:
        with args.export.open("x", encoding="utf-8") as stream:
            c.to_file(stream)
    print(
        json.dumps(
            dict(
                distance=args.distance,
                observable=args.observable,
                expected_sign=sign,
                noise=args.noise,
                decoder="sparse_blossom",
                source=source.to_dict(),
                scope="Serial surgery with graph decomposition for matching only. No factory, routing or idle noise. Ideal Pauli gates and patch permutations.",
                **result,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
