"""Compile static real Clifford circuits to serial lattice surgery with MWPM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import flagquantum as fq
from examples.qec.surgery_distance import _decode, _extractor, _geometry
from examples.qec.surgery_plan import _lower
from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError

if TYPE_CHECKING:
    import stim


class _Register:
    """Keep absolute measurement indices for check histories and logical signs."""

    def __init__(
        self, width: int, d: int, p: float, *, initialize: bool = True
    ) -> None:
        import stim

        self.d, self.n, self.p = d, d * d, p
        self.aux = width
        self.bridge = range((width + 1) * self.n, (width + 1) * self.n + d)
        self.extract = _extractor(self.bridge.stop, p)
        self.c = stim.Circuit()
        self.count = 0
        self.checks = _geometry(d, "")[0][: self.n - 1]
        self.ids = {(a, frozenset(w)): i for i, (a, w) in enumerate(self.checks)}
        self.history: dict[tuple[int, int], set[int]] = {}
        self.frame = {(q, a): set() for q in range(width + 1) for a in "XZ"}
        if initialize:
            for q in range(width):
                self.prepare(q, "Z")
                self.rounds((q,))

    def prepare(self, q: int, axis: str) -> None:
        data = range(q * self.n, (q + 1) * self.n)
        self.c.append("R" if axis == "Z" else "RX", data)
        self.c.append("X_ERROR" if axis == "Z" else "Z_ERROR", data, self.p)
        for i, (a, _) in enumerate(self.checks):
            self.history.pop((q, i), None)
            if a == axis:
                self.history[q, i] = set()

    def parity(self, bits: set[int], *, observable: bool = False) -> None:
        import stim

        refs = [stim.target_rec(i - self.count) for i in sorted(bits)]
        if observable:
            self.c.append("OBSERVABLE_INCLUDE", refs, 0)
        else:
            self.c.append("DETECTOR", refs)

    def rounds(
        self, blocks: tuple[int, ...], merge: str = "", *, cycles: int | None = None
    ) -> set[int]:
        repetitions = self.d if cycles is None else cycles
        if repetitions < 1 or (merge and repetitions != self.d):
            raise ValueError("positive cycles required and merges need d rounds")
        if merge:
            checks, seams = _geometry(self.d, merge)
            opposite = "X" if merge == "Z" else "Z"
            self.c.append("RX" if opposite == "X" else "R", self.bridge)
            self.c.append(
                "Z_ERROR" if opposite == "X" else "X_ERROR", self.bridge, self.p
            )
        else:
            checks = [
                (axis, tuple(k * self.n + j for j in support))
                for k in range(len(blocks))
                for axis, support in self.checks
            ]
            seams = []
        locations = (*blocks, self.aux + 1)
        local = len(self.checks)
        mapped = []
        for i, (a, w) in enumerate(checks + seams):
            key = (blocks[i // local], i % local) if i < len(checks) else (-1, i)
            data = tuple(locations[j // self.n] * self.n + j % self.n for j in w)
            mapped.append((key, self.extract(a, data)))
        # Only the first round sees a boundary change. Encode subsequent
        # rounds as a Stim loop with identical relative record offsets.
        import stim

        steady = stim.Circuit()
        stride = len(mapped)
        for key, fragment in mapped:
            self.c += fragment
            self.count += 1
            bit = self.count - 1
            if key in self.history:
                self.parity(self.history[key] | {bit})
            self.history[key] = {bit + (repetitions - 1) * stride}
            steady += fragment
            steady.append(
                "DETECTOR", [stim.target_rec(-stride - 1), stim.target_rec(-1)]
            )
        self.c.append("TICK")
        steady.append("TICK")
        self.c += steady * (repetitions - 1)
        self.count += (repetitions - 1) * stride
        seam = set()
        if merge:
            for i in range(len(seams)):
                seam.update(self.history.pop((-1, len(checks) + i)))
            self.c.append("MX" if opposite == "X" else "M", self.bridge, self.p)
            for i, (_, w) in enumerate(checks):
                self.history[blocks[i // local], i % local].update(
                    self.count + j - 3 * self.n for j in w if j >= 3 * self.n
                )
            # The joint conjugate string crosses the first bridge site.
            self.frame[blocks[1], opposite] ^= {self.count}
            self.count += self.d
        return seam

    def edge_change(self, q: int, axis: str) -> set[int]:
        """Product of all same-axis checks relates opposite boundary strings."""
        return set().union(
            *(self.history[q, i] for i, (a, _) in enumerate(self.checks) if a == axis)
        )

    def read(self, q: int, axis: str) -> set[int]:
        start = self.count
        self.c.append(
            "MX" if axis == "X" else "M", range(q * self.n, (q + 1) * self.n), self.p
        )
        self.count += self.n
        for i, (a, w) in enumerate(self.checks):
            if a == axis:
                self.parity(self.history[q, i] | {start + j for j in w})
        stride = self.d if axis == "X" else 1
        return {start + i * stride for i in range(self.d)} ^ self.frame[q, axis]

    def cx(self, control: int, target: int) -> None:
        aux = self.aux
        blocks = (control, aux, target)
        self.prepare(aux, "X")
        self.frame[aux, "X"] = set()
        self.frame[aux, "Z"] = set()
        self.rounds((aux,))
        z = self.edge_change(control, "Z")
        x = self.edge_change(target, "X")
        z ^= self.rounds(blocks, "Z")
        self.rounds(blocks)
        x ^= self.rounds(blocks, "X")
        self.rounds(blocks)
        self.frame[target, "Z"] ^= z ^ self.frame[control, "Z"] ^ self.read(aux, "Z")
        self.frame[control, "X"] ^= x ^ self.frame[target, "X"] ^ self.frame[aux, "X"]

    def single(self, q: int, name: str) -> None:
        d = self.d
        base = q * self.n
        if name == "h":
            self.c.append("H", range(base, base + self.n))
            self.c.append("DEPOLARIZE1", range(base, base + self.n), self.p)

            # Relabel a clockwise quarter turn with noiseless permutations.
            def rotate(j: int) -> int:
                return (j % d) * d + d - 1 - j // d

            old = {}
            for i, (a, w) in enumerate(self.checks):
                key = ("Z" if a == "X" else "X", frozenset(map(rotate, w)))
                old[self.ids[key]] = self.history[q, i]
            for i, bits in old.items():
                self.history[q, i] = bits
            for j in range(self.n):
                cycle = [j]
                while rotate(cycle[-1]) != j:
                    cycle.append(rotate(cycle[-1]))
                if j == min(cycle):
                    for k in cycle[1:]:
                        self.c.append("SWAP", [base + j, base + k])
            self.frame[q, "Z"], self.frame[q, "X"] = (
                self.frame[q, "X"],
                self.frame[q, "Z"] ^ self.edge_change(q, "X"),
            )
        else:
            if name in ("x", "y"):
                self.c.append("X", range(base, base + self.n, d))
            if name in ("z", "y"):
                self.c.append("Z", range(base, base + d))
        self.rounds((q,))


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
