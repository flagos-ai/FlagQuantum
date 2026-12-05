"""Run python -m examples.algorithms.classical_on_each_values.

Expected: six Clifford instructions, zero T/measurements/work, four declared
wires including a middle spectator; model peak three logical wires.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

import flagquantum as fq
from flagquantum.compiler.registers.bits.on_each import on_each_word_program
from flagquantum.compiler.registers.component_gate_function import bit_gate_function
from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.core.types.signatures import Signature
from flagquantum.simulation.classical.components.on_each import on_each_classical_value
from flagquantum.simulation.classical.components.registers import (
    bind_integer_register_values,
)
from flagquantum.simulation.classical.control.pauli_values import (
    x_classical_value,
    z_basis_phase,
)
from flagquantum.simulation.encoding.integer_encoding import (
    integer_from_bits,
    integer_to_bits,
)


@dataclass(frozen=True)
class EachBitXZ:
    inverse: bool = False

    def append_to(self, circuit: fq.Circuit) -> fq.Circuit:
        kinds = ("z", "x") if self.inverse else ("x", "z")
        child = bit_gate_function(
            "bit_xz",
            tuple(Signature.build(q=1)),
            CircuitIR(1, tuple(Instruction(kind, (0,)) for kind in kinds)),
        )
        record = on_each_word_program(3, child)
        bound = bind_register_program(record, ((0, 2, 3),))
        return circuit.compose(CircuitIR(circuit.n_qubits, bound.circuit.instructions))


def bit_xz(value: object, *, inverse: bool = False) -> tuple[object, complex]:
    """Evaluate the complete single-bit X/Z child with its resolved phase."""
    assert isinstance(value, (int, np.integer))
    output = x_classical_value(value)
    phase = z_basis_phase(value if inverse else output)
    return output, 1.0 * phase


def evaluate_word(
    value: object, width: int, *, inverse: bool = False
) -> tuple[int, complex]:
    def validate(word: object) -> None:
        bind_integer_register_values("q", {"q": word}, width)

    return on_each_classical_value(
        value,
        width,
        lambda word: integer_to_bits(word, width),
        lambda bits: integer_from_bits(bits, width),
        lambda bit: bit_xz(bit, inverse=inverse),
        validate,
    )


def main() -> None:
    grid = torch.arange(1, 17, dtype=torch.float64)
    weights = torch.complex(grid, 3 * grid - 5)
    weights /= weights.norm()
    initial = torch.zeros(16, dtype=torch.complex128)
    expected = torch.zeros_like(initial)
    for word, spectator in product(range(8), (0, 1)):
        output, phase = evaluate_word(word, 3)
        before = ((word >> 2) << 3) | (spectator << 2) | (word & 3)
        after = ((output >> 2) << 3) | (spectator << 2) | (output & 3)
        initial[before] = weights[(word << 1) | spectator]
        expected[after] = phase * initial[before]
    circuit = fq.Circuit(4, inputs=initial, dtype=torch.complex128)
    circuit.append(EachBitXZ())
    torch.testing.assert_close(circuit.state().flatten(), expected, rtol=0, atol=2e-12)
    counts = Counter(g.name for g in circuit.to_ir().instructions)
    assert counts == {"x": 3, "z": 3}
    circuit.append(EachBitXZ(inverse=True))
    torch.testing.assert_close(circuit.state().flatten(), initial, rtol=0, atol=2e-12)
    print("Split/bitwise child/Join values and phases preserve full complex amplitudes")
    print("Emitted: 6 Clifford, 0 T, 0 measurements, 0 work, 4 declared wires")
    print("Model: 6 Clifford, 3 peak logical wires; spectator excluded")


if __name__ == "__main__":
    main()
