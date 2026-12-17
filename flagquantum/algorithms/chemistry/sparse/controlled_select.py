"""Controlled one-body SELECT from Lee et al., arXiv:2011.03494, Fig. 13."""

from dataclasses import dataclass

from flagquantum.algorithms.primitives.multiplexers import SelectedMajoranaFermion
from flagquantum.circuit import Circuit
from flagquantum.compiler.registers.bits.bitwise import _validate_wires
from flagquantum.compiler.resource_analysis.component_ranges import record_call
from flagquantum.core.ir.circuit import CircuitIR, Instruction


@dataclass(frozen=True, kw_only=True)
class ControlledSelect:
    """Bind the signed Y/S/Z/X traversal on a full spin-orbital address space.

    The two MSB-first orbital words share a low spin bit. The sign Z acts
    even when control is zero. Supply clean workspace (parity first) and
    disposable classical slots shared by the two traversals.
    """

    control: int
    sign: int
    p: tuple[int, ...]
    q: tuple[int, ...]
    spin: int
    target: tuple[int, ...]
    workspace: tuple[int, ...]
    classical_bits: tuple[int, ...]

    def append_to(self, circuit: Circuit) -> Circuit:
        """Validate and emit both traversals before mutating the circuit."""
        ports = {
            "control": (self.control,),
            "sign": (self.sign,),
            "p": self.p,
            "q": self.q,
            "spin": (self.spin,),
            "target": self.target,
        }
        qubits = tuple(q for word in ports.values() for q in word) + self.workspace
        _validate_wires(qubits)
        if max(qubits) >= circuit.n_qubits:
            raise ValueError("Controlled SELECT exceeds circuit width")
        if (
            not self.p
            or len(self.p) != len(self.q)
            or len(self.target) != 2 << len(self.p)
        ):
            raise ValueError(
                "Use equal positive orbital widths and a full spin-orbital target"
            )

        def traversal(word: tuple[int, ...], pauli: str) -> tuple[Instruction, ...]:
            return SelectedMajoranaFermion.make_bounded_on(
                selection=(*word, self.spin),
                target=self.target,
                control=(self.control,),
                target_gate=pauli,
                workspace=self.workspace,
                classical_bits=self.classical_bits,
            ).emit()

        instructions = record_call(
            "ControlledSelect",
            ports,
            (
                (
                    "MajoranaY",
                    ("control", "p", "spin", "target"),
                    traversal(self.p, "Y"),
                ),
                ("S", ("control",), (Instruction("s", (self.control,)),)),
                ("Z", ("sign",), (Instruction("z", (self.sign,)),)),
                (
                    "MajoranaX",
                    ("control", "q", "spin", "target"),
                    traversal(self.q, "X"),
                ),
            ),
        )
        return circuit.compose(
            CircuitIR(
                circuit.n_qubits, instructions, metadata={"batch_size": circuit.bsz}
            )
        )
