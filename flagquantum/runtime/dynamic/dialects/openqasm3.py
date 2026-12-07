"""Standard OpenQASM 3 dynamic dialect implementation."""

from collections.abc import Iterable, Iterator
from itertools import groupby
from typing import Any

from flagquantum.core.classical.dataflow import parse_classical_xor
from flagquantum.core.ir.circuit import Instruction
from flagquantum.dynamic import DynamicCircuit

from .._conditions import (
    classical_width as _classical_width,
)
from .._conditions import (
    instruction_condition_clauses as _instruction_condition_clauses,
)


def export_dynamic_qasm3(circuit: DynamicCircuit) -> str:
    """Export the supported dynamic subset to OpenQASM 3."""

    if not isinstance(circuit, DynamicCircuit):
        raise TypeError("dynamic QASM export requires DynamicCircuit")
    lines = _dynamic_qasm3_lines(
        circuit._instructions,
        n_qubits=circuit.n_qubits,
        classical_width=_classical_width(circuit),
    )
    return "\n".join(lines) + "\n"


def _dynamic_qasm3_lines(
    instructions: Iterable[Instruction],
    *,
    n_qubits: int,
    classical_width: int,
) -> list[str]:
    lines = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{n_qubits}] q;",
        *([f"bit[{classical_width}] c;"] if classical_width else []),
    ]
    for group, rows in groupby(_statements(instructions), key=lambda row: row[0]):
        if group is None:
            lines.extend(
                (
                    statement
                    if expression is None
                    else f"if ({expression}) {{ {statement} }}"
                )
                for _, statement, expression in rows
            )
        else:
            # A compiler-owned block contains gates that read the same predicate.
            # No statement in this block can change it before the branch joins.
            lines.append(f"if ({group[1]}) {{")
            lines.extend(f"  {statement}" for _, statement, _ in rows)
            lines.append("}")
    return lines


def _statements(
    instructions: Iterable[Instruction],
) -> Iterator[tuple[tuple[int, str] | None, str, str | None]]:
    for instruction in instructions:
        wire_text = ", ".join(f"q[{wire}]" for wire in instruction.wires)
        if instruction.name == "classical_xor":
            operation = parse_classical_xor(instruction)
            terms = [f"c[{bit}]" for bit in operation.sources]
            if operation.constant:
                terms.append("true")
            xor_expression = " ^ ".join(terms) or "false"
            statement = f"c[{operation.target}] = {xor_expression};"
        elif instruction.name == "measure":
            bit = int(instruction.metadata["classical_bit"])
            statement = f"c[{bit}] = measure {wire_text};"
        elif instruction.name == "reset":
            statement = f"reset {wire_text};"
        else:
            params = ""
            if instruction.params:
                params = (
                    "("
                    + ", ".join(str(value) for value in instruction.params.values())
                    + ")"
                )
            statement = f"{instruction.name}{params} {wire_text};"
        clauses = _instruction_condition_clauses(instruction)
        expression = None
        if clauses:
            # Each clause is one conjunction and the program fires on any of them.
            # A single clause is written bare so that the one-conjunction export
            # stays exactly the text it was before a disjunction was expressible.
            texts = [
                " && ".join(
                    f"c[{bit}] == {'true' if value else 'false'}"
                    for bit, value in clause
                )
                for clause in clauses
            ]
            expression = (
                texts[0]
                if len(texts) == 1
                else " || ".join(f"({text})" for text in texts)
            )
        anchor = instruction.metadata.get("routing_branch_anchor")
        group = (
            (anchor, expression)
            if type(anchor) is int
            and expression is not None
            and instruction.name not in {"classical_xor", "measure", "reset"}
            else None
        )
        yield group, statement, expression


def export_dynamic_qasm3_for_backend(circuit: DynamicCircuit, backend: Any) -> str:
    """Export using the backend-declared dynamic OpenQASM dialect."""

    dialect = getattr(backend, "dynamic_dialect", None) or "openqasm3"
    if dialect == "openqasm3":
        return export_dynamic_qasm3(circuit)
    if dialect == "braket_iqm":
        from .braket_iqm import (
            export_braket_iqm_dynamic_qasm3,
            iqm_qubit_groups,
        )

        return export_braket_iqm_dynamic_qasm3(
            circuit,
            qubit_groups=iqm_qubit_groups(backend),
        )
    raise ValueError(f"unsupported_dynamic_dialect:{dialect}")


__all__ = ("export_dynamic_qasm3", "export_dynamic_qasm3_for_backend")
