"""Canonical OpenQASM 3 rendering for dynamic instruction artifacts."""

from collections.abc import Iterable, Iterator
from itertools import groupby

from ..classical.control import instruction_condition_clauses
from ..classical.dataflow import parse_classical_xor
from ..ir.circuit import Instruction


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
        clauses = instruction_condition_clauses(instruction)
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
