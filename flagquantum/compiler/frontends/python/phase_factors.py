"""Adapt native phase syntax and predicate storage to shared Boolean factors."""

from __future__ import annotations

import ast
from collections.abc import Callable
from typing import TYPE_CHECKING, NoReturn

from flagquantum.compiler.construction.semantics import _phase_factors
from flagquantum.compiler.construction.semantics._phase_factors import Cube
from flagquantum.compiler.construction.semantics._phase_polynomial import (
    MAX_PHASE_INPUT_BITS,
    Location,
    Polynomial,
    expand_phase,
)
from flagquantum.compiler.construction.semantics._sparse_predicate import (
    sparse_predicate,
)
from flagquantum.compiler.construction.semantics.numeric_expression import (
    WordExpression,
)
from flagquantum.compiler.construction.verification.register_profile import (
    register_type,
    register_width,
)
from flagquantum.compiler.frontends._structured.model import Operation, Value, ValueId
from flagquantum.compiler.frontends.python.python import _error

if TYPE_CHECKING:
    from flagquantum.compiler.frontends.python.program import _Body


def expand_factored_phase(
    owner: _Body,
    expression: ast.expr,
    quantum_word: Callable[[ast.expr], tuple[Location, ...] | None],
    number: Callable[[ast.expr], float],
    operator: Callable[[ast.expr], str],
    children: Callable[[ast.expr], tuple[ast.expr, ...]],
    fail: Callable[[ast.expr, str, str], NoReturn],
) -> tuple[Polynomial, tuple[Location, ...], tuple[tuple[Cube, Value], ...]] | None:
    placeholders: dict[ast.expr, int] = {}

    def replace(node: ast.expr, operands: tuple[ast.expr, ...]) -> ast.expr:
        if isinstance(node, ast.BinOp):
            return ast.copy_location(
                ast.BinOp(left=operands[0], op=node.op, right=operands[1]), node
            )
        if isinstance(node, ast.UnaryOp):
            return ast.copy_location(ast.UnaryOp(op=node.op, operand=operands[0]), node)
        if isinstance(node, ast.Compare):
            return ast.copy_location(
                ast.Compare(
                    left=operands[0], ops=node.ops, comparators=list(operands[1:])
                ),
                node,
            )
        return node

    def marker(node: ast.expr, index: int) -> ast.expr:
        result = ast.copy_location(
            ast.Name(id=f"phase_factor_{index}", ctx=ast.Load()), node
        )
        placeholders[result] = index
        return result

    factored, factors = _phase_factors.preserve_factors(
        expression,
        quantum_word,
        operator_of=operator,
        operands_of=children,
        replace_operands=replace,
        make_factor=marker,
    )
    if not factors:
        return None
    values = tuple(
        Value(ValueId(owner.name, owner.counter + i), register_type(1))
        for i in range(len(factors))
    )

    def word(node: ast.expr) -> tuple[Location, ...] | None:
        if node in placeholders:
            return ((values[placeholders[node]], 0),)
        return quantum_word(node)

    polynomial, reads = expand_phase(
        factored, word, number, operator_of=operator, operands_of=children, fail=fail
    )
    physical = {location for factor in factors for location, _ in factor} | {
        location for location in reads if location[0] not in values
    }
    if len(physical) > MAX_PHASE_INPUT_BITS:
        fail(expression, "budget.phase", "phase exceeds 24 quantum input bits")
    owner.counter += len(factors)
    return polynomial, reads, tuple(zip(factors, values, strict=True))


def emit_factor(owner: _Body, statement: ast.Call, factor: Cube, value: Value) -> None:
    owners = tuple(dict.fromkeys(register for (register, _), _ in factor))
    widths = {
        f"owner{index}": register_width(register)
        for index, register in enumerate(owners)
    }
    predicates: list[ast.expr] = []
    for index, register in enumerate(owners):
        mask = sum(1 << bit for (source, bit), _ in factor if source == register)
        expected = sum(
            1 << bit
            for (source, bit), positive in factor
            if source == register and positive
        )
        predicates.append(
            ast.Compare(
                left=ast.BinOp(
                    left=ast.Name(id=f"owner{index}", ctx=ast.Load()),
                    op=ast.BitAnd(),
                    right=ast.Constant(value=mask),
                ),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=expected)],
            )
        )
    expression = predicates[0]
    for predicate in predicates[1:]:
        expression = ast.BinOp(left=expression, op=ast.BitAnd(), right=predicate)

    def text(node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Constant):
            return str(node.value)
        return "==" if isinstance(node, ast.Compare) else "&"

    def children(node: ast.expr) -> tuple[ast.expr, ...]:
        if isinstance(node, ast.BinOp):
            return node.left, node.right
        if isinstance(node, ast.Compare):
            return node.left, node.comparators[0]
        return ()

    def fail(node: ast.expr, code: str, message: str) -> NoReturn:
        _error(owner.source, statement, f"program.phase.factor.{code}", message)

    graph = WordExpression(
        expression,
        widths,
        f"{owner.name}.factor{value.id.index}",
        set(),
        text=text,
        children=children,
        location=lambda node: owner.source.location(statement),
        reject=fail,
    ).function()
    owner.owner.functions.append(graph)
    owner.operations.append(
        Operation(
            "qreg.local",
            results=(value,),
            attributes={"name": graph.name},
            location=owner.source.location(statement),
        )
    )
    owner.emit("qreg.compute", statement, (value, *owners), callee=graph.name)


def capture_sparse_predicate_phase(
    owner: _Body,
    predicate: ast.expr,
    angle: float,
    statement: ast.Call,
    quantum_word: Callable[[ast.expr], tuple[Location, ...] | None],
    number: Callable[[ast.expr], float],
    operator: Callable[[ast.expr], str],
    children: Callable[[ast.expr], tuple[ast.expr, ...]],
    fail: Callable[[ast.expr, str, str], NoReturn],
) -> bool:
    """Map only the new nine-to-twelve-bit sparse profile; retain smaller paths."""
    pending = [predicate]
    locations_read: set[Location] = set()
    while pending:
        node = pending.pop()
        word = quantum_word(node)
        if word is None:
            pending.extend(children(node))
        else:
            locations_read.update(word)
    if len(locations_read) <= 8:
        return False
    truth, reads = sparse_predicate(
        predicate,
        quantum_word,
        number,
        operator_of=operator,
        operands_of=children,
        fail=fail,
    )
    for value, bit in reads:
        owner.emit("qreg.control_phase", statement, (value,), indices=(bit,), angle=0.0)
    if truth == (-1,):
        owner.emit("qreg.phase", statement, (), angle=angle)
        return True
    for assignment in truth:
        factors: list[Value] = []
        for start in range(0, len(reads), 6):
            cube = tuple(
                (location, bool(assignment >> i & 1))
                for i, location in enumerate(reads)
                if start <= i < start + 6
            )
            value = Value(ValueId(owner.name, owner.counter), register_type(1))
            owner.counter += 1
            emit_factor(owner, statement, cube, value)
            factors.append(value)
        owner.emit(
            "qreg.control_phase",
            statement,
            tuple(factors),
            indices=(0,) * len(factors),
            angle=angle,
        )
        for value in reversed(factors):
            owner.emit("qreg.uncompute", statement, (value,))
            owner.emit("qreg.release", statement, (value,))
    return True
