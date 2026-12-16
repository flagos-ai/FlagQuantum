"""Capture a bounded unsigned Python subset without executing function bodies."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NoReturn

from flagquantum.compiler.construction.analysis.ranges import (
    bitwise_width,
    unsigned_width,
)
from flagquantum.compiler.construction.verification.profile import (
    _positive_integer,
    uint_type,
    verify_construction,
)
from flagquantum.compiler.frontends.structured.model import (
    INDEX,
    Block,
    HybridProgram,
    Operation,
    Region,
    SourceLocation,
    Value,
    ValueId,
)
from flagquantum.compiler.frontends.structured.verifier import (
    Diagnostic,
    HybridVerificationError,
)


@dataclass(frozen=True)
class _Source:
    node: ast.FunctionDef
    filename: str
    first_line: int
    indentation: int
    program: bool = False

    def location(self, node: ast.expr | ast.stmt) -> SourceLocation:
        return SourceLocation(
            self.filename,
            self.first_line + node.lineno - 1,
            self.indentation + node.col_offset + 1,
        )


def _error(
    source: _Source, node: ast.expr | ast.stmt, code: str, message: str
) -> NoReturn:
    loc = source.location(node)
    raise HybridVerificationError(
        (
            Diagnostic(
                f"construction.python.{code}",
                f"{loc.filename}:{loc.line}:{loc.column}: {message}",
            ),
        )
    )


def _annotation_name(annotation: ast.expr | None) -> str | None:
    if isinstance(annotation, ast.Name):
        return annotation.id
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        return annotation.value
    return None


def _source(
    function: Callable[..., object],
    *,
    decorated: bool = False,
    allow_program: bool = False,
) -> _Source:
    if not inspect.isfunction(function) or hasattr(function, "__wrapped__"):
        raise TypeError(
            "capture requires a Python function, not a callable object or method"
        )
    try:
        lines, first = inspect.getsourcelines(function)
    except (OSError, TypeError) as error:
        raise ValueError(
            "Python source is unavailable; define the function in a .py file or a "
            "notebook kernel that retains cell source. There is no execution fallback."
        ) from error
    text = "".join(lines)
    if len(text) > 262144:
        raise ValueError("function source exceeds the 262144-character safety cap")
    indentation = min(len(s) - len(s.lstrip()) for s in lines if s.strip())
    try:
        tree = ast.parse(textwrap.dedent(text))
    except (SyntaxError, RecursionError) as error:
        raise ValueError(
            "source cannot be parsed; simplify the function definition"
        ) from error
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("capture requires one ordinary function definition")
    node = tree.body[0]
    source = _Source(
        node,
        inspect.getsourcefile(function) or "<python>",
        first,
        indentation,
        allow_program
        and any(
            arg.annotation is not None and _annotation_name(arg.annotation) != "int"
            for arg in (*node.args.posonlyargs, *node.args.args)
        ),
    )
    if sum(1 for _ in ast.walk(node)) > 4096:
        _error(
            source, node, "budget", "source exceeds 4096 AST nodes; split the function"
        )
    if node.name != function.__name__:
        _error(
            source, node, "source", "source name disagrees with the supplied function"
        )
    if node.decorator_list and not (
        decorated
        and len(node.decorator_list) == 1
        and (
            isinstance(node.decorator_list[0], ast.Name)
            and node.decorator_list[0].id == "qfunc"
            or isinstance(node.decorator_list[0], ast.Attribute)
            and node.decorator_list[0].attr == "qfunc"
        )
    ):
        _error(
            source,
            node,
            "decorator",
            "only the explicit trial qfunc decorator is supported",
        )
    args = node.args
    annotations = (
        ()
        if source.program
        else (
            (node.returns, {"int", "bool"}),
            *((arg.annotation, {"int"}) for arg in (*args.posonlyargs, *args.args)),
        )
    )
    for annotation, allowed in annotations:
        if annotation is not None and _annotation_name(annotation) not in allowed:
            _error(
                source,
                annotation,
                "annotation",
                "use optional int parameters and int/bool return annotations; quantum roles require a separate contract",
            )
    if (
        args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.defaults
        or args.kw_defaults
    ):
        _error(
            source,
            node,
            "signature",
            "use positional parameters without defaults or variadic arguments",
        )
    if source.program:
        return source
    statements = node.body
    if (
        statements
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and isinstance(statements[0].value.value, str)
    ):
        statements = statements[1:]
    if not statements or not isinstance(statements[-1], ast.Return):
        _error(source, node, "return", "end the function with one return expression")
    for statement in statements[:-1]:
        if isinstance(statement, ast.For):
            if (
                "range" in function.__code__.co_freevars
                or dict.get(function.__globals__, "range", range) is not range
            ):
                _error(
                    source,
                    statement,
                    "loop.range",
                    "builtin range cannot be replaced by a global or closure binding",
                )
            if (
                not isinstance(statement.target, ast.Name)
                or not isinstance(statement.iter, ast.Call)
                or not isinstance(statement.iter.func, ast.Name)
                or statement.iter.func.id != "range"
                or not 1 <= len(statement.iter.args) <= 3
                or statement.iter.keywords
                or any(isinstance(arg, ast.Starred) for arg in statement.iter.args)
                or statement.orelse
            ):
                _error(
                    source,
                    statement,
                    "loop.range",
                    "use one index and builtin range with 1-3 positional arguments, without loop else",
                )
            if any(not isinstance(child, ast.Assign) for child in statement.body):
                _error(
                    source,
                    statement,
                    "loop.body",
                    "loop bodies accept assignments only; nested loops, branches, return and effects are unsupported",
                )
        elif not isinstance(statement, ast.Assign):
            _error(
                source,
                statement,
                "statement",
                "use single assignments, bounded range loops and one final return; branches, dynamic loops and side effects are unsupported",
            )
    return source


@dataclass(frozen=True)
class _QuantumFunction:
    source: _Source
    function: Callable[..., object] | None = None
    annotation_bindings: Mapping[str, object] | None = field(
        default=None, repr=False, compare=False, hash=False
    )

    def __call__(self, *args: object, **kwargs: object) -> NoReturn:
        raise TypeError("qfunc is a captured quantum definition; pass it to synthesize")


def qfunc(function: Callable[..., object]) -> _QuantumFunction:
    """Snapshot a definition's source early and prevent accidental host execution."""
    source = _source(function, decorated=True, allow_program=True)
    if not source.program:
        return _QuantumFunction(source)
    from flagquantum.compiler.frontends.python.ports import (
        program_annotation_names,
        program_ports,
    )

    frame = inspect.currentframe()
    bindings: dict[str, object] = {}
    try:
        if frame is not None and frame.f_back is not None:
            visible = frame.f_back.f_locals
            bindings = {
                name: visible[name]
                for name in program_annotation_names(source)
                if name in visible
            }
    finally:
        del frame
    definition = _QuantumFunction(source, function, MappingProxyType(bindings))
    program_ports(definition)
    return definition


Definition = Callable[..., object] | _QuantumFunction
_Expression = tuple[Value, int]


def capture(
    function: Definition,
    inputs: Mapping[str, int],
    *,
    constants: Mapping[str, int] | None = None,
    functions: Sequence[Definition] = (),
) -> HybridProgram:
    """Capture a scalar definition into verified construction SSA."""
    graph, _ = capture_named(function, inputs, constants=constants, functions=functions)
    return graph


def capture_named(
    function: Definition,
    inputs: Mapping[str, int],
    *,
    constants: Mapping[str, int] | None = None,
    functions: Sequence[Definition] = (),
) -> tuple[HybridProgram, tuple[str, ...]]:
    """Infer exact widths and return the source-ordered public input names.

    The subset includes unsigned arithmetic, comparison chains, one-bit
    and/or/not, conditional values, static ranges, assignments, helpers and return.
    Constants bind declared entry parameters by value. Globals, closures and arbitrary Python are not executed.
    """
    definitions = (function, *functions)
    for definition in definitions:
        if isinstance(definition, _QuantumFunction) and definition.source.program:
            _error(
                definition.source,
                definition.source.node,
                "program.profile",
                "typed qfunc programs own their ports; synthesize the root without scalar inputs/helpers",
            )
    sources: dict[str, _Source] = {}
    source_nodes = 0
    for definition in definitions:
        source = (
            definition.source
            if isinstance(definition, _QuantumFunction)
            else _source(definition)
        )
        source_nodes += sum(1 for _ in ast.walk(source.node))
        if source_nodes > 4096:
            _error(
                source,
                source.node,
                "budget",
                "registered definitions exceed 4096 source nodes; register only the needed helpers",
            )
        if source.node.name in sources:
            _error(
                source,
                source.node,
                "definition",
                f"duplicate definition {source.node.name!r}; provide each helper once",
            )
        sources[source.node.name] = source
    main = next(iter(sources.values()))
    parameters = tuple(
        arg.arg for arg in (*main.node.args.posonlyargs, *main.node.args.args)
    )
    classic = dict(constants or {})
    if not inputs or any(not isinstance(name, str) for name in (*inputs, *classic)):
        raise ValueError(
            "provide at least one named quantum input and string parameter names"
        )
    if "result" in inputs:
        raise ValueError(
            "input name 'result' is reserved for the return value; rename the parameter"
        )
    if set(inputs).intersection(classic) or set(inputs) | set(classic) != set(
        parameters
    ):
        _error(
            main,
            main.node,
            "parameters",
            "inputs and constants must disjointly cover every entry parameter; fix missing or unknown names",
        )
    for width in inputs.values():
        if type(width) is not int:
            raise TypeError("input width must be a plain Python integer")
        _positive_integer(width, "input width")
        if width > 256:
            raise ValueError("input width exceeds the 256-bit construction safety cap")
    operations: list[Operation] = []
    counter = 0

    def value(width: int | None = None) -> Value:
        nonlocal counter
        result = Value(
            ValueId(main.node.name, counter),
            INDEX if width is None else uint_type(width),
        )
        counter += 1
        return result

    names = tuple(name for name in parameters if name in inputs)
    arguments = tuple(
        Value(ValueId(name, index), uint_type(inputs[name]))
        for index, name in enumerate(names)
    )
    counter = len(arguments)
    environment: dict[str, _Expression] = {
        name: (argument, (1 << inputs[name]) - 1)
        for name, argument in zip(names, arguments, strict=True)
    }

    def emit(operation: Operation, source: _Source, node: ast.expr | ast.stmt) -> None:
        if len(operations) >= 4095:
            _error(
                source,
                node,
                "budget",
                "expanded source exceeds 4096 operations; reduce helper expansion",
            )
        operations.append(operation)

    def constant(
        number: object, source: _Source, node: ast.expr | ast.stmt
    ) -> _Expression:
        if type(number) is not int or number < 0:
            _error(
                source,
                node,
                "constant",
                "use a nonnegative Python integer; trainable tensors and lossy conversion are unsupported",
            )
        if number.bit_length() > 256:
            _error(source, node, "budget", "integer exceeds the 256-bit safety cap")
        result = value()
        emit(
            Operation(
                "arith.constant",
                results=(result,),
                attributes={"value": number},
                location=source.location(node),
            ),
            source,
            node,
        )
        return result, number

    for name, number in classic.items():
        environment[name] = constant(number, main, main.node)
    stack: list[str] = []
    loop_depth = 0
    loop_iterations = 0

    def one_bit(operand: _Expression, source: _Source, node: ast.expr) -> _Expression:
        if operand[1] > 1 or (
            operand[0].type != INDEX and operand[0].type != uint_type(1)
        ):
            _error(
                source,
                node,
                "boolean",
                "and/or/not require one-bit unsigned operands or numeric 0/1; compare multi-bit integers explicitly",
            )
        return operand

    def negate(operand: _Expression, source: _Source, node: ast.expr) -> _Expression:
        if operand[0].type == INDEX:
            return constant(1 - operand[1], source, node)
        zero = constant(0, source, node)
        result = value(1)
        emit(
            Operation(
                "qint.equal",
                (operand[0], zero[0]),
                (result,),
                location=source.location(node),
            ),
            source,
            node,
        )
        return result, 1

    def conjoin(
        left: _Expression, right: _Expression, source: _Source, node: ast.expr
    ) -> _Expression:
        bound = left[1] * right[1]
        if left[0].type == right[0].type == INDEX:
            return constant(bound, source, node)
        result = value(1)
        emit(
            Operation(
                "qint.multiply",
                (left[0], right[0]),
                (result,),
                location=source.location(node),
            ),
            source,
            node,
        )
        return result, bound

    def arithmetic(
        opcode: str,
        left: _Expression,
        right: _Expression,
        source: _Source,
        node: ast.expr,
    ) -> _Expression:
        bound = left[1] + right[1] if opcode == "qint.add" else left[1] * right[1]
        if unsigned_width(bound) > 256:
            _error(source, node, "budget", "expression exceeds the 256-bit safety cap")
        if left[0].type == right[0].type == INDEX:
            return constant(bound, source, node)
        result = value(unsigned_width(bound))
        emit(
            Operation(
                opcode, (left[0], right[0]), (result,), location=source.location(node)
            ),
            source,
            node,
        )
        return result, bound

    def bitwise(
        operator: str,
        operands: tuple[_Expression, ...],
        source: _Source,
        node: ast.expr,
    ) -> _Expression:
        if all(operand[0].type == INDEX for operand in operands):
            if operator == "~":
                _error(source, node, "bitwise", "inversion requires a quantum width")
            left, right = (operand[1] for operand in operands)
            folded = {"&": left & right, "|": left | right, "^": left ^ right}
            return constant(folded[operator], source, node)
        widths = tuple(unsigned_width(operand[1]) for operand in operands)
        width = bitwise_width(operator, widths, (False,) * len(operands))
        result = value(width)
        emit(
            Operation(
                "qint.bitwise",
                tuple(operand[0] for operand in operands),
                (result,),
                attributes={"operator": operator},
                location=source.location(node),
            ),
            source,
            node,
        )
        return result, (1 << width) - 1

    def division(
        node: ast.BinOp,
        dividend: _Expression,
        env: Mapping[str, _Expression],
        source: _Source,
        depth: int,
    ) -> _Expression:
        """Emit restoring division with checked shifts and a nonzero divisor proof."""
        remainder = isinstance(node.op, ast.Mod)
        rhs = node.right
        if (
            isinstance(rhs, ast.Constant)
            and type(rhs.value) is int
            and 0 < rhs.value <= 1 << 256
        ):
            minimum = rhs.value
            if remainder and minimum & (minimum - 1) == 0:
                return bitwise(
                    "&", (dividend, constant(minimum - 1, source, rhs)), source, node
                )
            if minimum == 1:
                return dividend
            # No 257-bit constant is needed for a quotient that is always zero.
            if minimum > dividend[1]:
                if remainder:
                    return dividend
                return bitwise("&", (dividend, constant(0, source, rhs)), source, node)
            divisor = constant(minimum, source, rhs)
        elif isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Add):
            minimum = sum(
                term.value
                for term in (rhs.left, rhs.right)
                if isinstance(term, ast.Constant)
                and type(term.value) is int
                and term.value > 0
            )
            if not minimum:
                _error(
                    source,
                    rhs,
                    "operator",
                    "divisor must have a positive literal offset",
                )
            divisor = expression(rhs, env, source, depth + 1)
        else:
            _error(
                source,
                rhs,
                "operator",
                "unsigned divisor requires a positive literal up to 2**256 or an unsigned sum with a positive literal offset",
            )
        if dividend[0].type == divisor[0].type == INDEX:
            quotient, residue = divmod(dividend[1], divisor[1])
            return constant(residue if remainder else quotient, source, node)

        return restoring_division(dividend, divisor, minimum, remainder, source, node)

    def restoring_division(
        dividend: _Expression,
        divisor: _Expression,
        minimum: int,
        remainder: bool,
        source: _Source,
        node: ast.BinOp,
    ) -> _Expression:
        """Build the requested result from the most significant quotient bit down."""

        def operation(opcode: str, bound: int, *args: _Expression) -> _Expression:
            result = value(unsigned_width(bound))
            emit(
                Operation(
                    opcode,
                    tuple(arg[0] for arg in args),
                    (result,),
                    location=source.location(node),
                ),
                source,
                node,
            )
            return result, bound

        zero = constant(0, source, node)
        quotient_bits = (dividend[1] // minimum).bit_length()
        residue_word = dividend
        digits: list[_Expression] = []
        # Subtraction wraps only on the discarded branch. The selected
        # residue never exceeds the dividend, including for wider divisors.
        word_mask = (1 << unsigned_width(dividend[1])) - 1
        for shift in reversed(range(quotient_bits)):
            weight = constant(1 << shift, source, node)
            trial = (
                arithmetic("qint.multiply", divisor, weight, source, node)
                if shift
                else divisor
            )
            smaller = operation("qint.less", 1, residue_word, trial)
            if not remainder:
                digit = operation("qint.select", 1 << shift, smaller, zero, weight)
                digits.append(digit)
                if not shift:
                    # Each digit is zero or a distinct power of two. XOR is
                    # exact and combining low bits first keeps prefixes narrow.
                    quotient = digits.pop()
                    for higher in reversed(digits):
                        quotient = bitwise("^", (higher, quotient), source, node)
                    return quotient
            difference = operation("qint.subtract_mod", word_mask, residue_word, trial)
            residue_word = operation(
                "qint.select", word_mask, smaller, residue_word, difference
            )
        if not quotient_bits:
            # Retain both input dependencies even when the quotient is fixed.
            witness = operation("qint.less", 1, dividend, divisor)
            return (
                operation("qint.select", dividend[1], witness, dividend, zero)
                if remainder
                else operation("qint.select", 1, witness, zero, zero)
            )
        # A remainder is strictly smaller than the divisor. Narrow its
        # encoding only after the last conditional subtraction.
        mask = (1 << unsigned_width(min(dividend[1], divisor[1] - 1))) - 1
        return bitwise("&", (residue_word, constant(mask, source, node)), source, node)

    def expression(
        node: ast.expr, env: Mapping[str, _Expression], source: _Source, depth: int = 0
    ) -> _Expression:
        if depth > 64:
            _error(
                source,
                node,
                "budget",
                "expression nesting exceeds 64; split it into local assignments",
            )
        if isinstance(node, ast.Name):
            if node.id not in env:
                _error(
                    source,
                    node,
                    "name",
                    f"unknown name {node.id!r}; declare a parameter or assign it once locally",
                )
            return env[node.id]
        if isinstance(node, ast.Constant):
            return constant(node.value, source, node)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return bitwise(
                "~", (expression(node.operand, env, source, depth + 1),), source, node
            )
        if isinstance(node, ast.IfExp):
            predicate = expression(node.test, env, source, depth + 1)
            if predicate[1] > 1 or (
                predicate[0].type != INDEX and predicate[0].type != uint_type(1)
            ):
                _error(
                    source,
                    node.test,
                    "conditional",
                    "conditional predicate requires one bit or numeric 0/1; compare multi-bit integers explicitly",
                )
            yes = expression(node.body, env, source, depth + 1)
            no = expression(node.orelse, env, source, depth + 1)
            if predicate[0].type == INDEX:
                return yes if predicate[1] else no
            bound = max(yes[1], no[1])
            result = value(unsigned_width(bound))
            emit(
                Operation(
                    "qint.select",
                    (predicate[0], yes[0], no[0]),
                    (result,),
                    location=source.location(node),
                ),
                source,
                node,
            )
            return result, bound
        if isinstance(node, ast.Compare):
            if any(
                not isinstance(
                    op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
                )
                for op in node.ops
            ):
                _error(
                    source,
                    node,
                    "comparison",
                    "use unsigned ==, !=, <, <=, > or >= comparisons; identity and membership are unsupported",
                )
            previous = expression(node.left, env, source, depth + 1)
            combined: _Expression | None = None
            for op, child in zip(node.ops, node.comparators, strict=True):
                following = expression(child, env, source, depth + 1)
                left, right = previous, following
                equal = isinstance(op, (ast.Eq, ast.NotEq))
                if isinstance(op, (ast.Gt, ast.LtE)):
                    left, right = right, left
                if left[0].type == right[0].type == INDEX:
                    comparison = constant(
                        int(left[1] == right[1] if equal else left[1] < right[1]),
                        source,
                        node,
                    )
                else:
                    result = value(1)
                    emit(
                        Operation(
                            "qint.equal" if equal else "qint.less",
                            (left[0], right[0]),
                            (result,),
                            location=source.location(node),
                        ),
                        source,
                        node,
                    )
                    comparison = result, 1
                if isinstance(op, (ast.NotEq, ast.LtE, ast.GtE)):
                    comparison = negate(comparison, source, node)
                combined = (
                    comparison
                    if combined is None
                    else conjoin(combined, comparison, source, node)
                )
                previous = following
            assert combined is not None
            return combined
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand = one_bit(
                expression(node.operand, env, source, depth + 1), source, node.operand
            )
            return negate(operand, source, node)
        if isinstance(node, ast.BoolOp):
            left = one_bit(
                expression(node.values[0], env, source, depth + 1),
                source,
                node.values[0],
            )
            for child in node.values[1:]:
                right = one_bit(
                    expression(child, env, source, depth + 1), source, child
                )
                if isinstance(node.op, ast.Or):
                    left, right = negate(left, source, node), negate(
                        right, source, node
                    )
                left = conjoin(left, right, source, node)
                if isinstance(node.op, ast.Or):
                    left = negate(left, source, node)
            return left
        if isinstance(node, ast.BinOp):
            left = expression(node.left, env, source, depth + 1)
            if isinstance(node.op, (ast.Mod, ast.FloorDiv)):
                return division(node, left, env, source, depth)
            if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
                right = expression(node.right, env, source, depth + 1)
                operator = {ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^"}[
                    type(node.op)
                ]
                return bitwise(operator, (left, right), source, node)
            if isinstance(node.op, ast.Pow):
                if (
                    not isinstance(node.right, ast.Constant)
                    or type(node.right.value) is not int
                    or not 1 <= node.right.value <= 8
                ):
                    _error(
                        source,
                        node,
                        "power",
                        "power requires a literal integer exponent in 1..8",
                    )
                powered = left
                for _ in range(1, node.right.value):
                    powered = arithmetic("qint.multiply", powered, left, source, node)
                return powered
            if isinstance(node.op, (ast.Add, ast.Mult)):
                right = expression(node.right, env, source, depth + 1)
                opcode = "qint.add" if isinstance(node.op, ast.Add) else "qint.multiply"
            else:
                _error(
                    source,
                    node,
                    "operator",
                    "use +, *, bounded // or %, or literal powers 1..8",
                )
            return arithmetic(opcode, left, right, source, node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in env:
                _error(
                    source,
                    node,
                    "call",
                    "helper names cannot be shadowed by value bindings",
                )
            callee = sources.get(node.func.id)
            if callee is None:
                _error(
                    source,
                    node,
                    "call",
                    f"unknown helper {node.func.id!r}; register it explicitly with functions=(helper,)",
                )
            if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
                _error(
                    source,
                    node,
                    "call",
                    "helper calls accept positional arguments without unpacking",
                )
            args = tuple(expression(arg, env, source, depth + 1) for arg in node.args)
            names = tuple(
                arg.arg
                for arg in (*callee.node.args.posonlyargs, *callee.node.args.args)
            )
            if len(args) != len(names):
                _error(
                    source,
                    node,
                    "call",
                    f"{node.func.id!r} needs {len(names)} positional arguments",
                )
            return body(callee, dict(zip(names, args, strict=True)))
        _error(
            source,
            node,
            "syntax",
            f"unsupported {type(node).__name__}; use named integer values, arithmetic and explicitly registered direct helpers",
        )

    def assignment(
        statement: ast.stmt,
        env: dict[str, _Expression],
        source: _Source,
        *,
        updates: frozenset[str] = frozenset(),
        written: set[str] | None = None,
    ) -> None:
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or not isinstance(statement.targets[0], ast.Name)
        ):
            _error(
                source,
                statement,
                "assignment",
                "use one local name = expression; tuple, attribute and augmented assignments are unsupported",
            )
        target = statement.targets[0].id
        if written is not None and (target == "range" or target in sources):
            _error(
                source,
                statement,
                "loop.binding",
                "loop locals cannot shadow range or registered helpers",
            )
        if target in env and (
            target not in updates or written is not None and target in written
        ):
            _error(
                source,
                statement,
                "assignment",
                f"{target!r} is already bound; assign a new local name",
            )
        env[target] = expression(statement.value, env, source)
        if written is not None:
            written.add(target)

    def static_loop(
        statement: ast.For, env: dict[str, _Expression], source: _Source
    ) -> None:
        nonlocal loop_depth, loop_iterations, counter
        if loop_depth:
            _error(
                source,
                statement,
                "loop.nested",
                "only one active loop is supported, including helper bodies",
            )
        assert isinstance(statement.target, ast.Name) and isinstance(
            statement.iter, ast.Call
        )
        index = statement.target.id
        if index in env or index in sources or index == "range":
            _error(
                source,
                statement.target,
                "loop.binding",
                "use a fresh scoped loop index without shadowing inputs, locals or helpers",
            )
        if "range" in env or "range" in sources:
            _error(
                source, statement, "loop.range", "builtin range must not be shadowed"
            )
        before_bounds = len(operations)
        bounds = tuple(expression(arg, env, source) for arg in statement.iter.args)
        if any(item[0].type != INDEX for item in bounds) or any(
            op.name != "arith.constant" for op in operations[before_bounds:]
        ):
            _error(
                source,
                statement.iter,
                "loop.range",
                "range arguments must be explicit classical integers, not quantum values",
            )
        numbers = tuple(item[1] for item in bounds)
        if len(numbers) == 1:
            start, stop, step = 0, numbers[0], 1
        elif len(numbers) == 2:
            start, stop, step = numbers[0], numbers[1], 1
        else:
            start, stop, step = numbers
        if step < 1:
            _error(source, statement.iter, "loop.range", "range step must be positive")
        iterations = max(0, (stop - start + step - 1) // step)
        if iterations > 256 - loop_iterations:
            _error(
                source,
                statement,
                "loop.budget",
                "capture exceeds 256 total loop iterations; reduce static ranges",
            )
        loop_iterations += iterations
        parameters = {
            arg.arg for arg in (*source.node.args.posonlyargs, *source.node.args.args)
        }
        carried = frozenset(env).difference(parameters)
        before_ops, before_counter = len(operations), counter
        loop_depth += 1
        try:
            # Empty loops still validate source, but their provisional SSA cannot escape.
            for number in range(start, stop, step) if iterations else (start,):
                local = dict(env)
                local[index] = constant(number, source, statement.target)
                written: set[str] = set()
                for child in statement.body:
                    assignment(child, local, source, updates=carried, written=written)
                if iterations:
                    for name in written.intersection(carried):
                        env[name] = local[name]
        finally:
            loop_depth -= 1
            if not iterations:
                del operations[before_ops:]
                counter = before_counter

    def body(source: _Source, env: dict[str, _Expression]) -> _Expression:
        name = source.node.name
        if name in stack or len(stack) >= 16:
            _error(
                source,
                source.node,
                "recursion",
                "recursive or overly deep helper calls are unsupported; use an acyclic definition set",
            )
        stack.append(name)
        statements = source.node.body
        for statement in statements:
            if (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            ):
                continue
            if isinstance(statement, ast.Return):
                if statement.value is None:
                    _error(
                        source,
                        statement,
                        "return",
                        "return one supported integer expression",
                    )
                result = expression(statement.value, env, source)
                if _annotation_name(source.node.returns) == "bool" and (
                    result[1] > 1
                    or result[0].type != INDEX
                    and result[0].type.parameters != (1,)
                ):
                    _error(
                        source,
                        statement,
                        "return",
                        "bool return requires a one-bit result; return a comparison or use int",
                    )
                stack.pop()
                return result
            if isinstance(statement, ast.For):
                static_loop(statement, env, source)
            else:
                assignment(statement, env, source)
        raise AssertionError("validated source did not return")

    result, _ = body(main, environment)
    if result.type == INDEX:
        _error(
            main,
            main.node.body[-1],
            "return",
            "the entry must return a quantum integer expression; a fixed value can be written as x*0 + value",
        )
    used = {operand.id for op in operations for operand in op.operands}
    used.add(result.id)
    operations[:] = [
        op
        for op in operations
        if op.name != "arith.constant" or op.results[0].id in used
    ]
    emit(
        Operation("qint.return", (result,), location=main.location(main.node.body[-1])),
        main,
        main.node,
    )
    program = HybridProgram(
        main.node.name, Region((Block(arguments, tuple(operations)),))
    )
    return verify_construction((program,), entry=program.name), names
