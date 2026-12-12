"""Decode the arithmetic and piecewise grammar for legacy symbolic values."""

from __future__ import annotations

import ast
import operator
import re
from typing import TYPE_CHECKING, TypeAlias

from ....errors import SerializationError

if TYPE_CHECKING:
    from sympy import Expr, Poly
    from sympy.logic.boolalg import Boolean

_ConstructorArgument: TypeAlias = "Expr | tuple[_ConstructorArgument, ...]"

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_RELATIONS = {
    ast.Eq: "Eq",
    ast.NotEq: "Ne",
    ast.Lt: "Lt",
    ast.LtE: "Le",
    ast.Gt: "Gt",
    ast.GtE: "Ge",
}
_BOOLEAN_INFIX = {ast.BitAnd: "And", ast.BitOr: "Or", ast.BitXor: "Xor"}
_BOOLEAN_CALLS = {"And", "Or", "Xor", "Not", "Implies", "Equivalent", "ITE"}
_BOUND_FUNCTIONS = {
    "LaplaceTransform",
    "InverseLaplaceTransform",
    "FourierTransform",
    "InverseFourierTransform",
    "SineTransform",
    "InverseSineTransform",
    "CosineTransform",
    "InverseCosineTransform",
    "MellinTransform",
    "InverseMellinTransform",
    "HankelTransform",
    "InverseHankelTransform",
    "AccumBounds",
    "Sum",
    "Product",
    "Integral",
    "Derivative",
    "hyper",
    "meijerg",
    "Subs",
    "Lambda",
    "O",
}
_CONSTANTS = {
    "E",
    "EulerGamma",
    "Catalan",
    "GoldenRatio",
    "TribonacciConstant",
    "I",
    "pi",
    "oo",
    "nan",
    "zoo",
}
_FUNCTIONS = {
    "legendre_symbol",
    "jacobi_symbol",
    "kronecker_symbol",
    "Rem",
    "erf2",
    "erf2inv",
    "LeviCivita",
    "hn1",
    "hn2",
    "frac",
    "marcumq",
    "stieltjes",
    "riemann_xi",
    "mobius",
    "totient",
    "reduced_totient",
    "divisor_sigma",
    "primeomega",
    "primenu",
    "primepi",
    "partition",
    "tribonacci",
    "genocchi",
    "andre",
    "carmichael",
    "exp_polar",
    "Ynm",
    "Znm",
    "mathieuc",
    "mathieus",
    "mathieucprime",
    "mathieusprime",
    "LambertW",
    "polylog",
    "lerchphi",
    "Li",
    "li",
    "appellf1",
    "Heaviside",
    "DiracDelta",
    "SingularityFunction",
    "fresnels",
    "fresnelc",
    "jn",
    "yn",
    "jacobi",
    "gegenbauer",
    "chebyshevt",
    "chebyshevu",
    "legendre",
    "assoc_legendre",
    "hermite",
    "hermite_prob",
    "laguerre",
    "assoc_laguerre",
    "elliptic_k",
    "elliptic_f",
    "elliptic_e",
    "elliptic_pi",
    "besselj",
    "bessely",
    "besseli",
    "besselk",
    "hankel1",
    "hankel2",
    "airyai",
    "airybi",
    "airyaiprime",
    "airybiprime",
    "re",
    "im",
    "conjugate",
    "arg",
    "polar_lift",
    "periodic_argument",
    "principal_branch",
    "Abs",
    "Max",
    "Min",
    "ceiling",
    "floor",
    "sqrt",
    "exp",
    "log",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "coth",
    "sech",
    "csch",
    "asinh",
    "acosh",
    "atanh",
    "acoth",
    "asech",
    "acsch",
    "cot",
    "sec",
    "csc",
    "acot",
    "asec",
    "acsc",
    "erf",
    "erfc",
    "erfi",
    "erfinv",
    "erfcinv",
    "loggamma",
    "polygamma",
    "beta",
    "betainc",
    "betainc_regularized",
    "zeta",
    "dirichlet_eta",
    "lowergamma",
    "uppergamma",
    "sinc",
    "Si",
    "Ci",
    "Shi",
    "Chi",
    "Ei",
    "expint",
    "gamma",
    "sign",
    "Mod",
    "KroneckerDelta",
    "binomial",
    "factorial",
    "factorial2",
    "subfactorial",
    "RisingFactorial",
    "FallingFactorial",
    "catalan",
    "harmonic",
    "fibonacci",
    "lucas",
    "bernoulli",
    "euler",
    "bell",
}
_CURVE_FUNCTIONS = {"ec_times_x", "ec_times_y"}
_MAX_EXPRESSION_LENGTH = 4096
_MAX_INTEGER_BITS = 16384
_TEXT_SYMBOL = re.compile(
    r"(?<![\w\\])(?:[A-Za-z]\w*_)?\\text\{[A-Za-z][A-Za-z0-9_]*\}(?![\w\\{])"
)


def _check_integer_size(value: Expr) -> None:
    from sympy import Rational

    if (
        isinstance(value, Rational)
        and max(value.p.bit_length(), value.q.bit_length()) > _MAX_INTEGER_BITS
    ):
        raise SerializationError("Legacy symbolic integer exceeds the decode budget")


def _check_power_budget(left: Expr | int | float, right: Expr | int | float) -> None:
    from sympy import Rational

    if isinstance(right, (int, Rational)) and (
        abs(right) > _MAX_INTEGER_BITS
        or isinstance(left, (int, Rational))
        and abs(right) > 1
        and abs(right) * max(left.numerator.bit_length(), left.denominator.bit_length())
        > _MAX_INTEGER_BITS
    ):
        raise SerializationError("Legacy symbolic exponent exceeds the decode budget")


def _check_combinatorial_budget(name: str, values: tuple[Expr, ...]) -> None:
    from sympy import Integer, Rational

    if (
        name
        in {
            "jacobi",
            "gegenbauer",
            "chebyshevt",
            "chebyshevu",
            "legendre",
            "assoc_legendre",
            "hermite",
            "hermite_prob",
            "laguerre",
            "assoc_laguerre",
        }
        and values
    ):
        degree = values[0]
        if isinstance(degree, Integer) and abs(degree) > _MAX_INTEGER_BITS:
            raise SerializationError(
                f"Legacy symbolic {name} exceeds the decode budget"
            )
    if name in {
        "polygamma",
        "zeta",
        "dirichlet_eta",
        "lowergamma",
        "uppergamma",
        "expint",
    }:
        if any(
            isinstance(value, Integer) and abs(value) > _MAX_INTEGER_BITS
            for value in values
        ):
            raise SerializationError(
                f"Legacy symbolic {name} exceeds the decode budget"
            )
    if (
        name in {"factorial", "factorial2", "subfactorial", "gamma", "loggamma"}
        and len(values) == 1
    ):
        value = values[0]
        if isinstance(value, Integer) and (
            value > _MAX_INTEGER_BITS
            or name == "factorial2"
            and value < -_MAX_INTEGER_BITS
        ):
            raise SerializationError(
                f"Legacy symbolic {name} exceeds the decode budget"
            )
    if name in {
        "catalan",
        "harmonic",
        "fibonacci",
        "lucas",
        "bernoulli",
        "euler",
        "bell",
        "mobius",
        "totient",
        "reduced_totient",
        "divisor_sigma",
        "primeomega",
        "primenu",
        "primepi",
        "partition",
        "tribonacci",
        "genocchi",
        "andre",
        "carmichael",
        "stieltjes",
    }:
        if any(
            isinstance(value, Integer) and abs(value) > _MAX_INTEGER_BITS
            for value in values
        ):
            raise SerializationError(
                f"Legacy symbolic {name} exceeds the decode budget"
            )
    if name in {"RisingFactorial", "FallingFactorial"} and len(values) == 2:
        base, length = values
        if isinstance(length, Integer) and (
            abs(length) > _MAX_INTEGER_BITS
            or isinstance(base, Rational)
            and abs(length) * max(base.p.bit_length(), base.q.bit_length())
            > 4 * _MAX_INTEGER_BITS
        ):
            raise SerializationError(
                f"Legacy symbolic {name} exceeds the decode budget"
            )
    if name == "binomial" and len(values) == 2:
        n, k = values
        if isinstance(k, Integer) and k > 0:
            if isinstance(n, Integer) and n >= 0:
                if k > n:
                    return
                k = min(k, n - k)
            if k > _MAX_INTEGER_BITS or (
                isinstance(n, Rational)
                and k * max(n.p.bit_length(), n.q.bit_length()) > 4 * _MAX_INTEGER_BITS
            ):
                raise SerializationError(
                    "Legacy symbolic binomial exceeds the decode budget"
                )


def _algebraic_polynomial(value: Expr) -> Poly:
    import sympy

    if len(value.free_symbols) != 1:
        raise SerializationError(
            "Legacy algebraic root requires one polynomial variable"
        )
    variable = next(iter(value.free_symbols))
    poly = sympy.Poly(value, variable)
    if poly.domain not in (sympy.ZZ, sympy.QQ):
        raise SerializationError("Legacy algebraic root requires a rational polynomial")
    if poly.degree() > 64:
        raise SerializationError("Legacy algebraic root exceeds the decode budget")
    return poly


def parse_legacy_expression(text: str) -> Expr:
    """Build trusted SymPy nodes from syntax without evaluating Python calls."""
    import sympy
    from sympy import Expr, Float, Integer, Symbol
    from sympy.polys.polyerrors import PolynomialError

    if len(text) > _MAX_EXPRESSION_LENGTH:
        raise SerializationError("Legacy symbolic expression exceeds the decode budget")
    # Source signature widths print these atomic symbol names as TeX text,
    # while constructor arguments carry the same names in structured terms.
    # Replace only that lexical atom; the existing AST whitelist still owns
    # all operators and calls. No Python or general TeX parser is evaluated.
    symbols: dict[str, str] = {}
    prefix = "fq_text_symbol_"
    while prefix in text:
        prefix += "x"

    def text_symbol(match: re.Match[str]) -> str:
        name = f"{prefix}{len(symbols)}"
        symbols[name] = match.group()
        return name

    text = _TEXT_SYMBOL.sub(text_symbol, text)

    def condition(node: ast.expr) -> Boolean:
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return sympy.true if node.value else sympy.false
        if isinstance(node, ast.Name) and not node.id.startswith("__"):
            value = evaluate(node)
            if isinstance(value, Symbol):
                return value
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            relation = _RELATIONS.get(type(node.ops[0]))
            if relation is not None:
                return getattr(sympy, relation)(
                    evaluate(node.left), evaluate(node.comparators[0])
                )
        if isinstance(node, ast.BinOp) and type(node.op) in _BOOLEAN_INFIX:
            operation = _BOOLEAN_INFIX[type(node.op)]
            return getattr(sympy, operation)(
                condition(node.left), condition(node.right)
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return sympy.Not(condition(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            name = node.func.id
            if name in _RELATIONS.values() and len(node.args) == 2:
                return getattr(sympy, name)(*(evaluate(arg) for arg in node.args))
            if name in _BOOLEAN_CALLS:
                return getattr(sympy, name)(*(condition(arg) for arg in node.args))
        raise SerializationError(
            f"Unsupported legacy symbolic predicate: {type(node).__name__}"
        )

    def factors(node: ast.expr) -> list[Expr]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return [*factors(node.left), *factors(node.right)]
        return [evaluate(node)]

    def constructor_argument(node: ast.expr) -> _ConstructorArgument:
        if isinstance(node, ast.Tuple):
            return tuple(constructor_argument(item) for item in node.elts)
        return evaluate(node)

    def evaluate(node: ast.expr) -> Expr:
        if isinstance(node, ast.Constant):
            if type(node.value) is int:
                literal = Integer(node.value)
                _check_integer_size(literal)
                return literal
            if type(node.value) is float:
                return Float(ast.get_source_segment(text, node) or str(node.value))
        elif isinstance(node, ast.Name) and not node.id.startswith("__"):
            if node.id in symbols:
                return Symbol(symbols[node.id])
            return getattr(sympy, node.id) if node.id in _CONSTANTS else Symbol(node.id)
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            # Construct one product so intermediate scalar multiplication cannot
            # distribute into a sum and change the source's printed qubit value.
            result = sympy.Mul(*factors(node))
            _check_integer_size(result)
            return result
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow):
                _check_power_budget(left, right)
            result = _BINARY[type(node.op)](left, right)
            _check_integer_size(result)
            return result
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and (not node.keywords or node.func.id == "Limit")
        ):
            name = node.func.id
            if name == "Limit" and len(node.args) == 3:
                direction = "+"
                if node.keywords:
                    keyword = node.keywords[0]
                    if (
                        len(node.keywords) != 1
                        or keyword.arg != "dir"
                        or not isinstance(keyword.value, ast.Constant)
                        or keyword.value.value not in ("+", "-", "+-")
                    ):
                        raise SerializationError("Unsupported legacy limit direction")
                    direction = keyword.value.value
                return sympy.Limit(*(evaluate(arg) for arg in node.args), dir=direction)
            if name == "CRootOf" and len(node.args) == 2:
                polynomial, root_index = (evaluate(arg) for arg in node.args)
                if not isinstance(root_index, Integer):
                    raise SerializationError(
                        "Legacy algebraic root index must be an integer"
                    )
                poly = _algebraic_polynomial(polynomial)
                if not -poly.degree() <= root_index < poly.degree():
                    raise SerializationError(
                        "Legacy algebraic root index is outside the polynomial degree"
                    )
                return sympy.CRootOf(poly, int(root_index))
            if name == "RootSum" and len(node.args) == 2:
                polynomial, function = (evaluate(arg) for arg in node.args)
                if not isinstance(function, sympy.Lambda):
                    raise SerializationError("Legacy root sum requires a Lambda")
                return sympy.RootSum(_algebraic_polynomial(polynomial), function)
            if name == "log2" and len(node.args) == 1:
                from sympy.codegen.cfunctions import log2

                return log2(evaluate(node.args[0]))
            if name in _CURVE_FUNCTIONS and len(node.args) == 2:
                return sympy.Function(name)(*(evaluate(arg) for arg in node.args))
            if name in _BOUND_FUNCTIONS and node.args:
                arguments = [constructor_argument(arg) for arg in node.args]
                result = getattr(sympy, name)(*arguments)
                if isinstance(result, Expr):
                    return result
            if name == "Piecewise" and node.args:
                branches = []
                for arg in node.args:
                    if not isinstance(arg, ast.Tuple) or len(arg.elts) != 2:
                        raise SerializationError("Unsupported legacy Piecewise branch")
                    branches.append((evaluate(arg.elts[0]), condition(arg.elts[1])))
                piecewise = sympy.Piecewise(*branches)
                if isinstance(piecewise, Expr):
                    return piecewise
            if name in _FUNCTIONS:
                values = tuple(
                    (
                        sympy.Tuple(*(evaluate(item) for item in arg.elts))
                        if name in {"bell", "KroneckerDelta"}
                        and isinstance(arg, ast.Tuple)
                        else evaluate(arg)
                    )
                    for arg in node.args
                )
                _check_combinatorial_budget(name, values)
                result = getattr(sympy, name)(*values)
                if isinstance(result, sympy.Expr):
                    _check_integer_size(result)
                    return result
        raise SerializationError(
            f"Unsupported legacy symbolic syntax: {type(node).__name__}"
        )

    try:
        return evaluate(ast.parse(text, mode="eval").body)
    except (
        SyntaxError,
        PolynomialError,
        TypeError,
        ValueError,
        RecursionError,
        ArithmeticError,
    ) as error:
        if isinstance(error, SerializationError):
            raise
        raise SerializationError("Invalid legacy symbolic expression") from error
