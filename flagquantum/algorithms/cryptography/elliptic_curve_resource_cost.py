# Copyright 2023 Google LLC
# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Default call costs follow locked Qualtran v0.7.0 cryptography/ecc/ec_add.py.

"""Price the existing ECC declarations using native register resource owners."""

from __future__ import annotations

from collections.abc import Hashable
from math import prod

from sympy import Expr, Symbol

from flagquantum.algorithms.cryptography.elliptic_curve_addition_model import (
    elliptic_curve_addition_parameterized_graph,
)
from flagquantum.algorithms.cryptography.elliptic_curve_lookup_resources import (
    windowed_point_lookup_resources,
)
from flagquantum.algorithms.cryptography.elliptic_curve_point import ECPoint
from flagquantum.algorithms.primitives.measure_qft import (
    source_measure_qft_cost,
    source_measure_qft_symbolic_formula,
)
from flagquantum.compiler.registers.bits.xor_resource_model import (
    source_xor_resource_formula,
)
from flagquantum.compiler.registers.comparison.equality import (
    source_equality_resource_formula,
)
from flagquantum.compiler.registers.control.multi_control import (
    source_multi_control_x_resource_formula,
)
from flagquantum.compiler.registers.modular.addition_resource_model import (
    source_modular_addition_qec_cost,
)
from flagquantum.compiler.registers.modular.doubling_resource_model import (
    source_modular_doubling_qec_cost,
)
from flagquantum.compiler.registers.modular.inversion.inverse_resource_model import (
    source_modular_inverse_qec_cost,
)
from flagquantum.compiler.registers.modular.montgomery_resource_model import (
    source_montgomery_multiplication_qec_cost,
)
from flagquantum.compiler.registers.modular.subtraction_resource_model import (
    source_modular_negation_qec_cost,
    source_modular_subtraction_qec_cost,
)
from flagquantum.compiler.resource_analysis.qec_gate_cost import (
    QECGateCost,
    query_qec_gate_cost,
)
from flagquantum.compiler.resource_analysis.resource_generalization import (
    ConjunctionCall,
    ControlPattern,
    ControlPredicateCall,
)
from flagquantum.core.types.registers import RegisterType
from flagquantum.core.value_math import SymbolicInt
from flagquantum.core.value_parameters import is_symbolic_value


def _integer(value: object) -> SymbolicInt:
    if isinstance(value, (int, Expr)) and not isinstance(value, bool):
        return value
    raise ValueError("ECC resource field must be an integer or symbolic expression")


def _activation(value: object) -> int:
    if type(value) is not int or value not in (0, 1):
        raise ValueError("ECC resource activation must be zero or one")
    return value


def _pattern(value: object) -> ControlPattern:
    if isinstance(value, tuple):
        if len(value) == 2 and value[0] == "HasLength":
            return _integer(value[1])
        if all(type(bit) is int and bit in (0, 1) for bit in value):
            return tuple(int(bit) for bit in value)
    raise ValueError("ECC resource controls require binary values or HasLength")


def _clause_pattern(clauses: object) -> ControlPattern:
    if not isinstance(clauses, tuple) or not clauses:
        raise ValueError("ECC predicate resource clauses must be nonempty")
    result: list[int] = []
    total: SymbolicInt = 0
    symbolic = False
    for clause in clauses:
        if not isinstance(clause, tuple) or len(clause) != 3:
            raise ValueError("Invalid ECC resource predicate clause")
        dtype, shape, values = clause
        if (
            not isinstance(dtype, RegisterType)
            or not isinstance(shape, tuple)
            or not isinstance(values, tuple)
        ):
            raise ValueError("ECC predicate requires a typed word, shape and values")
        width = dtype.num_qubits
        dimensions = tuple(_integer(size) for size in shape)
        total += width * prod(dimensions)
        if is_symbolic_value(width, *dimensions):
            symbolic = True
            continue
        assert isinstance(width, int)
        if len(values) != prod(dimensions):
            raise ValueError("ECC predicate values do not match their shape")
        for value in values:
            if type(value) is not int or not 0 <= value < 1 << width:
                raise ValueError("ECC predicate value is outside its word")
            result.extend((value >> (width - bit - 1)) & 1 for bit in range(width))
    return total if symbolic else tuple(result)


def _predicate_cost(positive: QECGateCost, controls: ControlPattern) -> QECGateCost:
    if isinstance(controls, tuple) and len(controls) == 1:
        return positive + QECGateCost(clifford=2 * (controls[0] == 0))
    return (
        positive
        + query_qec_gate_cost(ControlPredicateCall(controls))
        + query_qec_gate_cost(ControlPredicateCall(controls, adjoint=True))
    )


def _positive_cost(child: object) -> QECGateCost:
    match child:
        case ("XGate",):
            return QECGateCost(clifford=1)
        case ("Xor", RegisterType() as word):
            return QECGateCost().plus(
                source_xor_resource_formula(
                    word.num_qubits, encoding="montgomery", control_value=1
                ),
                1,
            )
        case ("Equals", RegisterType() as word):
            width = word.num_qubits
            controls: ControlPattern = (
                (1, *((0,) * width)) if isinstance(width, int) else width + 1
            )
            return (
                QECGateCost()
                .plus(
                    source_xor_resource_formula(
                        width, encoding="montgomery", control_value=1
                    ),
                    2,
                )
                .plus(source_multi_control_x_resource_formula(controls), 1)
            )
    raise NotImplementedError(f"Missing positive ECC resource owner: {child!r}")


def elliptic_curve_terminal_qec_cost(node: Hashable) -> QECGateCost:
    """Price only the constructor identities declared by the existing ECC graph.

    Typed clauses retain MSB word decoding and HasLength's unknown polarity.
    Unknown identities fail instead of receiving zero cost or an inferred gate.
    No physical instructions, global cache or reference SDK are involved.
    """
    match node:
        case ("CNOT",) | ("XGate",) | ("MultiTargetCNOT", _):
            return QECGateCost(clifford=1)
        case ("Toffoli",):
            return QECGateCost(toffoli=1)
        case ("MultiAnd", controls):
            return query_qec_gate_cost(ConjunctionCall(_pattern(controls)))
        case ("Adjoint", ("MultiAnd", controls)):
            return query_qec_gate_cost(
                ConjunctionCall(_pattern(controls), adjoint=True)
            )
        case ("MultiControlX", controls):
            return QECGateCost().plus(
                source_multi_control_x_resource_formula(_pattern(controls)), 1
            )
        case ("Equals", RegisterType() as word):
            return QECGateCost().plus(
                source_equality_resource_formula(word.num_qubits), 1
            )
        case ("ControlledViaAnd", child, clauses):
            return _predicate_cost(_positive_cost(child), _clause_pattern(clauses))
        case ("ModNeg", RegisterType() as word, modulus):
            return source_modular_negation_qec_cost(word.num_qubits, _integer(modulus))
        case ("CModNeg", RegisterType() as word, modulus, cv):
            return source_modular_negation_qec_cost(
                word.num_qubits, _integer(modulus), control_value=_activation(cv)
            )
        case ("ModSub", RegisterType() as word, modulus):
            return source_modular_subtraction_qec_cost(
                word.num_qubits, _integer(modulus)
            )
        case ("CModSub", RegisterType() as word, modulus, cv):
            return source_modular_subtraction_qec_cost(
                word.num_qubits, _integer(modulus), control_value=_activation(cv)
            )
        case ("ModAdd", width, modulus):
            return source_modular_addition_qec_cost(_integer(width), _integer(modulus))
        case ("CModAdd", RegisterType() as word, modulus, cv):
            return source_modular_addition_qec_cost(
                word.num_qubits, _integer(modulus), control_value=_activation(cv)
            )
        case ("ModDbl", RegisterType() as word, modulus):
            return source_modular_doubling_qec_cost(word.num_qubits, _integer(modulus))
        case ("Adjoint", ("ModAdd", _, _) as child) | (
            "Adjoint",
            ("ModDbl", _, _) as child,
        ):
            return elliptic_curve_terminal_qec_cost(child)
        case ("KaliskiModInverse", width, modulus, bool() as direction):
            return source_modular_inverse_qec_cost(
                _integer(width), _integer(modulus), adjoint=direction
            )
        case (
            "DirtyOutOfPlaceMontgomeryModMul",
            width,
            window,
            modulus,
            bool() as direction,
        ):
            return source_montgomery_multiplication_qec_cost(
                _integer(width), _integer(window), _integer(modulus), adjoint=direction
            )
    raise NotImplementedError(f"Missing ECC terminal resource owner: {node!r}")


def elliptic_curve_addition_qec_cost(
    width: SymbolicInt,
    modulus: SymbolicInt,
    window: SymbolicInt = 1,
    *,
    stage: int | None = None,
) -> QECGateCost:
    """Aggregate the existing root/stage graph with independent native defaults.

    This is the locked analytical QEC profile. Primitive inventories, physical
    allocation, numerical domain and all-branch cleanup remain separate evidence.
    Source default-query failures are retained by the owning terminal model.
    """
    graph = elliptic_curve_addition_parameterized_graph(
        width, modulus, window, stage=stage
    )
    result = QECGateCost()
    for child, count in graph.leaf_counts.items():
        result += elliptic_curve_terminal_qec_cost(child) * count
    return result


def elliptic_curve_window_addition_qec_cost(
    width: SymbolicInt,
    point: ECPoint,
    window: SymbolicInt,
    multiplication_window: SymbolicInt = 1,
) -> QECGateCost:
    """Compose the original lookup/add/erase defaults, with erasure model-only.

    The existing point lookup owner supplies concrete datasets or shape models.
    The locked source cannot construct a symbolic address window; preserve its
    omitted-log constructor failure rather than choosing a new default.
    """
    if is_symbolic_value(window):
        raise TypeError("'NoneType' object is not iterable")
    lookups = windowed_point_lookup_resources(width, window, point)
    result = elliptic_curve_addition_qec_cost(
        width, int(point.mod), multiplication_window
    )
    for formula in lookups.values():
        result = result.plus(formula, 1)
    return result


def elliptic_curve_phase_qec_cost(
    width: SymbolicInt,
    point: ECPoint,
    window: SymbolicInt = 1,
    multiplication_window: SymbolicInt = 1,
) -> QECGateCost:
    """Compose the original representative-point phase model, not emitted gates.

    The source omits PlusState calls from this model. Scalar ECAddR has no
    default decomposition; its absence is retained rather than priced as zero.
    """
    if window == 1:
        raise NotImplementedError("Original scalar ECAddR has no default cost body")
    addition = elliptic_curve_window_addition_qec_cost(
        width, point, window, multiplication_window
    )
    measurement = (
        QECGateCost().plus(source_measure_qft_symbolic_formula(width), 1)
        if is_symbolic_value(width)
        else query_qec_gate_cost(source_measure_qft_cost(int(width)))
    )
    return addition * (width // window) + measurement


def elliptic_curve_double_phase_qec_cost(
    width: SymbolicInt,
    base_point: ECPoint,
    public_key: ECPoint,
    window: SymbolicInt = 1,
    multiplication_window: SymbolicInt = 1,
) -> QECGateCost:
    """Use two generic-point phase queries exactly as the original grouped model.

    Raw initial states and dirty frees belong to the actual constructor, not
    this declared graph. Concrete generic-point lookup failures remain visible.
    """
    if base_point.mod != public_key.mod:
        raise ValueError("Inconsistent moduli in the two points.")
    if base_point.curve_a != public_key.curve_a:
        raise ValueError("Inconsistent curve parameters in the two points.")
    generic = ECPoint(Symbol("Rx"), Symbol("Ry"), base_point.mod, base_point.curve_a)
    return (
        elliptic_curve_phase_qec_cost(width, generic, window, multiplication_window) * 2
    )
