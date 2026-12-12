"""The program level's model: values, blocks, operations, and their signatures.

`MULTI_LEVEL_IR_ARCHITECTURE.md` section 5.2 states what this level represents --
functions, scopes, blocks and branches, typed arguments, measurement-produced
values -- and section 5.3.1 states the value and linearity rules. This module owns
that model; `verifier.py` enforces it, and `lowering.py` next door derives it from,
and back to, the public IR.

The model is deliberately small. A value is identified by the scope it was defined
in and its index within that scope, never by a name and never by object identity,
so a stale or duplicated use is a comparison rather than a reachability problem. A
block states its arguments, its operations, its terminator, and its successors
explicitly, so the control-flow graph is data rather than an interpreter's state.

Nothing here is re-exported from `flagquantum.core.ir`, recorded in
`docs/public_api_v1.json`, or reachable from `flagquantum`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from flagquantum.core.operators.schema import get_operator_schema
from flagquantum.core.types.registers import Register, RegisterType

from ...parameters import Parameter, ParameterExpression
from ...value_math import SymbolicReal
from ..diagnostics import LevelContractError, LevelDiagnostic
from .physical import (
    IsingContext,
    IsingExchange,
    RydbergContext,
    RydbergPresence,
    RydbergPulse,
    RydbergTransport,
)

#: `IR-006`'s support states, extended to the internal levels by proposal 062
#: section 3. There is no implicit lossy state and no `best_effort`.
SUPPORTED_EXACT = "supported_exact"
UNSUPPORTED_WITH_DIAGNOSTICS = "unsupported_with_diagnostics"
INVALID_INPUT = "invalid_input"

SUPPORT_STATES = (SUPPORTED_EXACT, UNSUPPORTED_WITH_DIAGNOSTICS, INVALID_INPUT)

#: Qubits and packed register words each identify one owned resource version.
#: A zero-width word retains logical ownership until verified gate lowering.
VALUE_KINDS = ("bool", "index", "scalar", "tensor", "qubit", "register")

LINEAR_VALUE_KINDS = ("qubit", "register")

TERMINATORS = ("return", "branch")

#: Program-level opcodes with semantics beyond the static circuit operator
#: vocabulary. A parameter is a compile constant that the circuit states as a
#: number or owned expression and the program states as a `scalar` value. Measurement and reset make
#: dynamic qubit and classical def-use explicit.
CONSTANT_OPCODE = "constant"
MEASURE_OPCODE = "measure"
RESET_OPCODE = "reset"


@dataclass(frozen=True)
class ValueRef:
    """Identity of one definition, plus the kind that decides its linearity."""

    scope: str
    index: int
    kind: str = "scalar"

    @property
    def linear(self) -> bool:
        """Whether this value identifies a resource that cannot be copied."""
        return self.kind in LINEAR_VALUE_KINDS


@dataclass(frozen=True)
class ConditionRef:
    """One boolean SSA value comparison inside a condition clause."""

    value: ValueRef
    equals: bool


@dataclass(frozen=True)
class Edge:
    """One control-flow edge and the values it contributes to its target."""

    target: str
    values: tuple[ValueRef, ...] = ()


@dataclass(frozen=True)
class Operation:
    """One program-level operation: what it consumes, defines, and binds.

    `operands` are the values the operation consumes and `results` the values it
    defines, positionally. A circuit opcode defines one successor per consumed
    qubit, so `results` is what makes a stale use visible: consuming a value that
    a later operation has already replaced gives that value two consumers.

    `parameters` binds every parameter the opcode declares to a `scalar` value
    rather than embedding it, and `literal` carries the owned scalar for the
    `constant` opcode that defines such a value.

    Attributes:
        opcode: A compile constant, finite call or canonical circuit opcode.
        operands: The values this operation consumes, positionally.
        results: The values this operation defines, positionally.
        parameters: Declared parameter name to the `scalar` value binding it.
        literal: The compile constant, present only on `CONSTANT_OPCODE`.
        condition_clauses: Disjunction of conjunctions over boolean SSA values.
            For ``bool_select``, choose the first operand if true and the
            second operand if false.
        callee: Same-module function name, present only for a finite call.
        register_type: Destination descriptor for a join, allocation or classical cast.
        workspace_dirty: Explicit borrowing flag for allocation or release.
        matrix: Immutable complex rows owned by an explicit unitary leaf.
        kraus: Immutable channel matrices for a materialized channel leaf.
    """

    opcode: str
    operands: tuple[ValueRef, ...] = ()
    results: tuple[ValueRef, ...] = ()
    parameters: tuple[tuple[str, ValueRef], ...] = ()
    literal: float | Parameter | ParameterExpression | None = None
    condition_clauses: tuple[tuple[ConditionRef, ...], ...] = ()
    physical_data: (
        RydbergTransport | RydbergPulse | RydbergPresence | IsingExchange | None
    ) = None

    callee: str | None = None
    register_type: RegisterType | None = None
    workspace_dirty: bool | None = None
    matrix: tuple[tuple[complex, ...], ...] | None = None
    kraus: tuple[tuple[tuple[complex, ...], ...], ...] | None = None

    def __hash__(self) -> int:
        previous: tuple[object, ...] = (
            self.opcode,
            self.operands,
            self.results,
            self.parameters,
            self.literal,
            self.condition_clauses,
        )
        if self.physical_data is not None:
            previous = (*previous, self.physical_data)
        if self.callee is not None:
            previous = (*previous, self.callee)
        if self.register_type is not None:
            previous = (*previous, self.register_type)
        if self.workspace_dirty is not None:
            previous = (*previous, self.workspace_dirty)
        if self.matrix is not None:
            previous = (*previous, self.matrix)
        return hash(previous if self.kraus is None else (*previous, self.kraus))


@dataclass(frozen=True)
class BlockRecord:
    """A block with arguments, successors and optional explicit returned values.

    An absent return tuple retains the original gate-only implicit release. An
    explicit tuple, including an empty one, participates in def-use and ownership.
    """

    name: str
    arguments: tuple[ValueRef, ...] = ()
    terminator: str = "return"
    edges: tuple[Edge, ...] = ()
    operations: tuple[Operation, ...] = ()
    return_values: tuple[ValueRef, ...] | None = None

    def __hash__(self) -> int:
        previous = (
            self.name,
            self.arguments,
            self.terminator,
            self.edges,
            self.operations,
        )
        return hash(
            previous if self.return_values is None else (*previous, self.return_values)
        )


@dataclass(frozen=True)
class BasisVectorDescriptor:
    """Retain a logical unsigned basis index and its ket/effect direction."""

    value: SymbolicReal
    state: bool = True

    def __post_init__(self) -> None:
        if type(self.value) not in (int, float):
            from sympy import Expr

            if not isinstance(self.value, Expr):
                raise ValueError(
                    "basis index requires an owned integer, float or expression"
                )
        if type(self.state) is not bool:
            raise ValueError("basis direction requires a built-in boolean")


@dataclass(frozen=True)
class FunctionRecord:
    """One function, with optional ordered ports for owned register elements.

    Empty blocks with declared registers represent a signature-only component.
    Such a declaration supplies no execution body, unlike an empty identity block.
    """

    name: str
    blocks: tuple[BlockRecord, ...]
    entry: str = "entry"
    registers: tuple[Register, ...] | None = None
    basis_vector: BasisVectorDescriptor | None = None

    def __hash__(self) -> int:
        previous = (self.name, self.blocks, self.entry)
        fields = previous if self.registers is None else (*previous, self.registers)
        return hash(
            fields if self.basis_vector is None else (*fields, self.basis_vector)
        )


@dataclass(frozen=True)
class ProgramRecord:
    """Program-level module containing finite named function definitions.

    `canonical_payload` is the canonical `CircuitIR.to_dict()` this module was
    lowered from. It is excluded from identity, because the record's operation
    graph is its semantic identity and the payload is the exact form the lowering
    is measured against.
    """

    functions: tuple[FunctionRecord, ...]
    canonical_payload: Mapping[str, Any] | None = field(
        default=None, compare=False, hash=False
    )
    physical_context: RydbergContext | IsingContext | None = None

    def __hash__(self) -> int:
        previous = (self.functions,)
        return hash(
            previous
            if self.physical_context is None
            else (*previous, self.physical_context)
        )


@dataclass(frozen=True)
class LevelConversion:
    """The outcome of crossing, or refusing to cross, a level boundary.

    Attributes:
        state: Exactly one of `SUPPORT_STATES`.
        level: The level that produced this outcome.
        record: The program-level module, present only when one was produced.
        canonical_payload: The canonical `CircuitIR.to_dict()` this result
            carries. Present when `state` is `supported_exact`, and excluded
            from equality because it is a record rather than an identity.
        diagnostics: Typed refusals, empty when `state` is `supported_exact`.
    """

    state: str
    level: str
    record: ProgramRecord | None = None
    canonical_payload: Mapping[str, Any] | None = field(
        default=None, compare=False, hash=False
    )
    diagnostics: tuple[LevelDiagnostic, ...] = ()

    def __post_init__(self) -> None:
        if self.state not in SUPPORT_STATES:
            raise LevelContractError(f"unknown support state {self.state!r}")
        if self.state == SUPPORTED_EXACT and self.diagnostics:
            raise LevelContractError(
                "a supported_exact result cannot carry diagnostics"
            )
        if self.state != SUPPORTED_EXACT and not self.diagnostics:
            raise LevelContractError(
                f"a {self.state} result must state at least one diagnostic"
            )


@dataclass(frozen=True)
class OpcodeSignature:
    """The kinds one opcode consumes and defines, plus the names it binds.

    A circuit opcode consumes one qubit value per operand and defines its successor
    value for the same qubit, which is what makes the value flow a chain rather than
    a tree: a channel maps a qubit to its successor just as a unitary does. The
    program-only signatures also type constants, measurement, and reset.

    Attributes:
        opcode: The canonical opcode this signature describes.
        parameters: The parameter names the opcode requires, positionally.
        operand_kinds: The kind each consumed value must have, positionally.
        result_kinds: The kind each defined value has, positionally.
    """

    opcode: str
    parameters: tuple[str, ...] = ()
    operand_kinds: tuple[str, ...] = ()
    result_kinds: tuple[str, ...] = ()

    @property
    def arity(self) -> int:
        """The number of operands this opcode consumes."""
        return len(self.operand_kinds)


def opcode_signature(
    opcode: str, *, arity: int | None = None
) -> OpcodeSignature | None:
    """Return the type signature of one opcode this level models.

    The canonical operator vocabulary is the one the repository already owns, so
    this reads `flagquantum.core.operator_schema` rather than restating it: a
    program-level signature that drifted from the operator manifest would silently
    retype every gate. Dynamic measurement and reset are typed explicitly above
    that vocabulary. Every other opcode outside it has no program-level signature;
    the quantum level owns the extended vocabulary.
    """
    if opcode in {"any", "kraus"} and arity is not None:
        wires = ("qubit",) * arity
        return OpcodeSignature(opcode, operand_kinds=wires, result_kinds=wires)
    if opcode == CONSTANT_OPCODE:
        return OpcodeSignature(opcode, result_kinds=("scalar",))
    if opcode == "scalar_phase":
        return OpcodeSignature(opcode, parameters=("theta",))
    if opcode in {"bool_zero", "bool_one"}:
        return OpcodeSignature(opcode, result_kinds=("bool",))
    if opcode in {"bool_xor", "bool_select"}:
        return OpcodeSignature(
            opcode, operand_kinds=("bool", "bool"), result_kinds=("bool",)
        )
    if opcode == MEASURE_OPCODE:
        return OpcodeSignature(
            opcode,
            operand_kinds=("qubit",),
            result_kinds=("qubit", "bool"),
        )
    if opcode == RESET_OPCODE:
        return OpcodeSignature(
            opcode,
            operand_kinds=("qubit",),
            result_kinds=("qubit",),
        )
    schema = get_operator_schema(opcode)
    if schema is None:
        return None
    wires = ("qubit",) * schema.arity
    return OpcodeSignature(
        opcode,
        parameters=tuple(schema.parameters),
        operand_kinds=wires,
        result_kinds=wires,
    )
