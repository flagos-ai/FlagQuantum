"""Versioned, validated intermediate representation for FlagQuantum."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, cast

from flagquantum.core.operators.schema import (
    OPERATOR_SCHEMAS,
    OperatorSchema,
    canonical_opcode,
    get_operator_schema,
)
from flagquantum.core.parameters import Parameter, ParameterExpression
from flagquantum.errors import SerializationError, ValidationError

IR_VERSION = "1.0"
_PROJECTED_SAMPLING_VIEW = "org.flagquantum.target-sampling-compilation-v1"
_PROJECTED_UNITARY_VIEW = "org.flagquantum.target-unitary-compilation-v1"
_PROJECTED_FEEDBACK_VIEW = "org.flagquantum.target-feedback-compilation-v1"
_CIRCUIT_IR_PAYLOAD_FIELDS = frozenset(
    {
        "kind",
        "version",
        "n_wires",
        "dtype",
        "shape",
        "instructions",
        "observables",
        "measurements",
        "metadata",
    }
)


class IRValidationError(ValidationError):
    """Raised when an IR object violates the versioned schema."""


class IRSerializationError(SerializationError):
    """Raised when an IR value cannot be represented deterministically."""


OpcodeSchema = OperatorSchema
OPCODE_SCHEMAS = OPERATOR_SCHEMAS


def _operand_shape(matrix: Any) -> tuple[int, ...] | None:
    """The shape of a carried operand, or None when it has no countable one.

    An operand reaches the IR as a torch tensor or a numpy array, both of which
    publish ``shape``, or behind a carrier object that exposes its tensor as
    ``.tensor``. A caller's Python sequence does not, and a channel's matrix is a
    tuple of Kraus tensors rather than one operand, so neither is counted here;
    the runtime's own operand check answers for them.
    """

    carried = getattr(matrix, "tensor", matrix)
    shape = getattr(carried, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(size) for size in shape)
    except (TypeError, ValueError):
        return None


def _normalize_wires(wires: Sequence[int], *, owner: str) -> tuple[int, ...]:
    # Packed device words already carry canonical one- and two-qubit tuples.
    if type(wires) is tuple and len(wires) in (1, 2):
        first = wires[0]
        if type(first) is int and first >= 0:
            if len(wires) == 1:
                return wires
            second = wires[1]
            if type(second) is int and second >= 0 and first != second:
                return wires
    normalized = tuple(int(wire) for wire in wires)
    if not normalized:
        raise IRValidationError(f"{owner} requires at least one qubit")
    if any(wire < 0 for wire in normalized):
        raise IRValidationError(f"{owner} qubits must be non-negative: {normalized}")
    if len(set(normalized)) != len(normalized):
        raise IRValidationError(f"{owner} cannot repeat a qubit: {normalized}")
    return normalized


def _normalize_dtype(value: Any) -> str:
    """Return an IR dtype name, refusing anything that does not name one.

    The amplitudes a circuit stores are complex, so the dtype an IR declares is one of
    ``complex64`` and ``complex128`` -- the two ``Circuit.to_ir()`` can write, because a
    ``Circuit`` itself refuses a real dtype at construction.

    Nothing owned this field.  ``CircuitIR.__post_init__`` stripped a ``torch.`` prefix
    and refused an empty string, and the supported set was enforced inline in four
    readers that did not agree: target legalization and a hybrid session each wanted the
    two complex names, while :func:`~flagquantum.runtime.backend_registry.resolve_dtype`
    also accepted ``float32`` and ``float64``, and six further sites --
    ``Circuit.from_ir`` and five executors -- resolved the name with
    ``getattr(torch, ir.dtype)``, which accepts any attribute ``torch`` happens to
    have.  So ``dtype="float32"`` was legal for a run, illegal for target
    legalization, illegal for a hybrid session, and refused by ``from_ir`` with a
    message about ``complex_dtype`` instead -- and a run silently used ``complex64``
    while the IR went on saying ``float32``.  ``dtype="banana"`` reached
    ``Unsupported dtype 'banana'.`` one layer down, or an ``AttributeError`` about
    ``torch`` from the other reader.

    ``str(self.dtype)`` also laundered the type: ``3`` became the string ``'3'`` and
    ``None`` became ``'None'``, each a dtype name nothing recognizes, stored as though
    the caller had named one.  A wrong Python type is a ``TypeError``, which is what the
    errors-module boundary reserves for it and what :func:`_normalize_count` in this
    same file already raises for one; a string that is merely not a supported name is an
    :class:`IRValidationError`.

    ``resolve_dtype`` is deliberately left accepting ``float32`` and ``float64``.  It
    answers a different question -- which pair of torch dtypes a *requested* dtype
    resolves to -- and its caller merges two fields with
    ``resolve_dtype(options.get("dtype") or ir.dtype)``, where the request may
    legitimately be a real dtype.  Only the IR side of that merge is narrowed here.
    """

    if not isinstance(value, str):
        raise TypeError(f"IR dtype must be a str, got {type(value).__name__}")
    # Kept for a string that already names a legal dtype; it is an affordance, not the
    # whole of what this function does with the value.
    dtype = value.removeprefix("torch.")
    if not dtype:
        raise IRValidationError("IR dtype cannot be empty")
    if dtype not in _IR_DTYPES:
        expected = ", ".join(repr(name) for name in _IR_DTYPES)
        raise IRValidationError(
            f"IR dtype {dtype!r} is not supported; expected {expected}"
        )
    return dtype


def _normalize_count(value: Any, *, what: str) -> int:
    """Return a count as an integer, refusing anything that does not denote one.

    A circuit width is a number of qubits and a ``shape`` entry is a dimension, so a
    value that is not exactly an integer is not a count.  ``int(value)`` accepted ``2.7`` as
    ``2``, ``"3"`` as ``3`` and ``True`` as ``1``, which silently rewrote the width of
    the program the caller described and then executed it at that other width.  Only
    values that already denote an integer are accepted, through the interpreter's own
    ``__index__`` protocol, which admits NumPy integers and zero-dimensional torch
    integer tensors while refusing floats and strings.  ``bool`` is refused although it
    satisfies ``operator.index``, for the reason :func:`_normalize_shots` gives: it is
    a flag rather than a count, and the other count-taking entry points in this package
    refuse it too.

    ``TypeError`` reports a wrong Python type, which is what the errors-module boundary
    reserves for it; a magnitude is the caller's to check.
    """

    if isinstance(value, bool):
        raise TypeError(f"{what} must be an integer, not a bool")
    try:
        count = operator.index(value)
    except TypeError:
        raise TypeError(
            f"{what} must be an integer, got {type(value).__name__}"
        ) from None
    return int(count)


def _normalize_shots(shots: Any) -> int | None:
    """Return ``shots`` as a shot count, refusing anything that is not one.

    ``shots`` says how many times a program is run, so a value that is not exactly a
    positive integer is not a shot count.  A float, a string or a ``Decimal`` is refused
    rather than rounded, because rounding it would run a different number of shots than
    the caller wrote while reporting the result as the requested one.  ``bool`` is
    refused although it satisfies ``operator.index``: ``int(True) == 1`` is not a caller
    asking for a single shot, and every other count-taking entry point in this package
    refuses it for the same reason.
    """

    if shots is None:
        return None
    if isinstance(shots, bool):
        raise TypeError("measurement shots must be an integer or None, not a bool")
    try:
        # `operator.index` is the protocol for "I am exactly an integer", so it accepts
        # the scalar integer types other arrays and tensors provide.
        count = operator.index(shots)
    except TypeError:
        raise TypeError(
            f"measurement shots must be an integer or None, got {type(shots).__name__}"
        ) from None
    if count <= 0:
        raise IRValidationError("measurement shots must be a positive integer")
    return int(count)


# NumPy spells the element kind as a code: complex, unicode, bytes, object,
# datetime, timedelta and void are not real numbers.  Torch has no ``kind``, so a
# bool is recognised by name instead.
_NON_REAL_DTYPE_KINDS = frozenset("cUSOMmV")
_BOOL_DTYPE_NAMES = frozenset({"bool", "torch.bool"})

# An IR describes amplitudes, so the dtype it names is complex.  A tuple rather than a
# set, because the message lists the names and a set would list them in an order that
# changes between runs.
_IR_DTYPES = ("complex64", "complex128")


def _dtype_holds_real_numbers(dtype: Any) -> bool:
    """Return whether an array-like element ``dtype`` describes real numbers."""

    if getattr(dtype, "is_complex", False):
        return False
    if str(dtype) in _BOOL_DTYPE_NAMES:
        return False
    return getattr(dtype, "kind", None) not in _NON_REAL_DTYPE_KINDS


def _is_being_traced(value: Any) -> bool:
    """Return whether ``value`` denotes a magnitude that is not known yet.

    ``Module`` compiles a circuit builder with ``make_fx``, which hands the builder a
    real tensor and refuses to let it be read: ``bool(tensor)`` fails so that a value
    cannot be baked into the traced program as a branch.  ``compile_quantum_kernel``
    does the same under ``jax.jit``, which hands the builder a tracer.  An angle
    written either way has no magnitude to check while the program is built -- the
    value that will be used is bound when the program runs, and ``Module`` and the JAX
    executor own that boundary -- so this check defers rather than reading a sample of
    it.

    Each framework is asked the way it can be asked.  Torch is asked about its
    *mode*, which is what makes a tensor a proxy.  JAX has no equivalent mode question
    left to ask, so the *value* is asked instead, and JAX's tracer class is read out of
    ``sys.modules``: a tracer cannot exist unless JAX has already been imported, so
    that reads the class without this module importing JAX, which is an optional extra.

    A mode is asked, instead of a failed read being caught and treated as this case,
    because a read that fails outside tracing is a defect of its own and must not be
    waved through as an unknown magnitude.
    """

    try:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
    except ImportError:
        # A torch without ``fx`` has no tracing to detect, and refusing every angle
        # over a missing optional module would be a worse failure than this check.
        pass
    else:
        if get_proxy_mode() is not None:
            return True
    jax = sys.modules.get("jax")
    tracer = getattr(getattr(jax, "core", None), "Tracer", None)
    return tracer is not None and isinstance(value, tracer)


def _holds_only_finite_values(value: Any) -> bool:
    """Return whether every real number ``value`` carries is finite.

    ``math.isfinite`` answers for a scalar.  A value too large for a float raises
    ``OverflowError`` instead of answering, and that is its own answer: it is finite
    and merely outside float range, so a range check would be reading a different
    question into this one.

    An array-like is asked in whichever of two generic ways it offers rather than by
    type, so no import is needed for any of them.  ``isfinite()`` covers a torch tensor
    and this package's own carrier, and a zero-dimensional value of any other array
    library is read as the scalar it is, through ``item()`` -- that is how a NumPy
    array and a JAX array are read without importing either.

    Walking as a sequence is the last way, and it is the only one a zero-dimensional
    value cannot take: ``iter`` over one raises ``TypeError`` rather than yielding it,
    so a value that reports ``ndim == 0`` must not reach that branch.  A lane that
    installs ``torch`` and little else still has to collect this module, which is why
    the ways are asked for rather than looked up by type.

    A traced carrier is not asked at all: see :func:`_is_being_traced`.
    """

    if isinstance(value, Real):
        try:
            return math.isfinite(value)
        except OverflowError:
            return True
    if _is_being_traced(value):
        return True
    isfinite = getattr(value, "isfinite", None)
    if callable(isfinite):
        return bool(isfinite().all())
    if getattr(value, "ndim", None) == 0:
        scalar = getattr(value, "item", None)
        if callable(scalar):
            try:
                return math.isfinite(scalar())
            except OverflowError:
                return True
    return all(_holds_only_finite_values(item) for item in value)


def _require_finite_angle(value: Any, *, owner: str) -> None:
    """Refuse a gate angle that is not a finite real number."""

    if _holds_only_finite_values(value):
        return
    if isinstance(value, Real):
        raise IRValidationError(f"{owner} must be a finite real number, got {value!r}")
    raise IRValidationError(
        f"{owner} must be a finite real number, got a non-finite {type(value).__name__}"
    )


def _normalize_angle(value: Any, *, opcode: str, parameter: str) -> None:
    """Check that a gate parameter is a real angle, without rewriting it.

    Every parameter in the operator registry has to denote a finite real number.
    For a gate that number is a rotation angle; for a channel it is a probability
    or a damping rate, and the ``[0, 1]`` range is left to the channel factory
    because that is where the number's physical meaning lives.  The refusal names
    the opcode as the registry classifies it, so a channel mistake is not reported
    as a gate.  ``Circuit.ry(0, "0.3")`` stored the string, and the only
    reader was the simulator: the failure surfaced as ``ExecutionError: planned
    execution failed`` wrapping ``TypeError: new(): invalid data type 'str'``, which
    reports neither the gate nor the parameter.  ``ry(0, True)`` was worse than a late
    failure, because ``True`` became the angle one radian and the run succeeded.

    The value is checked and returned unchanged: only the simulator knows the batch
    size that decides how many angles one gate may carry, so length and shape stay
    that side of the boundary, and a bound tensor keeps its autograd identity.
    ``Parameter`` and ``ParameterExpression`` are accepted because they are angles
    whose value arrives later, at bind time, and a sequence of angles is checked
    element by element because that is how a per-batch angle is written.

    A wrong Python type is a ``TypeError``, which is what the errors-module boundary
    reserves for it; ``bool`` is refused although it is a real number, for the reason
    :func:`_normalize_count` gives -- it is a flag rather than an angle.  ``str``,
    ``bytes`` and ``bytearray`` are refused before the sequence branch, so that
    ``b"0"`` cannot iterate into ``48`` and be read as one.

    A real number of the wrong *magnitude* is a different mistake and gets the class
    the boundary reserves for a value: ``nan``, ``inf`` and ``-inf`` are not angles,
    and they used to be stored and executed, so ``ry(0, nan)`` returned a NaN
    distribution as its result while ``ry(0, nan).counts(64)`` failed a layer below
    the mistake in ``torch.multinomial``, naming neither the gate nor the parameter.
    That is an :class:`IRValidationError`, which is what :func:`_normalize_shots`
    raises for a magnitude in this same file.

    The magnitude is the one thing here that can be a fact about a *traced* value, and
    a traced angle has none yet, so :func:`_is_being_traced` defers it.  The type
    rules above are untouched by that: a type is static, so they hold on every path.
    """

    if type(value) is float and math.isfinite(value):
        return
    schema = get_operator_schema(opcode)
    kind = "channel" if schema is not None and schema.channel else "gate"
    owner = f"{kind} {opcode!r} parameter {parameter!r}"
    if isinstance(value, (Parameter, ParameterExpression)):
        return
    if isinstance(value, bool):
        raise TypeError(f"{owner} must be a real number, not a bool")
    if isinstance(value, Real):
        _require_finite_angle(value, owner=owner)
        return
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{owner} must be a real number, got {type(value).__name__}")
    # An array, a tensor and this package's own Double-Single carrier all report an
    # element dtype, which is what says whether the numbers inside are real.
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        if not _dtype_holds_real_numbers(dtype):
            raise TypeError(
                f"{owner} must be a real number, got a {dtype} {type(value).__name__}"
            )
        _require_finite_angle(value, owner=owner)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _normalize_angle(item, opcode=opcode, parameter=parameter)
        return
    raise TypeError(f"{owner} must be a real number, got {type(value).__name__}")


@dataclass(frozen=True)
class Instruction:
    """Backend-neutral operation with opcode and parameter contracts."""

    name: str
    wires: tuple[int, ...]
    params: Mapping[str, Any] = field(default_factory=dict)
    matrix: Any | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Canonical device gates dominate materialization of routed words.
        # Check the fixed arity and finite numeric parameter directly. Keep
        # each instruction's parameter and metadata dictionaries independent.
        if (
            type(self.name) is str
            and self.name in ("cx", "rz", "sx", "x")
            and self.matrix is None
            and type(self.metadata) is dict
            and not self.metadata
            and type(self.params) is dict
            and type(self.wires) is tuple
            and len(self.wires) == (2 if self.name == "cx" else 1)
            and type(self.wires[0]) is int
            and self.wires[0] >= 0
            and (
                self.name != "cx"
                or (
                    type(self.wires[1]) is int
                    and self.wires[1] >= 0
                    and self.wires[1] != self.wires[0]
                )
            )
            and (
                (self.name != "rz" and not self.params)
                or (
                    self.name == "rz"
                    and len(self.params) == 1
                    and type(self.params.get("theta")) is float
                    and math.isfinite(self.params["theta"])
                )
            )
        ):
            object.__setattr__(self, "params", self.params.copy())
            object.__setattr__(self, "metadata", {})
            return

        name = canonical_opcode(self.name)
        if not name:
            raise IRValidationError("instruction opcode cannot be empty")
        object.__setattr__(self, "name", name)
        object.__setattr__(
            self,
            "wires",
            (
                ()
                if name == "classical_xor" and not self.wires
                else _normalize_wires(self.wires, owner=f"instruction {name!r}")
            ),
        )
        object.__setattr__(self, "params", dict(self.params))
        object.__setattr__(self, "metadata", dict(self.metadata))

        if name == "classical_xor":
            from flagquantum.core.classical.dataflow import parse_classical_xor

            parse_classical_xor(self)
            return

        schema = OPERATOR_SCHEMAS.get(name)
        is_channel = bool(self.metadata.get("is_channel"))
        is_dynamic = bool(self.metadata.get("is_dynamic"))
        if (
            name in ("selected_majorana_fermion", "select_pauli_lcu")
            and self.matrix is None
        ):
            control_width = self.params.get("control_width")
            selection_width = self.params.get("selection_width")
            target_width = self.params.get("target_width")
            if (
                type(control_width) is not int
                or type(selection_width) is not int
                or type(target_width) is not int
                or control_width < 0
                or selection_width < 0
                or not self.wires
                or target_width < 0
                or (name == "selected_majorana_fermion" and target_width == 0)
                or control_width + selection_width + target_width != len(self.wires)
                or len(set(self.wires)) != len(self.wires)
                or is_channel
                or is_dynamic
            ):
                raise IRValidationError(f"invalid {name} operands")
            if name == "selected_majorana_fermion":
                if (target_width - 1).bit_length() > selection_width or self.params.get(
                    "target_gate"
                ) not in ("X", "Y", "Z"):
                    raise IRValidationError(f"invalid {name} operands")
            else:
                words = self.params.get("select_unitaries")
                control_val = self.params.get("control_val")
                if (
                    control_width != int(control_val is not None)
                    or (
                        control_val is not None
                        and (type(control_val) is not int or control_val not in (0, 1))
                    )
                    or not isinstance(words, tuple)
                    or not words
                    or (len(words) - 1).bit_length() > selection_width
                    or any(
                        not isinstance(word, str)
                        or len(word.removeprefix("-")) != target_width
                        or any(
                            letter not in "IXYZ" for letter in word.removeprefix("-")
                        )
                        for word in words
                    )
                ):
                    raise IRValidationError(f"invalid {name} parameters")
        elif (
            schema is None and self.matrix is None and not is_channel and not is_dynamic
        ):
            raise IRValidationError(
                f"unknown opcode {name!r}; custom operations require an explicit matrix"
            )
        if schema is not None:
            if len(self.wires) != schema.arity:
                raise IRValidationError(
                    f"opcode {name!r} requires {schema.arity} qubit(s), got {len(self.wires)}"
                )
            # A gate has one representation, so every parameter it declares is
            # required. A channel has two: the declared probability or rate, and the
            # Kraus operators those were turned into. An instruction that already
            # carries the operators is the channel, and requiring the numbers again
            # would make an IR written before channel opcodes declared them
            # unreadable under an exact-match IR version. What a channel with no
            # operators has to define it is its parameters, so there they are
            # required -- earlier than the executor's own refusal to run one.
            materialized = schema.channel and self.matrix is not None
            if not materialized and schema.parameters:
                missing = tuple(
                    key for key in schema.parameters if key not in self.params
                )
                if missing:
                    raise IRValidationError(
                        f"opcode {name!r} is missing parameter(s): {', '.join(missing)}"
                    )
            for parameter in schema.parameters:
                if parameter in self.params:
                    _normalize_angle(
                        self.params[parameter], opcode=name, parameter=parameter
                    )
        # An operand the runtime cannot apply is a malformed argument to
        # `Circuit.gate`, and this is the earliest stage that can know it. The
        # entry count is the same quantity `_dense_operator` compares against
        # `4 ** arity`, so nothing is refused here that the runtime would accept;
        # what changes is where the refusal happens and that it names the operand.
        # The classifier is read first: a channel's matrix is a Kraus tuple, not
        # an operand (proposal 071, Decision 6).
        if self.matrix is not None and not is_channel:
            shape = _operand_shape(self.matrix)
            if shape is not None:
                entries = math.prod(shape)
                expected = 4 ** len(self.wires)
                if entries != expected:
                    raise IRValidationError(
                        f"the custom operation {name!r} on qubits "
                        f"{tuple(self.wires)} carries a matrix of shape {shape}; "
                        f"an operand on {len(self.wires)} qubit(s) must supply "
                        f"{expected} entries, and this one supplies {entries}"
                    )


@dataclass(frozen=True)
class ObservableNode:
    """Observable requested from the circuit state."""

    name: str
    wires: tuple[int, ...]
    coefficient: Any = 1.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name = str(self.name).strip().lower()
        if not name:
            raise IRValidationError("observable name cannot be empty")
        object.__setattr__(self, "name", name)
        object.__setattr__(
            self, "wires", _normalize_wires(self.wires, owner=f"observable {name!r}")
        )
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class MeasurementNode:
    """Measurement requested from an executor."""

    kind: str
    wires: tuple[int, ...]
    shots: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        kind = str(self.kind).strip().lower()
        if not kind:
            raise IRValidationError("measurement kind cannot be empty")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(
            self, "wires", _normalize_wires(self.wires, owner=f"measurement {kind!r}")
        )
        object.__setattr__(self, "shots", _normalize_shots(self.shots))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class CircuitIR:
    """Canonical FlagQuantum IR v1 consumed by compiler and executors."""

    n_wires: int
    instructions: tuple[Instruction, ...]
    version: str = IR_VERSION
    dtype: str = "complex64"
    shape: tuple[int, ...] = ()
    observables: tuple[ObservableNode, ...] = ()
    measurements: tuple[MeasurementNode, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n_wires = _normalize_count(self.n_wires, what="n_wires")
        if n_wires <= 0:
            raise IRValidationError(f"n_wires must be positive, got {n_wires}")
        if str(self.version) != IR_VERSION:
            raise IRValidationError(
                f"unsupported IR version {self.version!r}; supported version is {IR_VERSION!r}"
            )
        object.__setattr__(self, "n_wires", n_wires)
        object.__setattr__(self, "version", IR_VERSION)
        object.__setattr__(self, "instructions", tuple(self.instructions))
        object.__setattr__(self, "observables", tuple(self.observables))
        object.__setattr__(self, "measurements", tuple(self.measurements))
        object.__setattr__(self, "metadata", dict(self.metadata))
        dtype = _normalize_dtype(self.dtype)
        object.__setattr__(self, "dtype", dtype)
        shape = tuple(
            _normalize_count(size, what="IR shape dimension") for size in self.shape
        ) or (2**n_wires,)
        if any(size <= 0 for size in shape):
            raise IRValidationError(f"IR shape dimensions must be positive: {shape}")
        object.__setattr__(self, "shape", shape)
        self.validate()

    def validate(self) -> "CircuitIR":
        for owner, nodes in (
            ("instruction", self.instructions),
            ("observable", self.observables),
            ("measurement", self.measurements),
        ):
            for index, raw_node in enumerate(nodes):
                node: Any = raw_node
                # Avoid a generator and tuple per valid gate. Retain every
                # offending wire, in order, in the first invalid node.
                outside: list[int] | None = None
                for wire in node.wires:
                    if wire >= self.n_wires:
                        if outside is None:
                            outside = []
                        outside.append(wire)
                if outside is not None:
                    raise IRValidationError(
                        f"{owner} {index} references qubit(s) {tuple(outside)} outside "
                        f"circuit range [0, {self.n_wires - 1}]"
                    )
        return self

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "flagquantum.circuit_ir",
            "version": self.version,
            "n_wires": self.n_wires,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "instructions": [_instruction_to_dict(item) for item in self.instructions],
            "observables": [_observable_to_dict(item) for item in self.observables],
            "measurements": [_measurement_to_dict(item) for item in self.measurements],
            "metadata": _encode_value(self.metadata),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            indent=indent,
            separators=(",", ":") if indent is None else None,
            sort_keys=True,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CircuitIR":
        unknown = sorted(set(payload) - _CIRCUIT_IR_PAYLOAD_FIELDS)
        if unknown:
            raise IRSerializationError(
                "serialized CircuitIR contains unknown field(s): " + ", ".join(unknown)
            )
        if payload.get("kind") != "flagquantum.circuit_ir":
            raise IRSerializationError(
                "serialized payload is not a FlagQuantum CircuitIR"
            )
        return cls(
            n_wires=payload["n_wires"],
            instructions=tuple(
                _instruction_from_dict(item) for item in payload.get("instructions", ())
            ),
            version=str(payload.get("version", "")),
            dtype=payload.get("dtype", ""),
            shape=tuple(payload.get("shape", ())),
            observables=tuple(
                _observable_from_dict(item) for item in payload.get("observables", ())
            ),
            measurements=tuple(
                _measurement_from_dict(item) for item in payload.get("measurements", ())
            ),
            metadata=_decode_value(payload.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, text: str) -> "CircuitIR":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise IRSerializationError(f"invalid CircuitIR JSON: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise IRSerializationError("serialized CircuitIR must be a JSON object")
        return cls.from_dict(payload)

    def __iter__(self) -> Iterator[Instruction]:
        return iter(self.instructions)

    def __len__(self) -> int:
        return len(self.instructions)


def _encode_value(value: Any) -> Any:
    # Exact built-ins have fixed encodings; subclasses retain protocol precedence.
    if value is None:
        return None
    value_type = type(value)
    if (
        value_type is str
        or value_type is int
        or value_type is float
        or value_type is bool
    ):
        return value
    if value_type is dict:
        return {str(key): _encode_value(item) for key, item in value.items()}
    if value_type is tuple or value_type is list:
        return [_encode_value(item) for item in value]
    if isinstance(value, Parameter):
        return {"$parameter": value.name}
    if isinstance(value, ParameterExpression):
        return {
            "$expression": {
                "op": value.op,
                "args": [_encode_value(item) for item in value.args],
            }
        }
    if isinstance(value, complex):
        return {"$complex": [value.real, value.imag]}
    if isinstance(value, Mapping):
        return {str(key): _encode_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode_value(item) for item in value]
    if hasattr(value, "detach") and hasattr(value, "tolist"):
        tensor = value.detach().cpu()
        return {
            "$tensor": {
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "shape": list(tensor.shape),
                "data": _encode_value(tensor.tolist()),
            }
        }
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise IRSerializationError(
        f"value of type {type(value).__name__} is not deterministically serializable"
    )


def _decode_value(value: Any) -> Any:
    # An immutable program artifact freezes JSON arrays as tuples.
    if isinstance(value, (list, tuple)):
        return tuple(_decode_value(item) for item in value)
    if not isinstance(value, Mapping):
        return value
    if "$parameter" in value:
        return Parameter(str(value["$parameter"]))
    if "$expression" in value:
        expression = value["$expression"]
        return ParameterExpression(
            str(expression["op"]),
            tuple(_decode_value(item) for item in expression["args"]),
        )
    if "$complex" in value:
        real, imaginary = value["$complex"]
        return complex(real, imaginary)
    if "$tensor" in value:
        tensor = value["$tensor"]
        try:
            import torch

            dtype = getattr(torch, str(tensor["dtype"]))
            return torch.tensor(_decode_value(tensor["data"]), dtype=dtype).reshape(
                tuple(int(item) for item in tensor["shape"])
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise IRSerializationError(f"invalid tensor encoding: {exc}") from exc
    return {str(key): _decode_value(item) for key, item in value.items()}


def _has_plain_literal_encoding(value: object) -> bool:
    """Recognize owned literals fixed by the encode/decode pair."""
    kind = type(value)
    if value is None or kind is str or kind is int or kind is bool:
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is tuple:
        return all(_has_plain_literal_encoding(item) for item in value)
    if type(value) is dict:
        # A reserved object key can make the decoder interpret a value as a tag.
        return all(
            type(key) is str
            and not key.startswith("$")
            and _has_plain_literal_encoding(item)
            for key, item in value.items()
        )
    return False


def _has_plain_instruction_encoding(instruction: Instruction) -> bool:
    """Check the codec and constructor preconditions for a matrix-free row."""
    if (
        type(instruction) is not Instruction
        or type(instruction.name) is not str
        or canonical_opcode(instruction.name) != instruction.name
        or instruction.matrix is not None
        or type(instruction.wires) is not tuple
        or any(type(wire) is not int or wire < 0 for wire in instruction.wires)
        or len(set(instruction.wires)) != len(instruction.wires)
        or type(instruction.params) is not dict
        or type(instruction.metadata) is not dict
        or not _has_plain_literal_encoding(instruction.params)
        or not _has_plain_literal_encoding(instruction.metadata)
    ):
        return False
    name = instruction.name
    if name == "classical_xor":
        # The classical-control validator also checks the constructor's XOR contract.
        return not instruction.wires
    if not instruction.wires or name in {
        "selected_majorana_fermion",
        "select_pauli_lcu",
    }:
        return False
    schema = OPCODE_SCHEMAS.get(name)
    if schema is None:
        return (
            name in {"measure", "reset"}
            and instruction.metadata.get("is_dynamic") is True
        )
    if len(instruction.wires) != schema.arity:
        return False
    for parameter in schema.parameters:
        angle = instruction.params.get(parameter)
        if type(angle) not in (int, float):
            return False
        try:
            if not math.isfinite(cast(int | float, angle)):
                return False
        except OverflowError:
            return False
    return True


def _has_plain_circuit_encoding(program: CircuitIR) -> bool:
    """Recognize the plain circuit codec subset before validating its data flow."""
    return (
        type(program) is CircuitIR
        and type(program.version) is str
        and program.version == IR_VERSION
        and type(program.dtype) is str
        and program.dtype in _IR_DTYPES
        and type(program.n_wires) is int
        and program.n_wires > 0
        and type(program.shape) is tuple
        and bool(program.shape)
        and all(type(size) is int and size > 0 for size in program.shape)
        and type(program.instructions) is tuple
        and type(program.observables) is tuple
        and not program.observables
        and type(program.measurements) is tuple
        and not program.measurements
        and type(program.metadata) is dict
        and _has_plain_literal_encoding(program.metadata)
        and all(
            _has_plain_instruction_encoding(instruction)
            for instruction in program.instructions
        )
    )


def _instruction_to_dict(item: Instruction) -> dict[str, Any]:
    return {
        "opcode": item.name,
        "wires": list(item.wires),
        "params": _encode_value(item.params),
        "matrix": _encode_value(item.matrix),
        "metadata": _encode_value(item.metadata),
    }


def _untagged_wire_metadata(value: object) -> bool:
    if type(value) is list:
        return all(_untagged_wire_metadata(item) for item in value)
    if type(value) is dict:
        return all(
            type(key) is str
            and not key.startswith("$")
            and _untagged_wire_metadata(item)
            for key, item in value.items()
        )
    return _has_plain_literal_encoding(value) and type(value) is not tuple


def _canonical_plain_gate_payload(row: object, width: int) -> bool:
    if type(row) is not dict or row.keys() != {
        "opcode",
        "wires",
        "params",
        "matrix",
        "metadata",
    }:
        return False
    name, wires, params = row["opcode"], row["wires"], row["params"]
    if (
        type(name) is not str
        or name in {"selected_majorana_fermion", "select_pauli_lcu"}
        or type(wires) is not list
        or not wires
        or row["matrix"] is not None
        or row["metadata"] != {}
        or type(params) is not dict
    ):
        return False
    schema = OPCODE_SCHEMAS.get(name)
    if (
        schema is None
        or not schema.unitary
        or len(wires) != schema.arity
        or any(type(wire) is not int or not 0 <= wire < width for wire in wires)
        or len(set(wires)) != len(wires)
        or len(params) != len(schema.parameters)
    ):
        return False
    for parameter in schema.parameters:
        angle = params.get(parameter)
        if type(angle) not in (float, int):
            return False
        try:
            if not math.isfinite(cast(int | float, angle)):
                return False
        except OverflowError:
            return False
    return True


def _canonical_plain_sampling_payload(payload: dict[str, Any]) -> bool:
    """Validate a strict JSON snapshot for exact round-trip sampling semantics."""
    if payload.keys() != _CIRCUIT_IR_PAYLOAD_FIELDS:
        return False
    width, shape = payload["n_wires"], payload["shape"]
    instructions, measurements = payload["instructions"], payload["measurements"]
    if (
        payload["kind"] != "flagquantum.circuit_ir"
        or payload["version"] != IR_VERSION
        or payload["dtype"] not in _IR_DTYPES
        or type(width) is not int
        or width < 1
        or type(shape) is not list
        or not shape
        or any(type(size) is not int or size < 1 for size in shape)
        or payload["observables"] != []
        or type(measurements) is not list
        or type(instructions) is not list
        or type(payload["metadata"]) is not dict
        or not _untagged_wire_metadata(payload["metadata"])
    ):
        return False
    if measurements:
        row = measurements[0]
        if (
            len(measurements) != 1
            or type(row) is not dict
            or row.keys() != {"kind", "wires", "shots", "metadata"}
            or row["kind"] != "samples"
            or row["shots"] is not None
            or row["metadata"] != {}
            or type(row["wires"]) is not list
            or len(row["wires"]) != width
            or any(
                type(wire) is not int or wire != index
                for index, wire in enumerate(row["wires"])
            )
        ):
            return False
    return all(_canonical_plain_gate_payload(row, width) for row in instructions)


def _instruction_from_dict(payload: Mapping[str, Any]) -> Instruction:
    return Instruction(
        name=str(payload.get("opcode", "")),
        wires=tuple(int(item) for item in payload.get("wires", ())),
        params=_decode_value(payload.get("params", {})),
        matrix=_decode_value(payload.get("matrix")),
        metadata=_decode_value(payload.get("metadata", {})),
    )


def _observable_to_dict(item: ObservableNode) -> dict[str, Any]:
    return {
        "name": item.name,
        "wires": list(item.wires),
        "coefficient": _encode_value(item.coefficient),
        "metadata": _encode_value(item.metadata),
    }


def _observable_from_dict(payload: Mapping[str, Any]) -> ObservableNode:
    return ObservableNode(
        name=str(payload.get("name", "")),
        wires=tuple(int(item) for item in payload.get("wires", ())),
        coefficient=_decode_value(payload.get("coefficient", 1.0)),
        metadata=_decode_value(payload.get("metadata", {})),
    )


def _measurement_to_dict(item: MeasurementNode) -> dict[str, Any]:
    return {
        "kind": item.kind,
        "wires": list(item.wires),
        "shots": item.shots,
        "metadata": _encode_value(item.metadata),
    }


def _measurement_from_dict(payload: Mapping[str, Any]) -> MeasurementNode:
    return MeasurementNode(
        kind=str(payload.get("kind", "")),
        wires=tuple(int(item) for item in payload.get("wires", ())),
        shots=_normalize_shots(payload.get("shots")),
        metadata=_decode_value(payload.get("metadata", {})),
    )


def from_engine_qir(n_qubits: int, qir: Sequence[Mapping[str, Any]]) -> CircuitIR:
    """Normalize rich circuit QIR into validated canonical FlagQuantum IR."""

    instructions: list[Instruction] = []
    for item in qir:
        params = dict(item.get("parameters", {}) or {})
        metadata = {
            key: item[key]
            for key in ("split", "mpo", "diagonal", "is_channel")
            if key in item
        }
        instructions.append(
            Instruction(
                name=str(item.get("name", "")),
                wires=tuple(int(qubit) for qubit in item.get("index", ())),
                params=params,
                matrix=item.get("gate"),
                metadata=metadata,
            )
        )
    return CircuitIR(n_wires=int(n_qubits), instructions=tuple(instructions))


def _reject_native_circuit_input(program: Any) -> None:
    """Keep native-program refusal in Core for circuit workflow consumers."""
    if type(program) is CircuitIR:
        return

    from flagquantum.core.ising import IsingBraidProgram
    from flagquantum.errors import CapabilityError

    if isinstance(program, IsingBraidProgram):
        raise CapabilityError("native Ising braids cannot execute as circuits")

    # A ProgramRecord or RydbergProgram cannot exist before its defining
    # module loads. Ordinary gate circuits need neither physical IR nor its
    # verifier. Check the source and any non-circuit to_ir() result separately.
    if (
        "flagquantum.core.ir.program.model" not in sys.modules
        and "flagquantum.core.rydberg" not in sys.modules
    ):
        return

    from flagquantum.core.ir.program.model import ProgramRecord
    from flagquantum.core.ir.program.physical import IsingContext, is_physical_record
    from flagquantum.core.rydberg import RydbergProgram

    if isinstance(program, ProgramRecord) and isinstance(
        program.physical_context, IsingContext
    ):
        raise CapabilityError("native Ising braids cannot execute as circuits")

    if isinstance(program, RydbergProgram) or (
        isinstance(program, ProgramRecord) and is_physical_record(program)
    ):
        raise CapabilityError(
            "native Rydberg timelines cannot execute as circuits; use flagquantum.runtime.evolution"
        )


def ensure_circuit_ir(program: Any) -> CircuitIR:
    """Return validated canonical IR or reject an unsupported executor input."""

    _reject_native_circuit_input(program)
    candidate = program.to_ir() if hasattr(program, "to_ir") else program
    if not isinstance(candidate, CircuitIR):
        _reject_native_circuit_input(candidate)
        raise TypeError(
            "FlagQuantum executors require CircuitIR or an object exposing to_ir()"
        )
    return candidate.validate()


def _is_projected_sampling_view(program: object) -> bool:
    return (
        isinstance(program, CircuitIR) and _PROJECTED_SAMPLING_VIEW in program.metadata
    )


def _is_projected_unitary_view(program: object) -> bool:
    return (
        isinstance(program, CircuitIR) and _PROJECTED_UNITARY_VIEW in program.metadata
    )


def _is_projected_feedback_view(program: object) -> bool:
    return (
        isinstance(program, CircuitIR) and _PROJECTED_FEEDBACK_VIEW in program.metadata
    )


__all__ = [
    "IR_VERSION",
    "IRSerializationError",
    "IRValidationError",
    "OpcodeSchema",
    "OPCODE_SCHEMAS",
    "Instruction",
    "ObservableNode",
    "MeasurementNode",
    "CircuitIR",
    "ensure_circuit_ir",
    "from_engine_qir",
]

# Preserve frozen public qualified names and Python serialization identities.
IRValidationError.__module__ = "flagquantum.core.ir"
IRSerializationError.__module__ = "flagquantum.core.ir"
Instruction.__module__ = "flagquantum.core.ir"
ObservableNode.__module__ = "flagquantum.core.ir"
MeasurementNode.__module__ = "flagquantum.core.ir"
CircuitIR.__module__ = "flagquantum.core.ir"
from_engine_qir.__module__ = "flagquantum.core.ir"
ensure_circuit_ir.__module__ = "flagquantum.core.ir"
