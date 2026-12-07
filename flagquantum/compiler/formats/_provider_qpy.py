"""SDK-free QPY V17 writer for a validated physical word.

Wire reference: https://quantum.cloud.ibm.com/docs/en/api/qiskit/qpy
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from itertools import groupby
from math import isfinite
from struct import pack

from ...core.ir import CircuitIR, Instruction
from ..artifacts.upstream_feedback_compilation import _encode_feedback
from ..artifacts.upstream_static_compilation import (
    _FeedbackGate,
    _FeedbackInputOperation,
    _FeedbackInputWord,
    _FeedbackPredicate,
)

_GATES = {
    "rx": b"RXGate",
    "rz": b"RZGate",
    "sx": b"SXGate",
    "x": b"XGate",
    "cx": b"CXGate",
    "cz": b"CZGate",
    "measure": b"Measure",
    "reset": b"Reset",
}
_XOR, _AND, _OR, _EQ = 3, 4, 5, 6


def _value(tag: bytes, data: bytes) -> bytes:
    return pack("!cQ", tag, len(data)) + data


def _bit(index: int) -> bytes:
    return b"xbC" + pack("!I", index)


def _literal(value: bool) -> bytes:
    return b"vbb" + pack("!?", value)


def _chain(opcode: int, expressions: Iterable[bytes]) -> bytes:
    return reduce(
        lambda left, right: b"bb" + bytes((opcode,)) + left + right, expressions
    )


def _condition(clauses: _FeedbackPredicate) -> bytes:
    return _chain(
        _OR,
        (
            _chain(
                _AND,
                (_chain(_EQ, (_bit(bit), _literal(value))) for bit, value in clause),
            )
            for clause in clauses
        ),
    )


@dataclass(frozen=True)
class _QpyBool:
    payload: bytes
    inputs: frozenset[int] = frozenset()
    depth: int = 1

    def binary(self, opcode: int, other: _QpyBool) -> _QpyBool:
        if opcode == _AND and _FALSE in (self, other):
            return _FALSE
        if opcode == _OR and _TRUE in (self, other):
            return _TRUE
        identity = _TRUE if opcode == _AND else _FALSE
        if opcode != _EQ:
            if self == identity:
                return other
            if other == identity:
                return self
            if self == other:
                return _FALSE if opcode == _XOR else self
        elif self == other:
            return _TRUE
        elif other == _TRUE:
            return self
        elif self == _TRUE and other == _FALSE:
            return _FALSE
        inputs = self.inputs | other.inputs
        depth = 1 + max(self.depth, other.depth)
        size = len(self.payload) + len(other.payload) + 3
        # The provider limits operand width. Bound repeated substitutions too,
        # since QPY stores expressions as trees and cannot share subexpressions.
        if len(inputs) > 32 or depth > 64 or size > 4096:
            raise ValueError(
                "inlined provider condition exceeds the supported expression bounds"
            )
        return _QpyBool(_chain(opcode, (self.payload, other.payload)), inputs, depth)


_TRUE, _FALSE = _QpyBool(_literal(True)), _QpyBool(_literal(False))


def _substituted_condition(
    clauses: _FeedbackPredicate | None,
    current: dict[int, _QpyBool],
) -> _QpyBool:
    if clauses is None:
        return _TRUE
    guard = _FALSE
    for clause in clauses:
        conjunct = _TRUE
        for bit, value in clause:
            conjunct = conjunct.binary(
                _AND, current[bit].binary(_EQ, _TRUE if value else _FALSE)
            )
        guard = guard.binary(_OR, conjunct)
    return guard


def _operation(
    name: bytes,
    wires: Sequence[int] = (),
    bits: Sequence[int] = (),
    params: Sequence[bytes] = (),
    condition: bytes = b"",
    controls: int = 0,
) -> bytes:
    header = pack(
        "!HHHIIBHqII",
        len(name),
        0,
        len(params),
        len(wires),
        len(bits),
        2 if condition else 0,
        0,
        0,
        controls,
        (1 << controls) - 1,
    )
    operands = b"".join(pack("!cI", b"q", wire) for wire in wires)
    operands += b"".join(pack("!cI", b"c", bit) for bit in bits)
    return header + name + condition + operands + b"".join(params)


def _register(tag: bytes, name: bytes, indices: range) -> bytes:
    header = pack("!c?IH?", tag, True, len(indices), len(name), True)
    return header + name + b"".join(pack("!q", index) for index in indices)


def _circuit(
    width: int,
    clbits: int,
    instructions: Sequence[bytes],
    registers: Sequence[bytes] = (),
) -> bytes:
    name, metadata = b"flagquantum", b"{}"
    header = pack(
        "!HcHIIQIQI",
        len(name),
        b"f",
        8,
        width,
        clbits,
        len(metadata),
        len(registers),
        len(instructions),
        0,
    )
    no_annotations_or_custom_instructions = pack("!IQ", 0, 0)
    no_calibration_or_transpiler_layout = pack("!H?iiiIi", 0, False, -1, -1, -1, 0, 0)
    return (
        header
        + name
        + pack("!d", 0.0)
        + metadata
        + b"".join(registers)
        + no_annotations_or_custom_instructions
        + b"".join(instructions)
        + no_calibration_or_transpiler_layout
    )


def _provider_gate(operation: _FeedbackInputOperation) -> _FeedbackGate:
    if len(operation) != 2 or not isinstance(operation[1], (int, type(None))):
        raise ValueError("physical provider QPY does not allow matrix instructions")
    return operation


def _instruction(
    operation: _FeedbackInputOperation,
    quantum: Callable[[int], int],
    classical: Callable[[int], int],
) -> bytes:
    if len(operation) == 3:
        sources, target, constant = operation
        terms = [_bit(classical(bit)) for bit in sources]
        if constant or not terms:
            terms.append(_literal(constant))
        return _operation(
            b"Store",
            params=(
                _value(b"x", _bit(classical(target))),
                _value(b"x", _chain(_XOR, terms)),
            ),
        )
    if not isinstance(operation[1], (int, type(None))):
        raise ValueError("physical provider QPY does not allow matrix instructions")
    (opcode, wires, values), bit = operation
    if opcode not in _GATES:
        raise ValueError(f"unsupported provider QPY gate {opcode!r}")
    if len(values) != (opcode in {"rx", "rz"}) or not all(
        isfinite(angle) for angle in values
    ):
        raise ValueError("invalid provider QPY angles")
    if len(wires) != (2 if opcode in {"cx", "cz"} else 1) or len(set(wires)) != len(
        wires
    ):
        raise ValueError("invalid provider QPY operands")
    if (bit is not None) != (opcode == "measure"):
        raise ValueError("invalid provider QPY measurement")
    return _operation(
        _GATES[opcode],
        tuple(map(quantum, wires)),
        () if bit is None else (classical(bit),),
        tuple(_value(b"f", pack("<d", angle)) for angle in values),
        controls=int(opcode in {"cx", "cz"}),
    )


def _encode_provider_qpy(
    word: _FeedbackInputWord,
    width: int,
    feedback_width: int,
    result_slots: tuple[int, ...],
    *,
    inline_stores: bool = False,
) -> bytes:
    """Encode explicit physical wires and a separate logical output register."""

    def checked(index: int, size: int) -> int:
        if type(index) is not int or not 0 <= index < size:
            raise ValueError("provider QPY operand index is out of range")
        return index

    def quantum(index: int) -> int:
        return checked(index, width)

    def classical(index: int) -> int:
        return checked(index, feedback_width)

    instructions = []
    current: dict[int, _QpyBool] = {}
    for guard, operations in word:
        if inline_stores:
            condition = _substituted_condition(guard, current)
            if len(operations) == 1 and len(operations[0]) == 3:
                sources, target, constant = operations[0]
                target = classical(target)
                if condition == _FALSE:
                    continue
                updated = _TRUE if constant else _FALSE
                for source in sources:
                    updated = updated.binary(_XOR, current[source])
                if condition != _TRUE:
                    previous = current[target]
                    updated = condition.binary(_AND, updated).binary(
                        _OR,
                        condition.binary(_EQ, _FALSE).binary(_AND, previous),
                    )
                current[target] = updated
                continue
            if condition == _FALSE:
                continue
            if condition == _TRUE:
                for operation in operations:
                    _, bit = _provider_gate(operation)
                    if type(bit) is int:
                        slot = classical(bit)
                        current[slot] = _QpyBool(_bit(slot), frozenset({slot}))
                    instructions.append(_instruction(operation, quantum, classical))
                continue
            condition_bytes = condition.payload
            bits = set(condition.inputs)
        elif guard is None:
            instructions.extend(
                _instruction(item, quantum, classical) for item in operations
            )
            continue
        else:
            condition_bytes = _condition(guard)
            bits = {classical(bit) for clause in guard for bit, _ in clause}
        wires: dict[int, int] = {}
        for operation in operations:
            if len(operation) == 3:
                sources, target, _ = operation
                bits.update(map(classical, (*sources, target)))
            else:
                (opcode, operands, _), bit = _provider_gate(operation)
                if bit is not None or opcode == "reset":
                    raise ValueError(
                        "guarded measurement and reset are unsupported by the provider"
                    )
                for operand in operands:
                    wires.setdefault(quantum(operand), len(wires))
        ordered_bits = tuple(sorted(bits))
        local = {bit: idx for idx, bit in enumerate(ordered_bits)}
        body = _circuit(
            len(wires),
            len(bits),
            [
                _instruction(item, wires.__getitem__, local.__getitem__)
                for item in operations
            ],
        )
        instructions.append(
            _operation(
                b"IfElseOp",
                tuple(wires),
                ordered_bits,
                (_value(b"q", body),),
                _value(b"x", condition_bytes),
            )
        )
    if not result_slots or len(set(result_slots)) != len(result_slots):
        raise ValueError("provider QPY requires distinct readout slots")
    instructions.extend(
        _operation(b"Measure", (quantum(wire),), (feedback_width + index,))
        for index, wire in enumerate(result_slots)
    )
    total_bits = feedback_width + len(result_slots)
    registers = [_register(b"q", b"q", range(width))]
    if feedback_width:
        registers.append(_register(b"c", b"c", range(feedback_width)))
    registers.append(_register(b"c", b"out", range(feedback_width, total_bits)))
    header = b"QISKIT" + pack("!BBBBQ", 17, 2, 6, 2, 1) + b"pq"
    return (
        header
        + pack("!Q", len(header) + 8)
        + _circuit(width, total_bits, instructions, registers)
    )


def _physical_provider_qpy(
    program: CircuitIR,
    *,
    classical_width: int,
    result_slots: tuple[int, ...],
    inline_stores: bool = False,
) -> bytes:
    """Export a verified physical program without creating a third-party circuit."""

    def anchor(op: Instruction) -> object:
        return op.metadata.get("routing_branch_anchor")

    source = replace(program, measurements=())
    word: _FeedbackInputWord = []
    for _, group in groupby(source.instructions, key=anchor):
        instructions = tuple(
            (
                replace(
                    op,
                    metadata={
                        name: value
                        for name, value in op.metadata.items()
                        if name != "routing_branch_anchor"
                    },
                )
                if "routing_branch_anchor" in op.metadata
                else op
            )
            for op in group
        )
        word.extend(_encode_feedback(replace(source, instructions=instructions)))
    return _encode_provider_qpy(
        word, source.n_wires, classical_width, result_slots, inline_stores=inline_stores
    )
