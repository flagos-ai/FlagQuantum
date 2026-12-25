"""Adapters from FlagQuantum circuit IR to drawer input objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

from flagquantum.core.operators.schema import get_operator_schema


@dataclass(frozen=True)
class DrawableCircuit:
    """Minimal drawer-facing view for circuits, IR, plans, and device objects."""

    n_qubits: int
    op_history: tuple[dict[str, Any], ...]


def _parameter_values(name: str, params: Mapping[str, Any] | None) -> list[Any]:
    if not params:
        return []
    schema = get_operator_schema(name)
    order = schema.parameters if schema is not None else ()
    if order and all(param_name in params for param_name in order):
        return [params[param_name] for param_name in order]
    return [params[key] for key in sorted(params)]


def _instruction_to_op(instruction: Any) -> dict[str, Any]:
    name = str(getattr(instruction, "name", ""))
    qubits = list(getattr(instruction, "wires", ()) or ())
    params = getattr(instruction, "params", {}) or {}
    return {
        "name_or_mat": name,
        "name": name,
        "qubits": qubits,
        "params": _parameter_values(name, params),
        "matrix": getattr(instruction, "matrix", None),
        "metadata": dict(getattr(instruction, "metadata", {}) or {}),
    }


#: The key every operation entry carries once it has passed this module.
CANONICAL_QUBIT_KEY = "qubits"

#: The key a pre-qubit-vocabulary object may use instead. Read here and dropped
#: on the way through, so no renderer ever meets it.
LEGACY_QUBIT_KEYS = ("wires",)


def _op_qubits(op: Mapping[str, Any]) -> list[Any]:
    """The qubits an operation entry occupies, in either spelling.

    An entry produced by this package carries ``qubits``. A *legacy* qdev is not
    ours to rename -- it predates the qubit vocabulary and may expose ``wires``
    instead -- so both keys are read here, at the boundary, rather than in each
    of the ten places that consume an entry. The canonical key wins when an
    entry somehow carries both.
    """

    for key in (CANONICAL_QUBIT_KEY, *LEGACY_QUBIT_KEYS):
        if key in op:
            value = op[key]
            break
    else:
        return []
    if isinstance(value, int):
        return [value]
    return list(value)


def _normalize_op(op: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``op`` as a qubit-named entry, whatever the input called it.

    The legacy key is dropped rather than left alongside the canonical one: a
    renderer handed both spellings could read the stale one, and the reason to
    translate at the boundary is that nothing downstream has to know the other
    spelling ever existed.
    """

    normalized = {
        key: value for key, value in op.items() if key not in LEGACY_QUBIT_KEYS
    }
    normalized[CANONICAL_QUBIT_KEY] = _op_qubits(op)
    return normalized


def _qubit_count(program: Any) -> int | None:
    """The width ``program`` reports, under either spelling, or ``None``."""

    for name in ("n_qubits", "n_wires"):
        value = getattr(program, name, None)
        if isinstance(value, int):
            return value
    return None


def _detected_qubit_count(op_history: Sequence[Mapping[str, Any]]) -> int:
    """The width implied by the highest qubit any entry names."""

    highest = -1
    for op in op_history:
        for qubit in _op_qubits(op):
            if isinstance(qubit, int) and qubit > highest:
                highest = qubit
    return highest + 1 if highest >= 0 else 0


def _is_sequence(value: Any) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _execution_plan_parts(program: Any) -> tuple[int, tuple[Any, ...]] | None:
    """Read a plan's width and layer-indexed instructions without a Runtime import."""

    layers = getattr(program, "layers", None)
    if not hasattr(program, "analysis") or not _is_sequence(layers):
        return None
    analysis = getattr(program, "analysis", None)
    if analysis is None:
        raise TypeError(
            "ExecutionPlan drawing requires circuit analysis and layer instructions; "
            "native non-circuit plans cannot be drawn"
        )
    n_qubits = _qubit_count(analysis)
    if n_qubits is None:
        raise TypeError("ExecutionPlan analysis must expose n_qubits or n_wires")

    ordered_layers = sorted(
        enumerate(layers),
        key=lambda item: (
            item[1].index
            if isinstance(getattr(item[1], "index", None), int)
            else item[0]
        ),
    )
    instructions: list[Any] = []
    for _, layer in ordered_layers:
        layer_instructions = getattr(layer, "instructions", None)
        if not _is_sequence(layer_instructions):
            raise TypeError("ExecutionPlan layers must expose an instruction sequence")
        instructions.extend(layer_instructions)
    return n_qubits, tuple(instructions)


def to_drawable_circuit(program: Any) -> Any:
    """Return a drawer-compatible view for a circuit, IR, plan, or operation data.

    Everything that leaves this function is qubit-named: the width is
    ``n_qubits`` and every operation entry carries ``qubits``. Anything a legacy
    or third-party object calls those two things is read here and nowhere else,
    so no renderer has to know that ``wires`` ever existed.

    ``ExecutionPlan`` is accepted through its public ``analysis`` and
    ``layers`` fields. Layer instructions are flattened in layer-index order,
    preserving the planned and lowered instruction sequence without importing
    Runtime types into the drawer.
    """

    plan_parts = _execution_plan_parts(program)
    if plan_parts is not None:
        n_qubits, instructions = plan_parts
        return DrawableCircuit(
            n_qubits=n_qubits,
            op_history=tuple(
                _instruction_to_op(instruction) for instruction in instructions
            ),
        )

    op_history = getattr(program, "op_history", None)
    if op_history is not None:
        entries = tuple(_normalize_op(op) for op in op_history)
        reported = _qubit_count(program)
        if reported is None:
            reported = _detected_qubit_count(entries)
        return DrawableCircuit(n_qubits=reported, op_history=entries)

    ir = program.to_ir() if hasattr(program, "to_ir") else program
    if not hasattr(ir, "instructions") or not hasattr(ir, "n_wires"):
        return program

    return DrawableCircuit(
        n_qubits=int(ir.n_wires),
        op_history=tuple(
            _instruction_to_op(instruction) for instruction in ir.instructions
        ),
    )


__all__ = [
    "CANONICAL_QUBIT_KEY",
    "LEGACY_QUBIT_KEYS",
    "DrawableCircuit",
    "to_drawable_circuit",
]
