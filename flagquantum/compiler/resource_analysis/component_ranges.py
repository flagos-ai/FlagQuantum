"""Keep emitted call ranges relative to a fragment, including after composition."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import chain

from flagquantum.core.ir.circuit import CircuitIR, Instruction

from .trace import ComponentCall, ComponentTrace

_KEY = "component_origin"


@dataclass(frozen=True)
class BoundCall:
    """One root and its ordered port bindings, excluding private scratch."""

    call: ComponentCall
    ports: tuple[tuple[str, tuple[int, ...]], ...]


def _operands(gates: tuple[Instruction, ...]) -> tuple[int, ...]:
    return tuple(dict.fromkeys(chain.from_iterable(g.wires for g in gates)))


def _fingerprint(
    gates: tuple[Instruction, ...],
    operands: tuple[int, ...],
    declaration: tuple[object, ...],
) -> str:
    """Ignore absolute qubit placement, retaining gates, feedback and aliasing."""
    indices = {q: i for i, q in enumerate(operands)}
    local = tuple(
        replace(
            gate,
            wires=tuple(indices[q] for q in gate.wires),
            metadata={k: v for k, v in gate.metadata.items() if k != _KEY},
        )
        for gate in gates
    )
    digest = sha256(json.dumps(declaration, separators=(",", ":")).encode())
    digest.update(CircuitIR(len(indices), local).to_json().encode())
    return digest.hexdigest()


def record_call(
    name: str,
    ports: dict[str, tuple[int, ...]],
    parts: tuple[tuple[str, tuple[str, ...], tuple[Instruction, ...]], ...],
) -> tuple[Instruction, ...]:
    """Mark an emitted fragment once. Child offsets come from actual emission."""
    gates: list[Instruction] = []
    children = []
    for child, roles, fragment in parts:
        start = len(gates)
        gates.extend(fragment)
        children.append((child, start, len(gates), roles))
    body = tuple(gates)
    operands = _operands(body)
    bindings = tuple(
        (role, tuple(operands.index(q) for q in qubits))
        for role, qubits in ports.items()
    )
    declaration = (name, bindings, tuple(children))
    marker = (*declaration, _fingerprint(body, operands, declaration))
    first = replace(body[0], metadata={**body[0].metadata, _KEY: marker})
    return (first, *body[1:])


def component_ranges(ir: CircuitIR) -> tuple[BoundCall, ...]:
    """Resolve local origins against current qubits and reject stale ranges."""
    roots = []
    end = 0
    for start, gate in enumerate(ir.instructions):
        if _KEY not in gate.metadata:
            continue
        try:
            name, bindings, parts, digest = gate.metadata[_KEY]
            children = []
            cursor = 0
            if start < end or not parts or not isinstance(name, str):
                raise ValueError
            for child, first, stop, roles in parts:
                if (
                    type(first) is not int
                    or type(stop) is not int
                    or first != cursor
                    or stop <= first
                    or not isinstance(child, str)
                ):
                    raise ValueError
                children.append(
                    ComponentCall(child, start + first, start + stop, roles)
                )
                cursor = stop
            end = start + cursor
            body = ir.instructions[start:end]
            operands = _operands(body)
            if end > len(ir.instructions) or digest != _fingerprint(
                body, operands, (name, bindings, parts)
            ):
                raise ValueError
            ports = tuple(
                (role, tuple(operands[index] for index in indices))
                for role, indices in bindings
            )
            root = ComponentCall(name, start, end, tuple(dict(ports)), tuple(children))
            roots.append(BoundCall(root, ports))
        except (IndexError, TypeError, ValueError, KeyError) as exc:
            raise ValueError(
                f"Invalid component origin at instruction {start}"
            ) from exc
    return tuple(roots)


def component_trace(ir: CircuitIR) -> ComponentTrace:
    """Return validated instances for exclusive resource accounting."""
    return ComponentTrace([item.call for item in component_ranges(ir)])
