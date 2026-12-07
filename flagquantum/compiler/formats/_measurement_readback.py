"""Preserve provider-visible measurement values for classical readback."""

from dataclasses import dataclass, replace

from flagquantum.core.classical.control import (
    instruction_condition_clauses,
    validate_classical_control,
)
from flagquantum.core.classical.dataflow import ClassicalXor, parse_classical_xor
from flagquantum.core.ir import CircuitIR


@dataclass(frozen=True)
class _MeasurementReadback:
    program: CircuitIR
    classical_width: int
    measurement_slots: tuple[int, ...]

    def restore(self, provider_row: tuple[int, ...]) -> tuple[int, ...]:
        """Recover the original classical register from ordered measurement values."""
        if len(provider_row) != self.classical_width + len(
            self.measurement_slots
        ) or any(type(bit) is not int or bit not in (0, 1) for bit in provider_row):
            raise ValueError("invalid provider feedback register")
        classical = [-1] * self.classical_width
        measurements = iter(provider_row[self.classical_width :])
        for op in self.program.instructions:
            if op.name == "measure":
                classical[op.metadata["classical_bit"]] = next(measurements)
            elif op.name == "classical_xor":
                clauses = instruction_condition_clauses(op)
                if not clauses or any(
                    all(classical[bit] == value for bit, value in clause)
                    for clause in clauses
                ):
                    assignment = parse_classical_xor(op)
                    classical[assignment.target] = assignment.evaluate(classical)
        return tuple(classical)


def _preserve_measurement_readback(
    physical: CircuitIR,
) -> tuple[CircuitIR, _MeasurementReadback]:
    width = validate_classical_control(physical.instructions, n_qubits=physical.n_wires)
    current = list(range(width))
    archived: list[int] = []
    rewritten = []
    for op in physical.instructions:
        if "guarded_effect" in op.metadata:
            raise ValueError(
                "provider measurement archival requires unconditional measurement and reset"
            )
        if op.name == "measure":
            slot = width + len(archived)
            original = op.metadata["classical_bit"]
            current[original] = slot
            archived.append(slot)
            rewritten.append(
                replace(op, metadata={**op.metadata, "classical_bit": slot})
            )
            continue
        clauses = tuple(
            tuple((current[bit], value) for bit, value in clause)
            for clause in instruction_condition_clauses(op)
        )
        if op.name == "classical_xor":
            assignment = parse_classical_xor(op)
            target = assignment.target
            # The physical Store still feeds forward. If a guarded write is
            # skipped, retain the previous measured value in its execution slot.
            if clauses and current[target] != target:
                rewritten.append(ClassicalXor((current[target],), target).instruction())
            op = ClassicalXor(
                tuple(current[bit] for bit in assignment.sources),
                target,
                assignment.constant,
            ).instruction()
            current[target] = target
        if clauses:
            metadata = {
                key: value
                for key, value in op.metadata.items()
                if key not in {"conditions", "condition_clauses"}
            }
            if len(clauses) == 1:
                metadata["conditions"] = tuple(sorted(clauses[0]))
            else:
                metadata["condition_clauses"] = tuple(
                    sorted(
                        (tuple(sorted(clause)) for clause in clauses),
                        key=lambda clause: (len(clause), clause),
                    )
                )
            op = replace(op, metadata=metadata)
        rewritten.append(op)
    transformed = replace(physical, instructions=tuple(rewritten))
    validate_classical_control(transformed.instructions, n_qubits=physical.n_wires)
    return transformed, _MeasurementReadback(physical, width, tuple(archived))
