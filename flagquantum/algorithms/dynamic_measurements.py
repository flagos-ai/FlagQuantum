"""Select completed trajectories or defer a restricted feedback circuit."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from flagquantum.circuit import Circuit
from flagquantum.core.classical.control import (
    instruction_condition_clauses,
    is_classical_control_instruction,
    validate_classical_control,
)
from flagquantum.runtime.results import ExecutionResult


@dataclass(frozen=True)
class SelectedShots:
    """Matching final samples and classical registers in trajectory order."""

    samples: torch.Tensor
    registers: torch.Tensor
    total_shots: int

    @property
    def accepted(self) -> int:
        """Number of trajectories satisfying all requested bits."""
        return self.samples.shape[0]

    def probabilities(self) -> torch.Tensor:
        """Return each final qubit's conditional probability of reading one."""
        if not self.accepted:
            raise ValueError("no accepted shots for conditional probabilities")
        return self.samples.double().mean(dim=0)


def postselect(result: ExecutionResult, conditions: Mapping[int, int]) -> SelectedShots:
    """Keep shots whose final classical register matches all selected bits.

    Conditions refer to classical indices, including when a measurement writes
    to an index different from its source qubit. No replacement shots are run.
    """
    if not conditions:
        raise ValueError("provide at least one classical condition")
    samples = result.require_samples()
    bits = result.measurement("mid_circuit_measurement").value
    if (
        not isinstance(bits, torch.Tensor)
        or bits.ndim != 2
        or samples.ndim != 2
        or len(bits) != len(samples)
    ):
        raise ValueError("expected aligned trajectory samples and classical registers")
    keep = torch.ones(len(bits), dtype=torch.bool, device=bits.device)
    for index, value in conditions.items():
        if type(index) is not int or not 0 <= index < bits.shape[1]:
            raise ValueError(f"invalid classical bit {index!r}")
        if type(value) is not int or value not in (0, 1):
            raise ValueError("classical values must be 0 or 1")
        column = bits[:, index]
        if not ((column == 0) | (column == 1)).all():
            raise ValueError(f"classical bit {index} is undefined")
        keep &= column == value
    return SelectedShots(samples[keep.to(samples.device)], bits[keep], len(bits))


def defer_measurements(circuit: Circuit) -> tuple[Circuit, dict[int, int]]:
    """Copy measurement outcomes into fresh ancillas and control X gates.

    Returns a static circuit and a map from classical bits to ancilla qubits.
    Read probabilities on the original qubits, tracing out the record, or
    include the record qubits for joint probabilities. This does not condition
    on a selected outcome. One ancilla is allocated per measurement.
    """
    if circuit.circuit_param["inputs"] is not None:
        raise ValueError("deferral requires the default initial state")
    instructions = circuit.to_ir().instructions
    validate_classical_control(instructions, n_qubits=circuit.n_qubits)
    count = sum(op.name == "measure" for op in instructions)
    params = circuit.circuit_param.copy()
    params["n_qubits"] = circuit.n_qubits + count
    static = Circuit(**params)
    record: dict[int, int] = {}
    for index, op in enumerate(instructions):
        clauses = instruction_condition_clauses(op)
        if op.name == "measure" and not clauses:
            bit = op.metadata["classical_bit"]
            if bit in record:
                raise ValueError(f"instruction {index}: repeated write to bit {bit}")
            record[bit] = circuit.n_qubits + len(record)
            static.cx(op.wires[0], record[bit])
        elif clauses:
            if (
                op.name != "x"
                or op.matrix is not None
                or len(clauses) != 1
                or len(clauses[0]) not in (1, 2)
            ):
                raise ValueError(
                    f"instruction {index}: expected X controlled by one or two bits"
                )
            controls = [record[b] for b, _ in clauses[0]]
            invert = [record[b] for b, v in clauses[0] if v == 0]
            for q in invert:
                static.x(q)
            static.gate("cx" if len(controls) == 1 else "ccx", (*controls, *op.wires))
            for q in reversed(invert):
                static.x(q)
        elif is_classical_control_instruction(op) or op.name in (
            "reset",
            "classical_xor",
        ):
            raise ValueError(f"instruction {index}: cannot defer {op.name}")
        else:
            static.gate(op.name, op.wires, params=op.params, matrix=op.matrix)
    return static, record
