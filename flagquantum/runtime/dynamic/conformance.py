"""Provider-neutral capability and conformance contracts for dynamic circuits."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.dynamic import DynamicCircuit

from ._conditions import classical_width as _classical_width
from ._conditions import instruction_condition_clauses as _instruction_condition_clauses
from .execution import run_dynamic
from .result import DynamicExecutionResult


@dataclass(frozen=True)
class DynamicFeatureSet:
    """Declarative dynamic-circuit features implemented by one execution path."""

    name: str
    mid_circuit_measurement: bool = True
    reset: bool = True
    supported_conditional_gates: tuple[str, ...] = ()
    max_condition_bits: int | None = None
    condition_values: tuple[int, ...] = (0, 1)
    supports_disjunctive_conditions: bool = False
    returns_mid_circuit_measurements: bool = True
    supports_repeated_measurement: bool = True


@dataclass(frozen=True)
class DynamicFeatureReport:
    compatible: bool
    blockers: tuple[str, ...]


@dataclass(frozen=True)
class DynamicConformanceCase:
    name: str
    circuit: DynamicCircuit
    expected_sample: tuple[int, ...]
    expected_classical: tuple[int, ...]


@dataclass(frozen=True)
class DynamicConformanceResult:
    implementation: str
    passed: bool
    cases: tuple[tuple[str, bool], ...]


LOCAL_TRAJECTORY_FEATURES = DynamicFeatureSet(
    name="flagquantum_local_trajectory",
    supported_conditional_gates=(
        "x",
        "y",
        "z",
        "h",
        "rx",
        "ry",
        "rz",
        "cx",
        "cz",
        "swap",
    ),
    supports_disjunctive_conditions=True,
)

QISKIT_AER_DYNAMIC_FEATURES = DynamicFeatureSet(
    name="qiskit_aer",
    supported_conditional_gates=LOCAL_TRAJECTORY_FEATURES.supported_conditional_gates,
)

BRAKET_IQM_DYNAMIC_FEATURES = DynamicFeatureSet(
    name="braket_iqm",
    supported_conditional_gates=("x", "rx"),
    max_condition_bits=1,
    condition_values=(1,),
    returns_mid_circuit_measurements=False,
)


def _measurement_feature_blockers(
    instruction: Instruction,
    features: DynamicFeatureSet,
    measured: set[int],
) -> tuple[str, ...]:
    name = instruction.name
    if name == "measure":
        blockers = []
        if not features.mid_circuit_measurement:
            blockers.append("mid_circuit_measurement_unsupported")
        bit = int(instruction.metadata["classical_bit"])
        if bit in measured and not features.supports_repeated_measurement:
            blockers.append("repeated_measurement_unsupported")
        return tuple(blockers)
    if name == "reset" and not features.reset:
        return ("reset_unsupported",)
    return ()


def _condition_feature_blockers(
    instruction: Instruction,
    features: DynamicFeatureSet,
    measured: set[int],
) -> tuple[str, ...]:
    clauses = _instruction_condition_clauses(instruction)
    if not clauses:
        return ()
    blockers = []
    if features.max_condition_bits is not None and any(
        len(clause) > features.max_condition_bits for clause in clauses
    ):
        blockers.append("condition_width_exceeds_limit")
    if len(clauses) > 1 and not features.supports_disjunctive_conditions:
        blockers.append("disjunctive_conditions_unsupported")
    if any(
        value not in features.condition_values
        for clause in clauses
        for _, value in clause
    ):
        blockers.append("condition_value_unsupported")
    local_effect = features == LOCAL_TRAJECTORY_FEATURES and (
        instruction.metadata.get("guarded_effect") is True
        or instruction.name == "classical_xor"
    )
    if (
        not local_effect
        and instruction.name not in features.supported_conditional_gates
    ):
        blockers.append(f"conditional_gate_unsupported:{instruction.name}")
    if any(bit not in measured for clause in clauses for bit, _ in clause):
        blockers.append("classical_bit_read_before_measurement")
    return tuple(blockers)


def assess_dynamic_features(
    circuit: DynamicCircuit,
    features: DynamicFeatureSet,
) -> DynamicFeatureReport:
    """Assess circuit semantics independently of provider transport details."""

    blockers: list[str] = []
    measured: set[int] = set()
    for instruction in circuit._instructions:
        if instruction.name == "classical_xor":
            from flagquantum.core.classical.dataflow import parse_classical_xor

            operation = parse_classical_xor(instruction)
            if features != LOCAL_TRAJECTORY_FEATURES:
                blockers.append("classical_computation_unsupported")
            blockers.extend(
                _condition_feature_blockers(instruction, features, measured)
            )
            if (
                _instruction_condition_clauses(instruction)
                and operation.target not in measured
            ):
                blockers.append("classical_bit_read_before_definition")
            if set(operation.sources) - measured:
                blockers.append("classical_bit_read_before_definition")
            measured.add(operation.target)
            continue
        blockers.extend(_measurement_feature_blockers(instruction, features, measured))
        blockers.extend(_condition_feature_blockers(instruction, features, measured))
        if instruction.name == "measure":
            measured.add(int(instruction.metadata["classical_bit"]))
    return DynamicFeatureReport(not blockers, tuple(dict.fromkeys(blockers)))


def dynamic_conformance_cases() -> tuple[DynamicConformanceCase, ...]:
    reset = DynamicCircuit(1)
    reset.gate("x", 0)
    reset.reset(0)
    feedback = DynamicCircuit(2)
    feedback.gate("x", 0)
    feedback.measure(0, classical_bit=0)
    feedback.conditional("x", 1, classical_bit=0)
    repeated_measurement = DynamicCircuit(1)
    repeated_measurement.gate("x", 0)
    repeated_measurement.measure(0, classical_bit=0)
    repeated_measurement.measure(0, classical_bit=1)
    repeated = DynamicCircuit(1)
    repeated.gate("x", 0)
    repeated.measure(0, classical_bit=0)
    repeated.reset(0).measure(0, classical_bit=0)
    return (
        DynamicConformanceCase("active_reset", reset, (0,), ()),
        DynamicConformanceCase("conditional_flip", feedback, (1, 1), (1,)),
        DynamicConformanceCase(
            "repeated_measurement",
            repeated_measurement,
            (1,),
            (1, 1),
        ),
        DynamicConformanceCase("qubit_reuse", repeated, (0,), (0,)),
    )


def run_dynamic_conformance(
    executor: Callable[..., DynamicExecutionResult] = run_dynamic,
    *,
    implementation: str = "flagquantum_local_trajectory",
    shots: int = 8,
) -> DynamicConformanceResult:
    """Run deterministic semantic vectors against a dynamic executor."""

    outcomes = []
    for index, case in enumerate(dynamic_conformance_cases()):
        result = executor(case.circuit, shots=shots, seed=100 + index)
        samples = result.samples.reshape(-1, case.circuit.n_qubits)
        width = _classical_width(case.circuit)
        classical = (
            result.classical_bits.reshape(-1, width)
            if width
            else result.classical_bits.reshape(shots, 0)
        )
        passed = bool(torch.all(samples == torch.tensor(case.expected_sample)).item())
        if case.expected_classical:
            passed = passed and bool(
                torch.all(classical == torch.tensor(case.expected_classical)).item()
            )
        outcomes.append((case.name, passed))
    return DynamicConformanceResult(
        implementation=implementation,
        passed=all(passed for _, passed in outcomes),
        cases=tuple(outcomes),
    )


__all__ = (
    "BRAKET_IQM_DYNAMIC_FEATURES",
    "DynamicConformanceCase",
    "DynamicConformanceResult",
    "DynamicFeatureReport",
    "DynamicFeatureSet",
    "LOCAL_TRAJECTORY_FEATURES",
    "QISKIT_AER_DYNAMIC_FEATURES",
    "assess_dynamic_features",
    "dynamic_conformance_cases",
    "run_dynamic_conformance",
)
