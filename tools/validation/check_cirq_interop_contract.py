#!/usr/bin/env python3
"""Validate the machine-readable Cirq interoperability contract."""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath

if __package__ in (None, ""):
    _entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))


import argparse
import ast
import importlib
from pathlib import Path
from typing import Any

try:
    tomllib = importlib.import_module("tomllib")
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    tomllib = importlib.import_module("tomli")

from flagquantum.core.ir import IR_VERSION
from flagquantum.core.operators.schema import OPERATOR_SCHEMAS
from flagquantum.ecosystem.cirq.conversion import _CIRQ_SYMBOL_TO_FLAGQUANTUM

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contracts" / "cirq-interop-contract.toml"
POLICY = ROOT / "config" / "dependency-policy.toml"
CONVERSION = ROOT / "flagquantum/ecosystem/cirq/conversion.py"
EXPECTED_VERSIONS = ["1.6.1", "1.7.0"]
EXPECTED_SEMANTICS = {
    "global_phase": "existing_phase_primitives_with_declared_anchor",
    "artifact": "cirq.Circuit_or_FrozenCircuit",
    "qubit_mapping": "contiguous_line_qubit_index_equals_flagquantum_wire",
    "operation_order": "stable_moment_then_operation_order",
    "moment_packing": "flattened_and_not_preserved",
    "statevector_order": ("explicit_line_qubit_order_with_wire_zero_most_significant"),
    "parameters": "bound_real_scalars_or_owned_real_expressions",
    "loss_policy": "fail_closed_unless_allow_lossy_true",
}
EXPECTED_SYMBOLIC_PARAMETER_CONTRACT = {
    "proposal": "API_CHANGE_PROPOSAL_128_PARAMETER_ACOS_FLOOR",
    "approval": "explicit_user_approval_2026-11-26",
    "implementation_status": "implemented",
    "public_api_change": False,
    "source_protocol": "cirq_parameter_protocol_with_sympy_expressions",
    "symbol_discovery": "cirq.parameter_symbols_with_original_sympy_identity",
    "binding_reference": "cirq.resolve_parameters",
    "target_representation": "flagquantum_parameter_or_parameter_expression",
    "parameter_identity": "unique_name",
    "supported_nodes": [
        "symbol",
        "real_constant",
        "add",
        "mul",
        "neg",
        "sin",
        "cos",
        "exp",
        "log",
        "pow",
        "div",
        "acos",
        "floor",
    ],
    "unsupported_nodes": [
        "complex_constant",
        "unsupported_function",
        "unknown_symbol",
    ],
    "canonicalization": "deterministic_left_fold_after_sympy_canonicalization",
    "import_failure": "reject_before_instruction_enters_ir",
    "export_failure": "reject_before_cirq_operation_creation",
    "issue_code": "unsupported_parameter_expression",
    "binding_equivalence": (
        "cirq_resolve_parameters_matches_flagquantum_bind_parameters"
    ),
    "external_object_retention": False,
}
EXPECTED_MEASUREMENT_CONTRACT = {
    "implementation_status": "implemented",
    "public_api_change": False,
    "runtime_execution": "out_of_scope",
    "capability_gap_status": "partial",
    "current_rejection_issue_code": "measurement_not_represented",
    "source_artifact": "cirq.MeasurementGate",
    "target_instruction": "flagquantum_measure_instruction",
    "target_encoding": (
        "one_measure_instruction_per_measured_qubit_with_shared_key_metadata"
    ),
    "supported_form": "terminal_measurement_gates_with_distinct_non_empty_keys",
    "quantum_to_classical_cardinality": "one_classical_bit_per_measured_qubit",
    "measurement_key_source": "cirq.MeasurementGate.key",
    "measurement_key_identity": "non_empty_exact_string_without_rewrite",
    "measurement_key_uniqueness": "required_per_circuit_across_measurement_gates",
    "measurement_key_owner": (
        "flagquantum_ecosystem_cirq_adapter_preserving_the_cirq_key"
    ),
    "qubit_order_source": "cirq.MeasurementGate.qubits",
    "qubit_order_target": "per_key_instruction_sequence_in_source_qubit_order",
    "classical_bit_assignment": "contiguous_block_per_key_in_source_qubit_order",
    "classical_bit_counter_scope": "circuit_global_monotonic",
    "classical_bit_index_base": 0,
    "classical_bit_reuse": "forbidden",
    "classical_bit_owner": "flagquantum_ecosystem_cirq_adapter",
    "metadata_owner": "flagquantum_ir_instruction_metadata",
    "metadata_fields": ["classical_bit", "measurement_key"],
    "terminal_requirement": "every_measurement_follows_all_non_measurement_operations",
    "external_object_retention": False,
    "rejected_forms": [
        "mid_circuit_measurement",
        "measurement_invert_mask",
        "measurement_confusion_map",
        "duplicate_measurement_key",
        "empty_measurement_key",
        "measured_qid_dimension_above_two",
        "unrecognized_measurement_gate_form",
    ],
    "rejection_issue_codes": [
        "measurement_not_terminal",
        "measurement_invert_mask_not_representable",
        "measurement_confusion_map_not_representable",
        "duplicate_measurement_key",
        "measurement_key_empty",
        "measurement_qid_dimension_not_representable",
        "measurement_not_representable",
    ],
    "acceptance_criteria": [
        "terminal_only_measurement_rejection_is_enforced",
        "measurement_key_qubit_order_and_classical_bits_round_trip",
        "multi_qubit_gate_expands_to_one_instruction_per_qubit_in_source_order",
        "classical_bit_counter_is_circuit_global_and_never_reused",
        "cirq_and_sympy_objects_remain_outside_core_ir",
        "no_second_registry_or_public_api_is_introduced",
    ],
}
EXPECTED_CUSTOM_UNITARY_CONTRACT = {
    "implementation_status": "contract_only",
    "public_api_change": False,
    "runtime_execution": "out_of_scope",
    "capability_gap_status": "unsupported",
    "current_rejection_issue_code": "unsupported_operation",
    "source_artifact": "cirq.MatrixGate",
    "source_matrix_protocol": "cirq.unitary",
    "target_instruction": "flagquantum_instruction_with_matrix",
    "target_opcode": "unitary",
    "supported_width_qubits": [1, 2, 3],
    "qid_shape": "all_dimensions_equal_two",
    "matrix_shape": "two_dimensional_square_2_pow_n",
    "matrix_target": "detached_cpu_torch_complex128_owned_copy",
    "matrix_basis_order": "identity_first_operation_qubit_is_most_significant",
    "wire_order": "cirq_operation_qubits_source_order",
    "global_phase": "preserved_in_matrix",
    "unitarity_check": "u_dagger_u_equals_identity",
    "unitarity_rtol": 1e-5,
    "unitarity_atol": 1e-8,
    "finite_values_required": True,
    "cirq_name_handling": "non_semantic_and_not_preserved",
    "external_object_retention": False,
    "rejected_forms": [
        "custom_unitary_above_three_qubits",
        "custom_unitary_qid_dimension_above_two",
        "invalid_custom_unitary_shape",
        "invalid_custom_unitary_values",
        "non_unitary_custom_matrix",
        "unavailable_custom_unitary_matrix",
    ],
    "rejection_issue_codes": [
        "custom_unitary_width_exceeds_limit",
        "custom_unitary_qid_dimension_not_representable",
        "invalid_custom_unitary_shape",
        "invalid_custom_unitary_values",
        "non_unitary_custom_matrix",
        "custom_unitary_not_representable",
    ],
    "acceptance_criteria": [
        "one_two_and_three_qubit_matrix_gates_round_trip",
        "asymmetric_two_and_three_qubit_matrices_preserve_local_basis_order",
        "reordered_sparse_wires_preserve_operation_qubit_order",
        "each_rejected_form_fails_closed_with_its_recorded_issue_code",
        "imported_matrix_is_an_owned_detached_cpu_complex128_tensor",
        "cirq_and_numpy_objects_remain_outside_core_ir",
        "no_second_registry_or_public_api_is_introduced",
    ],
}


def load_toml(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    return result


def conversion_issue_codes(path: Path = CONVERSION) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        str(node.args[1].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_issue"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    }


def contract_errors(
    contract: dict[str, Any], policy: dict[str, Any]
) -> tuple[str, ...]:
    errors: list[str] = []
    if contract.get("schema") != "flagquantum_cirq_interop_contract_v1":
        errors.append("Cirq interop schema drifted")
    if contract.get("ir_version") != IR_VERSION:
        errors.append("Cirq contract must target current IR")
    if contract.get("implementation_status") != "implemented":
        errors.append("Cirq v1 must declare its implemented adapter status")
    if contract.get("public_api_available") is not True:
        errors.append("Cirq public API must remain available after implementation")
    if contract.get("dependency_extra") != "cirq":
        errors.append("Cirq must use only its optional extra")
    if contract.get("core_import_allowed") is not False:
        errors.append("Cirq core import must remain forbidden")
    if contract.get("runtime_execution_allowed") is not False:
        errors.append("Cirq runtime execution must remain outside v1")
    versions = contract.get("cirq_core_versions")
    if versions != EXPECTED_VERSIONS or versions != policy.get("tested", {}).get(
        "cirq"
    ):
        errors.append("Cirq certification lanes must be 1.6.1 and 1.7.0")
    semantics = contract.get("semantics", {})
    for name, expected in EXPECTED_SEMANTICS.items():
        if semantics.get(name) != expected:
            errors.append(f"Cirq semantic {name!r} drifted")

    symbolic_parameters = contract.get("symbolic_parameter_contract", {})
    if symbolic_parameters != EXPECTED_SYMBOLIC_PARAMETER_CONTRACT:
        errors.append("Cirq symbolic-parameter extension contract drifted")

    measurement = contract.get("measurement_contract", {})
    if measurement != EXPECTED_MEASUREMENT_CONTRACT:
        errors.append("Cirq measurement extension contract drifted")
    if "measurements" in contract.get("unsupported", {}).get("cirq_features", ()):
        errors.append("Implemented Cirq measurements must not remain unsupported")

    custom_unitary = contract.get("custom_unitary_contract", {})
    if custom_unitary != EXPECTED_CUSTOM_UNITARY_CONTRACT:
        errors.append("Cirq custom-unitary extension contract drifted")
    if "matrix_gates" not in contract.get("unsupported", {}).get("cirq_features", ()):
        errors.append("Cirq matrix gates must remain unsupported until implemented")

    unsupported = contract.get("unsupported", {})
    if "symbolic_parameters" in unsupported.get("cirq_features", ()):
        errors.append("Cirq symbolic parameters must not remain globally unsupported")
    if "unsupported_parameter_expression" not in unsupported.get("issue_codes", ()):
        errors.append("Cirq must declare its symbolic-expression rejection code")
    declared_issues = set(unsupported.get("issue_codes", ()))
    emitted_issues = conversion_issue_codes()
    if declared_issues != emitted_issues:
        errors.append(
            "Cirq issue-code coverage drifted: "
            f"declared={sorted(declared_issues)}, emitted={sorted(emitted_issues)}"
        )
    excluded = set(unsupported.get("flagquantum_opcodes", ()))
    operations = contract.get("operations", ())
    mapped = [
        operation["flagquantum"]
        for operation in operations
        if isinstance(operation, dict) and isinstance(operation.get("flagquantum"), str)
    ]
    if len(mapped) != len(set(mapped)):
        errors.append("Cirq operation mappings must be unique")
    pairs = {
        operation.get("cirq_symbol"): operation.get("flagquantum")
        for operation in operations
        if isinstance(operation, dict)
    }
    if pairs != _CIRQ_SYMBOL_TO_FLAGQUANTUM:
        errors.append("Cirq operation contract and adapter mapping drifted")
    controlled_h = [
        op
        for op in operations
        if isinstance(op, dict) and op.get("flagquantum") == "ch"
    ]
    if controlled_h != [
        {
            "cirq_symbol": "CH",
            "cirq_gate_type": "ControlledGate",
            "cirq_form": "one_positive_binary_control;HPowGate_exponent=1;global_shift=0",
            "flagquantum": "ch",
        }
    ]:
        errors.append("Cirq controlled-Hadamard contract drifted from Proposal 122")
    controlled_y = [
        op
        for op in operations
        if isinstance(op, dict) and op.get("flagquantum") == "cy"
    ]
    if controlled_y != [
        {
            "cirq_symbol": "CY",
            "cirq_gate_type": "ControlledGate",
            "cirq_form": "one_positive_binary_control;YPowGate_or_CYPowGate_exponent=1;global_shift=0",
            "flagquantum": "cy",
        }
    ]:
        errors.append("Cirq controlled-Y contract drifted from Proposal 127")
    expected_opcodes = set(OPERATOR_SCHEMAS) - excluded
    if set(mapped) != expected_opcodes:
        errors.append(
            "Cirq opcode coverage drifted: "
            f"missing={sorted(expected_opcodes-set(mapped))}, "
            f"unexpected={sorted(set(mapped)-expected_opcodes)}"
        )
    for operation in operations:
        if not isinstance(operation, dict):
            errors.append("Cirq operations must be tables")
            continue
        for field in ("cirq_symbol", "cirq_gate_type", "cirq_form"):
            if not isinstance(operation.get(field), str) or not operation[field]:
                errors.append(f"Cirq operation is missing {field}")
    for raw_path in contract.get("verification", {}).values():
        if not (ROOT / str(raw_path)).is_file():
            errors.append(f"Cirq verification path does not exist: {raw_path}")
    return tuple(errors)


def sdk_errors(contract: dict[str, Any]) -> tuple[str, ...]:
    try:
        cirq = importlib.import_module("cirq")
    except ModuleNotFoundError:
        return ("Cirq SDK verification requires the cirq optional extra",)
    errors: list[str] = []
    installed = str(cirq.__version__)
    if installed not in contract.get("cirq_core_versions", ()):
        errors.append(f"Cirq SDK version {installed!r} is not a certified lane")
    matrix_gate = getattr(cirq, "MatrixGate", None)
    unitary_protocol = getattr(cirq, "unitary", None)
    qid_shape_protocol = getattr(cirq, "qid_shape", None)
    if matrix_gate is None or not callable(unitary_protocol):
        errors.append("Cirq MatrixGate or unitary protocol is unavailable")
    elif not callable(qid_shape_protocol):
        errors.append("Cirq qid_shape protocol is unavailable")
    else:
        numpy = importlib.import_module("numpy")
        probe = matrix_gate(numpy.eye(2, dtype=numpy.complex128))
        if tuple(qid_shape_protocol(probe)) != (2,):
            errors.append("Cirq MatrixGate qubit qid shape drifted")
        if tuple(unitary_protocol(probe).shape) != (2, 2):
            errors.append("Cirq MatrixGate unitary protocol shape drifted")
    constructors = {
        "CH": cirq.H.controlled(),
        "CY": cirq.Y.controlled(),
        "SDG": cirq.S**-1,
        "TDG": cirq.T**-1,
        "ZPowGate": cirq.ZPowGate(exponent=0.5),
        "CZPowGate": cirq.CZPowGate(exponent=0.5),
        "rx": cirq.rx(0.5),
        "ry": cirq.ry(0.5),
        "rz": cirq.rz(0.5),
        # The public class object uses a compatibility metaclass in certified
        # Cirq releases; validate the concrete gate produced for execution.
        "ZZPowGate": cirq.ZZPowGate(exponent=0.5, global_shift=-0.5),
    }
    for operation in contract.get("operations", ()):
        symbol = operation["cirq_symbol"]
        gate = constructors.get(symbol, getattr(cirq, symbol, None))
        if gate is None:
            errors.append(f"Cirq symbol {symbol!r} is unavailable")
            continue
        gate_type = type(gate).__name__
        declared_type = operation["cirq_gate_type"]
        compatible_types = {
            "CY": {"ControlledGate", "CYPowGate"},
            "X": {"XPowGate", "_PauliX"},
            "Y": {"YPowGate", "_PauliY"},
            "Z": {"ZPowGate", "_PauliZ"},
        }.get(symbol, {declared_type})
        if gate_type not in compatible_types:
            errors.append(
                f"Cirq symbol {symbol!r} type drifted: "
                f"expected {sorted(compatible_types)}, got {gate_type!r}"
            )
    return tuple(errors)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-sdk", action="store_true")
    args = parser.parse_args(argv)
    contract = load_toml(CONTRACT)
    errors = list(contract_errors(contract, load_toml(POLICY)))
    if args.verify_sdk:
        errors.extend(sdk_errors(contract))
    if errors:
        print("\n".join(errors))
        return 1
    print("Cirq interoperability contract passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
