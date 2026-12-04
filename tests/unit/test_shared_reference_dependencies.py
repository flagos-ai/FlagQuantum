"""Actual shared fixtures retain explicit optional and mandatory SDK absence."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]

_IMPORT_WITHOUT_SDK = """
import json
import os
import sys
from collections.abc import Sequence
from importlib import import_module
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType

module_name, root, entry, required, paths = sys.argv[1:]
sys.path[:] = json.loads(paths)
os.environ['FLAGQUANTUM_REQUIRE_FTQC_DEPENDENCIES'] = required
import pytest
assert not any(name == root or name.startswith(root + '.') for name in sys.modules)

class MissingSDK(MetaPathFinder):
    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname == root or fullname.startswith(root + '.'):
            raise ModuleNotFoundError('Missing optional test dependency: ' + root, name=root)
        return None

sys.meta_path.insert(0, MissingSDK())
try:
    module = import_module(module_name)
    if entry:
        entry_name, arguments = json.loads(entry)
        getattr(module, entry_name)(*arguments)
except pytest.skip.Exception as error:
    result = {'outcome': 'explicit_skip', 'reason': str(error)}
except ModuleNotFoundError as error:
    result = {'outcome': 'missing', 'name': error.name, 'reason': str(error)}
else:
    raise AssertionError('The unavailable SDK was required by this fixture')
print(json.dumps(result))
"""


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize(
    "module,root,entry",
    [
        ("test_classical_action", "numpy", None),
        ("test_classical_auto_partition", "numpy", None),
        ("test_classical_basis_vectors", "numpy", None),
        ("test_classical_basis_vectors", "sympy", None),
        ("test_classical_bit_binding", "numpy", None),
        ("test_classical_contiguous_index", "numpy", None),
        ("test_classical_contiguous_index", "sympy", None),
        ("test_classical_controlled_bits", "numpy", None),
        ("test_classical_controlled_bits", "sympy", None),
        ("test_classical_controlled_values", "numpy", None),
        ("test_classical_controlled_values", "sympy", None),
        ("test_classical_lookup", "numpy", None),
        ("test_classical_montgomery_multiplication", "numpy", None),
        ("test_classical_montgomery_multiplication", "sympy", None),
        ("test_classical_montgomery_window", "numpy", None),
        ("test_classical_montgomery_window", "sympy", None),
        ("test_classical_on_each", "numpy", None),
        ("test_classical_on_each", "sympy", None),
        ("test_classical_partition", "numpy", None),
        ("test_classical_pauli_values", "numpy", None),
        ("test_classical_pauli_values", "sympy", None),
        ("test_classical_power", "numpy", None),
        ("test_classical_power", "sympy", None),
        ("test_classical_signed_truncation", "numpy", None),
        ("test_classical_signed_truncation", "sympy", None),
        ("test_classical_updates", "numpy", None),
        ("test_classical_updates", "sympy", None),
        ("test_component_adjoint", "numpy", None),
        ("test_component_adjoint_control", "numpy", None),
        ("test_component_auto_partition", "numpy", None),
        ("test_component_bit_values", "numpy", None),
        ("test_component_cast", "numpy", None),
        ("test_component_control_extension", "numpy", None),
        ("test_component_control_selection", "numpy", None),
        ("test_component_dense", "numpy", None),
        ("test_component_opaque_values", "numpy", None),
        ("test_component_program_builder", "numpy", None),
        ("test_component_pure_evaluation", "numpy", None),
        ("test_component_rebindings", "numpy", None),
        ("test_component_superoperator_nodes", "numpy", None),
        ("test_component_trace_only", "numpy", None),
        ("test_component_wire_graph", "numpy", None),
        ("test_component_zero_initialization", "numpy", None),
        ("test_empty_field_polynomial_storage", "numpy", None),
        ("test_finite_field_encoding", "numpy", None),
        ("test_finite_field_register_types", "numpy", None),
        ("test_fixed_point_error_analysis", "numpy", None),
        ("test_fixed_point_register_types", "numpy", None),
        ("test_drawer_classical_component_graph", "numpy", None),
        ("test_drawer_custom_labels", "matplotlib", None),
        ("test_drawer_custom_symbols", "matplotlib", None),
        ("test_drawer_custom_symbols", "numpy", None),
        ("test_drawer_tensor_network", "numpy", None),
        ("test_double_factorization_block_encoding", "numpy", None),
        ("test_double_factorization_walk", "numpy", None),
        ("test_hubbard_hamiltonian_gqsp", "cirq", None),
        ("test_hubbard_prepare", "numpy", None),
        ("test_single_factorization_block_encoding", "numpy", None),
        ("bit_view_call_checks", "numpy", None),
        ("test_vectorized_integer_encoding", "numpy", None),
        ("test_vectorized_integer_encoding", "sympy", None),
        ("test_integer_encoding", "numpy", None),
        ("test_integer_encoding", "sympy", None),
        ("test_integer_values", "numpy", None),
        ("test_integer_values", "sympy", None),
        ("test_classical_registers", "numpy", None),
        ("test_classical_registers", "sympy", None),
        ("test_classical_register_outputs", "numpy", None),
        ("test_classical_register_outputs", "sympy", None),
        ("test_classical_output_distributions", "numpy", None),
        ("test_classical_output_distributions", "sympy", None),
        ("test_classical_distributions", "numpy", None),
        ("test_classical_measurement", "numpy", None),
        ("test_classical_measurement", "sympy", None),
        ("test_classical_square", "numpy", None),
        ("test_classical_square", "sympy", None),
        ("test_classical_sorted_duplicates", "numpy", None),
        ("test_classical_sorted_duplicates", "sympy", None),
        ("test_classical_half_comparison", "numpy", None),
        ("test_classical_half_comparison", "sympy", None),
        ("test_classical_greater_comparison", "numpy", None),
        ("test_classical_greater_comparison", "sympy", None),
        ("test_classical_bitwise", "numpy", None),
        ("test_classical_control_activation", "numpy", None),
        ("test_classical_control_patterns", "numpy", None),
        ("test_classical_control_activation", "sympy", None),
        ("test_classical_control_patterns", "sympy", None),
        ("test_classical_addition", "numpy", None),
        ("test_classical_controlled_addition", "numpy", None),
        ("test_classical_subtraction", "numpy", None),
        ("test_classical_negation", "numpy", None),
        ("test_classical_subtraction", "sympy", None),
        ("test_auto_partition_signatures", "numpy", None),
        ("test_auto_partition_signatures", "cirq", None),
        ("test_black_box_prepare_file", "numpy", None),
        ("test_black_box_prepare_file", "cirq", None),
        ("test_black_box_prepare_file", "sympy", None),
        (
            "test_black_box_prepare",
            "numpy",
            ("test_locked_black_box_partition_and_alias_complex_state", (False,)),
        ),
        (
            "test_black_box_prepare",
            "cirq",
            ("test_locked_black_box_partition_and_alias_complex_state", (False,)),
        ),
        ("test_classical_comparison", "numpy", None),
        ("test_classical_comparison", "sympy", None),
        ("test_classical_and", "numpy", None),
        ("test_classical_swap", "numpy", None),
        ("test_classical_swap", "sympy", None),
        ("test_block_encoding_ui_export", "numpy", None),
        ("test_chemistry_ui_export", "numpy", None),
        ("test_other_ui_export", "numpy", None),
        ("test_register_gate_ui_export", "numpy", None),
        ("test_rotations_ui_export", "numpy", None),
        ("test_s_gate_file", "numpy", None),
        (
            "test_s_gate_file",
            "cirq",
            "test_original_h_s_sdagger_path_and_cirq_contract",
        ),
        (
            "test_s_gate_file",
            "pennylane",
            "test_s_pennylane_forward_adapter_matches_original",
        ),
        (
            "test_t_gate_file",
            "cirq",
            "test_original_t_forward_bridges_and_adjoint_boundary",
        ),
        (
            "test_t_gate_file",
            "pennylane",
            "test_original_t_forward_bridges_and_adjoint_boundary",
        ),
        (
            "test_y_gate_file",
            "cirq",
            ("test_original_eigenstate_preparation_followed_by_y", (0,)),
        ),
        (
            "test_y_atom_source_binding",
            "cirq",
            ("test_original_cy_inverse_mapping_failure_is_retained", ()),
        ),
        ("test_chebyshev_block_encoding", "numpy", None),
        (
            "test_chebyshev_external_file",
            "cirq",
            ("test_atomic_source_fredkin_uses_its_literal_clifford_t_recipe", ()),
        ),
        ("test_bell_tensor_workflow", "numpy", None),
        ("test_bookkeeping_component_control", "numpy", None),
        ("test_bookkeeping_component_control", "cirq", None),
        ("test_classical_modular_addition", "numpy", None),
        ("test_classical_modular_constant_addition", "numpy", None),
        ("test_classical_modular_subtraction", "numpy", None),
        ("test_classical_modular_negation", "numpy", None),
        ("test_classical_modular_scaled_addition", "numpy", None),
        ("test_classical_modular_multiplication", "numpy", None),
        ("test_classical_product_accumulation", "numpy", None),
        ("test_logical_basis_descriptor", "sympy", None),
        ("test_classical_tensor_arrays", "numpy", None),
        ("test_classical_tensor_source_disposition", "numpy", None),
        ("test_component_tensor_providers", "numpy", None),
        ("test_conjunction_tensors", "numpy", None),
        ("test_legacy_basis_vector_factories", "sympy", None),
        (
            "test_register_int_vector",
            "qualtran",
            ("test_integer_vectors_keep_source_bit_order_and_complex_action", (1, 1)),
        ),
        (
            "test_register_int_vector",
            "qualtran",
            "test_integer_vector_symbolic_and_zero_width_source_boundaries",
        ),
        (
            "test_register_int_vector",
            "cirq",
            ("test_integer_vectors_keep_source_bit_order_and_complex_action", (1, 1)),
        ),
        ("test_logical_basis_vectors", "numpy", None),
        ("test_logical_basis_vectors", "sympy", None),
        ("test_proto_component_file", "numpy", None),
        ("test_proto_control_spec_file", "numpy", None),
        ("test_proto_control_spec_file", "sympy", None),
        ("test_proto_symbolic_file", "sympy", None),
        ("test_proto_data_type_file", "sympy", None),
        ("test_proto_ec_point_file", "sympy", None),
        ("test_proto_component_file", "sympy", None),
        ("test_proto_register_file", "numpy", None),
        ("test_proto_register_file", "sympy", None),
        ("test_proto_argument_file", "numpy", None),
        ("test_proto_argument_file", "sympy", None),
        ("test_vectorized_integer_encoding", "numpy", None),
        ("test_vectorized_integer_encoding", "sympy", None),
        ("test_integer_encoding", "numpy", None),
        ("test_bit_encoding", "numpy", None),
        ("test_bounded_integer_encoding", "numpy", None),
        ("test_bounded_integer_values", "numpy", None),
        ("test_ones_complement_encoding", "numpy", None),
        ("test_fixed_point_encoding", "numpy", None),
        ("test_vectorized_integer_encoding", "numpy", None),
        ("test_value_encoding", "numpy", None),
        (
            "test_runtime_dependency_input",
            "numpy",
            "test_pyzx_unitary_prefix_and_measured_export_boundary",
        ),
        (
            "test_bounded_integer_encoding",
            "cirq",
            "test_valid_bounded_addresses_source_stream_all_histories_and_complex_cleanup",
        ),
        ("classical_vector_fixtures", "numpy", None),
        ("matrix_register_fixture", "numpy", None),
        ("mean_cost_reference", "cirq", "source_encoder"),
        ("multi_register_fixture", "numpy", None),
        ("register_example_checks", "numpy", None),
        ("register_source_workspace", "cirq", None),
        ("rotation_lattice_fixtures", "numpy", None),
        ("test_controlled_unitary_synthesis", "numpy", None),
        ("test_register_su2_rotation", "numpy", None),
        ("test_cirq_decomposition_file", "numpy", None),
        ("test_program_classical_registers", "numpy", None),
        ("test_register_tensor", "numpy", None),
        ("test_register_bindings", "numpy", None),
        ("test_register_binding_creation", "numpy", None),
        ("test_register_component_calls", "numpy", None),
        ("test_register_rebinding_contract", "numpy", None),
        ("test_register_tensor_binding", "numpy", None),
        (
            "test_basic_rotation_source_binding",
            "cirq",
            ("test_original_radian_adapter_round_trips", ("x",)),
        ),
        ("test_complex_phase_component_library", "numpy", None),
        (
            "test_generalized_qsp_component_library",
            "cirq",
            ("_check", (None, None, None)),
        ),
        ("test_generalized_qsp_entangling_unitary", "cirq", None),
        ("test_generalized_qsp_shaped_unitary", "cirq", None),
        ("test_generalized_qsp_stored_unitary", "cirq", None),
        ("test_hamiltonian_gqsp", "numpy", None),
        ("test_finite_field_inverse", "numpy", None),
        ("test_field_addition_file_audit", "numpy", None),
        ("test_field_square_file_audit", "numpy", None),
        (
            "test_field_factory_foreign_snapshot",
            "cirq",
            "test_actual_factory_inventory_and_source_failure_stages",
        ),
        (
            "test_field_inverse_foreign_snapshot",
            "cirq",
            (
                "test_actual_inverse_factory_forward_full_complex_original_graph_and_logical_junk",
                (False, None),
            ),
        ),
        (
            "test_field_linear_foreign_factories",
            "cirq",
            (
                "test_actual_linear_factory_complex_states_original_directions_and_native_append",
                ("addition", False, None),
            ),
        ),
        ("test_finite_field_multiplication", "numpy", None),
        ("test_finite_field_metadata", "numpy", None),
        ("test_finite_field_polynomial_encoding", "numpy", None),
        ("test_field_polynomial_addition", "numpy", None),
        ("test_field_polynomial_adjoint", "numpy", None),
        ("test_field_polynomial_component", "numpy", None),
        ("test_field_polynomial_constant_addition", "numpy", None),
        ("test_field_polynomial_file_audit", "numpy", None),
        ("test_field_polynomial_foreign_factories", "numpy", None),
        ("test_field_polynomial_layout", "numpy", None),
        ("test_typed_field_addition", "numpy", None),
        ("test_classical_arctangent", "numpy", None),
        ("test_classical_arctangent_math", "numpy", None),
        ("test_classical_register_codec", "numpy", None),
        ("test_binary_field_encoding", "numpy", None),
        ("test_program_binary_field_words", "numpy", None),
        ("test_register_classical_discard", "numpy", None),
        ("test_register_classical_inputs", "numpy", None),
        ("test_register_classical_parity", "numpy", None),
        ("test_register_classical_port_contract", "numpy", None),
        ("test_register_measurement_contract", "numpy", None),
        ("test_register_owned_measurement", "numpy", None),
        ("test_register_owned_x_measurement", "numpy", None),
        ("test_register_parity_contract", "numpy", None),
        ("test_register_workspace_retirement", "numpy", None),
        ("test_register_input_pool", "numpy", None),
        ("test_register_superoperator_binding", "numpy", None),
        ("test_register_tensor_indices", "numpy", None),
        ("test_register_identity_tensors", "numpy", None),
        ("test_register_program_lowering", "numpy", None),
        ("test_montgomery_rebinding_foreign_file", "numpy", None),
        (
            "test_cirq_register_graph",
            "cirq",
            "test_distinct_live_phases_do_not_require_unique_constructor_wires",
        ),
        ("test_classical_domains", "numpy", None),
        ("test_classical_feedback_tensors", "numpy", None),
        ("test_classical_parity_tensors", "numpy", None),
        ("test_classical_symbolic_metadata", "numpy", None),
        ("test_classical_tensor_crosscheck", "numpy", None),
        ("test_classical_tensor_discard", "numpy", None),
        ("test_classical_tensor_supplier", "numpy", None),
        ("test_classical_truth_table", "numpy", None),
        ("test_classical_typed_values", "numpy", None),
        ("test_classical_vector_source_audit", "numpy", None),
        ("test_component_classical_vectors", "numpy", None),
        ("test_classical_controlled_file_audit", "numpy", None),
        ("test_classical_source_callbacks", "numpy", None),
        ("test_classical_field_codec", "numpy", None),
        ("test_classical_field_registers", "numpy", None),
        ("register_source_graph", "cirq", ("source_line_qubit_index", (None,))),
        ("test_complex_phase_oracle", "cirq", None),
        ("test_hamming_phasing_file", "numpy", None),
        ("test_sparse_chemistry_prepare", "numpy", None),
        (
            "test_sparse_rotation_preparation",
            "numpy",
            ("test_original_sparse_state_grid", (None, 4)),
        ),
        (
            "test_hamiltonian_gqsp_component_library",
            "cirq",
            ("_bound_check", (None, None, None)),
        ),
        ("test_classical_sim_source_replacement", "numpy", None),
        ("test_classical_action_tensor", "numpy", None),
        ("test_component_add_calls", "numpy", None),
        ("test_component_call_boundaries", "numpy", None),
        ("test_component_classical_state", "numpy", None),
        ("test_component_control", "numpy", None),
        ("test_component_expansion", "numpy", None),
        ("test_component_hierarchy_adjoint", "numpy", None),
        ("test_component_phase_output_lookup", "numpy", None),
        ("test_component_phased_evaluation", "numpy", None),
        ("test_component_phased_instance_ids", "numpy", None),
        ("test_component_tensor_expansion", "numpy", None),
        ("test_component_tensor_nodes", "numpy", None),
        (
            "test_global_phase_source_binding",
            "cirq",
            "test_original_external_scalar_conventions_and_explicit_carriers",
        ),
        (
            "test_foreign_phase_addition",
            "cirq",
            "test_private_phase_keys_do_not_alias_source_measurements",
        ),
    ],
)
def test_actual_fixture_dependency_absence(
    tmp_path: Path,
    module: str,
    root: str,
    entry: str | tuple[str, tuple[object, ...]] | None,
    required: bool,
) -> None:
    invocation = (
        (entry, (3, 4) if entry == "source_encoder" else ())
        if isinstance(entry, str)
        else entry
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _IMPORT_WITHOUT_SDK,
            "tests.unit." + module,
            root,
            json.dumps(invocation) if invocation is not None else "",
            "1" if required else "0",
            json.dumps(sys.path),
        ],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    if required:
        assert report["outcome"] == "missing" and report["name"] == root
    else:
        assert report["outcome"] == "explicit_skip"
        assert "Optional reference dependency is unavailable" in report["reason"]
    assert "Missing optional test dependency: " + root in report["reason"]
