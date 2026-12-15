"""Private execution counters owned by the statevector simulator."""

from typing import TypedDict


class _StatevectorExecutionStatistics(TypedDict, total=False):
    """Counters populated as local statevector execution progresses."""

    triton_single_qubit_loop_enabled: bool
    triton_single_qubit_loop_regions: int
    triton_single_qubit_loop_gates: int
    triton_ry_rz_pair_candidates: int
    triton_ry_rz_pair_executed: int
    triton_single_qubit_matrix_regions: int
    diagonal_elementwise_gates: int
    diagonal_fused_regions: int
    uniform_permutation_gates: int
    permutation_gates: int
    triton_cx_sequence_regions: int
    fixed_single_qubit_specialized_gates: int
    fused_gate_regions: int
    fused_gate_count: int
    dependency_reordered_single_qubit_regions: int
    statevector_apply_count: int
    batched_rx_ry_rz_regions: int
    batched_rotation_sequence_regions: int
    native_cpu_one_qubit_layer_regions: int
    native_cpu_parameterized_one_qubit_layer_regions: int
    native_cpu_product_state_initialization: int
    native_cpu_clifford_matching_regions: int
    statevector_batch_chunk_size: int
    statevector_batch_chunk_count: int
    statevector_batch_chunk_budget_bytes: int
    statevector_batch_assembly: str
