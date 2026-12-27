"""Ownership tests for Runtime-independent statevector tensor operations."""

import math

import pytest
import torch

import flagquantum.simulation.statevector.fixed_layer_cpu as fixed_layer_cpu
import flagquantum.simulation.statevector.operations as statevector_ops
import flagquantum.simulation.statevector.product_state as product_state
import flagquantum.simulation.statevector.two_qubit_cpu as two_qubit_cpu
from flagquantum import Circuit
from flagquantum.core import Instruction
from flagquantum.simulation.kernels.native_cpu import (
    native_cpu_one_qubit_layer_available,
)
from flagquantum.simulation.statevector.batching import _rotation_region_angles
from flagquantum.simulation.statevector.cz_graph import (
    _apply_cz_graph_cpu,
    _cz_graph_signs_cpu,
    _fuse_cz_graphs,
)
from flagquantum.simulation.statevector.diagonal_cpu import (
    _apply_cross_wire_diagonal_cpu,
    _apply_disjoint_diagonal_regions_cpu,
)
from flagquantum.simulation.statevector.diagonal_matrix_dispatch import (
    _apply_diagonal_matrix,
)
from flagquantum.simulation.statevector.index_basis import (
    _basis_indices_for_wires,
    _basis_offset,
    _basis_offsets_tensor,
    _wire_mask,
    _zero_basis_local_indices,
)
from flagquantum.simulation.statevector.local import (
    _batched_kronecker_product,
    _cpu_disjoint_dense_max_wires,
)
from flagquantum.simulation.statevector.operations import (
    _apply_diagonal_gate_eager,
    _apply_local_gate_eager,
    _apply_matrix,
    _apply_matrix_layout,
    _combine_gate_basis_blocks_eager,
    _combine_rank_pair_gate_eager,
    _instruction_matrix,
)
from flagquantum.simulation.statevector.program import (
    _StatevectorCZGraphStep,
    _StatevectorDisjointDenseStep,
    _StatevectorFusedGateStep,
)
from flagquantum.simulation.statevector.two_qubit_cpu import (
    _apply_adjacent_two_qubit_matrix_cpu,
    _apply_strided_two_qubit_matrix_cpu,
)

pytestmark = pytest.mark.unit


def _fixed_clifford_batch_circuit(inputs: torch.Tensor) -> Circuit:
    circuit = Circuit(6, bsz=inputs.shape[0], dtype=inputs.dtype, inputs=inputs)
    for name, wire in (("h", 0), ("s", 1), ("x", 2), ("y", 3), ("z", 4), ("sdg", 5)):
        getattr(circuit, name)(wire)
    return circuit


def test_native_fixed_clifford_batch_layer_has_rollback_and_preserves_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = torch.Generator().manual_seed(2129)
    inputs = (
        torch.randn((2, 64), generator=generator)
        + 1j * torch.randn((2, 64), generator=generator)
    ).to(torch.complex128)
    original = inputs.clone()
    circuit = _fixed_clifford_batch_circuit(inputs)

    monkeypatch.setenv("FQ_CPU_NATIVE_FIXED_ONE_QUBIT_LAYER", "0")
    expected = circuit.state(refresh=True)
    assert circuit._last_statevector_runtime["native_cpu_one_qubit_layer_regions"] == 0
    monkeypatch.setenv("FQ_CPU_NATIVE_FIXED_ONE_QUBIT_LAYER", "1")
    actual = circuit.state(refresh=True)

    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(inputs, original, atol=0, rtol=0)
    if native_cpu_one_qubit_layer_available():
        assert (
            circuit._last_statevector_runtime["native_cpu_one_qubit_layer_regions"] == 1
        )


def test_native_fixed_clifford_batch_layer_does_not_bypass_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = torch.randn((2, 64), dtype=torch.complex128, requires_grad=True)
    circuit = _fixed_clifford_batch_circuit(inputs)
    monkeypatch.setenv("FQ_CPU_NATIVE_FIXED_ONE_QUBIT_LAYER", "1")

    output = circuit.state(refresh=True)
    output.real.sum().backward()

    assert inputs.grad is not None
    assert circuit._last_statevector_runtime["native_cpu_one_qubit_layer_regions"] == 0


def test_native_scalar_fused_rotation_has_a_wide_state_and_rollback_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        fixed_layer_cpu, "native_cpu_one_qubit_layer_available", lambda: True
    )
    instructions = (Instruction("ry", (0,), params={"theta": 0.2}),)
    narrow = torch.zeros((1, 2**15), dtype=torch.complex128)
    wide = torch.zeros((1, 2**16), dtype=torch.complex128)

    assert not fixed_layer_cpu.native_parameterized_layer_compile_enabled(
        instructions, None, narrow, batch_size=1
    )
    assert fixed_layer_cpu.native_parameterized_layer_compile_enabled(
        instructions, None, wide, batch_size=1
    )

    monkeypatch.setenv("FQ_CPU_NATIVE_SCALAR_FUSED_ROTATION_LAYER", "0")
    assert not fixed_layer_cpu.native_parameterized_layer_compile_enabled(
        instructions, None, wide, batch_size=1
    )


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_native_static_clifford_layer_fuses_wide_layer_with_exact_rollback(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    gate_names = ("h", "s", "sdg", "x", "y", "z") * 3
    generator = torch.Generator().manual_seed(2203)
    inputs = (
        torch.randn((2, 2**18), generator=generator)
        + 1j * torch.randn((2, 2**18), generator=generator)
    ).to(dtype)
    circuit = Circuit(18, bsz=2, dtype=dtype, inputs=inputs)
    for wire, name in enumerate(gate_names):
        getattr(circuit, name)(wire)

    monkeypatch.setenv("FQ_CPU_NATIVE_STATIC_CLIFFORD_LAYER", "0")
    expected = circuit.state(refresh=True)
    monkeypatch.setenv("FQ_CPU_NATIVE_STATIC_CLIFFORD_LAYER", "1")
    actual = circuit.state(refresh=True)

    tolerance = 2e-6 if dtype == torch.complex64 else 2e-14
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    if native_cpu_one_qubit_layer_available():
        assert (
            circuit._last_statevector_runtime["native_cpu_one_qubit_layer_regions"] == 1
        )


def _parameterized_rotation_batch_circuit(
    inputs: torch.Tensor, angles: torch.Tensor
) -> Circuit:
    circuit = Circuit(6, bsz=inputs.shape[0], dtype=inputs.dtype, inputs=inputs)
    for wire in range(6):
        circuit.ry(wire, angles + 0.03 * wire)
    return circuit


def test_native_parameterized_batch_layer_has_independent_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = torch.Generator().manual_seed(2239)
    inputs = (
        torch.randn((3, 64), generator=generator)
        + 1j * torch.randn((3, 64), generator=generator)
    ).to(torch.complex128)
    original = inputs.clone()
    angles = torch.linspace(-0.2, 0.3, 3, dtype=torch.float64)
    circuit = _parameterized_rotation_batch_circuit(inputs, angles)

    monkeypatch.setenv("FQ_CPU_NATIVE_PARAMETERIZED_ONE_QUBIT_LAYER", "0")
    expected = circuit.state(refresh=True)
    assert (
        circuit._last_statevector_runtime[
            "native_cpu_parameterized_one_qubit_layer_regions"
        ]
        == 0
    )
    monkeypatch.setenv("FQ_CPU_NATIVE_PARAMETERIZED_ONE_QUBIT_LAYER", "1")
    actual = circuit.state(refresh=True)

    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(inputs, original, atol=0, rtol=0)
    if native_cpu_one_qubit_layer_available():
        assert (
            circuit._last_statevector_runtime[
                "native_cpu_parameterized_one_qubit_layer_regions"
            ]
            == 1
        )


def test_native_parameterized_batch_layer_does_not_bypass_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = torch.randn((3, 64), dtype=torch.complex128, requires_grad=True)
    angles = torch.linspace(-0.2, 0.3, 3, dtype=torch.float64, requires_grad=True)
    circuit = _parameterized_rotation_batch_circuit(inputs, angles)
    monkeypatch.setenv("FQ_CPU_NATIVE_PARAMETERIZED_ONE_QUBIT_LAYER", "1")

    output = circuit.state(refresh=True)
    output.real.sum().backward()

    assert inputs.grad is not None
    assert angles.grad is not None
    assert (
        circuit._last_statevector_runtime[
            "native_cpu_parameterized_one_qubit_layer_regions"
        ]
        == 0
    )


def _fused_rotation_batch_circuit(
    inputs: torch.Tensor, angles: torch.Tensor
) -> Circuit:
    circuit = Circuit(6, bsz=inputs.shape[0], dtype=inputs.dtype, inputs=inputs)
    for wire in range(6):
        circuit.ry(wire, angles + 0.03 * wire)
        circuit.rz(wire, -0.4 * angles + 0.02 * wire)
    return circuit


def test_native_fused_rotation_batch_layer_has_exact_rollback_and_preserves_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = torch.Generator().manual_seed(2267)
    inputs = (
        torch.randn((3, 64), generator=generator)
        + 1j * torch.randn((3, 64), generator=generator)
    ).to(torch.complex128)
    original = inputs.clone()
    angles = torch.linspace(-0.2, 0.3, 3, dtype=torch.float64)
    circuit = _fused_rotation_batch_circuit(inputs, angles)

    monkeypatch.setenv("FQ_CPU_NATIVE_FUSED_ROTATION_LAYER", "0")
    expected = circuit.state(refresh=True)
    assert (
        circuit._last_statevector_runtime[
            "native_cpu_parameterized_one_qubit_layer_regions"
        ]
        == 0
    )
    monkeypatch.setenv("FQ_CPU_NATIVE_FUSED_ROTATION_LAYER", "1")
    actual = circuit.state(refresh=True)

    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(inputs, original, atol=0, rtol=0)
    if native_cpu_one_qubit_layer_available():
        assert (
            circuit._last_statevector_runtime[
                "native_cpu_parameterized_one_qubit_layer_regions"
            ]
            == 1
        )


def test_native_fused_rotation_batch_layer_does_not_bypass_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = torch.randn((3, 64), dtype=torch.complex128, requires_grad=True)
    angles = torch.linspace(-0.2, 0.3, 3, dtype=torch.float64, requires_grad=True)
    circuit = _fused_rotation_batch_circuit(inputs, angles)
    monkeypatch.setenv("FQ_CPU_NATIVE_FUSED_ROTATION_LAYER", "1")

    output = circuit.state(refresh=True)
    output.real.sum().backward()

    assert inputs.grad is not None
    assert angles.grad is not None
    assert (
        circuit._last_statevector_runtime[
            "native_cpu_parameterized_one_qubit_layer_regions"
        ]
        == 0
    )


@pytest.mark.parametrize("native_available", (False, True), ids=("portable", "native"))
def test_native_fused_rotation_layer_only_promotes_terminal_regions(
    monkeypatch: pytest.MonkeyPatch,
    native_available: bool,
) -> None:
    if native_available:
        if not native_cpu_one_qubit_layer_available():
            pytest.skip(
                "The optional native CPU one-qubit layer operator is unavailable."
            )
    else:
        monkeypatch.setattr(
            fixed_layer_cpu, "native_cpu_one_qubit_layer_available", lambda: False
        )

    circuit = Circuit(6, bsz=3, dtype=torch.complex128)
    for wire in range(6):
        circuit.ry(wire, 0.1 + 0.01 * wire)
        circuit.rz(wire, -0.2 - 0.01 * wire)
    circuit.cx(0, 1)
    for wire in range(6):
        circuit.ry(wire, 0.3 + 0.01 * wire)
        circuit.rz(wire, -0.4 - 0.01 * wire)

    monkeypatch.setenv("FQ_CPU_NATIVE_PARAMETERIZED_ONE_QUBIT_LAYER", "1")
    monkeypatch.setenv("FQ_CPU_NATIVE_FUSED_ROTATION_LAYER", "1")
    actual = circuit.state(refresh=True)
    native_region_count = circuit._last_statevector_runtime[
        "native_cpu_parameterized_one_qubit_layer_regions"
    ]
    program = next(
        value
        for key, value in circuit._backend_programs.items()
        if key and key[0] == "statevector"
    )
    native_regions = tuple(
        step
        for step in program
        if isinstance(step, _StatevectorDisjointDenseStep) and step.native_parameterized
    )

    monkeypatch.setenv("FQ_CPU_NATIVE_FUSED_ROTATION_LAYER", "0")
    expected = circuit.state(refresh=True)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)

    if not native_available:
        assert native_regions == ()
        assert native_region_count == 0
        return

    assert tuple(len(step.regions) for step in native_regions) == (6,)
    for region in native_regions[0].regions:
        assert isinstance(region, _StatevectorFusedGateStep)
        assert tuple(instruction.name for instruction in region.instructions) == (
            "ry",
            "rz",
        )


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("native_available", (False, True), ids=("portable", "native"))
def test_native_rotation_clifford_tiles_match_rollback_and_preserve_input(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    native_available: bool,
) -> None:
    if native_available:
        if not native_cpu_one_qubit_layer_available():
            pytest.skip(
                "The optional native CPU one-qubit layer operator is unavailable."
            )
    else:
        monkeypatch.setenv("FQ_NATIVE_CPU_ONE_QUBIT_LAYER", "0")

    generator = torch.Generator().manual_seed(9127)
    inputs = (
        torch.randn((3, 256), generator=generator)
        + 1j * torch.randn((3, 256), generator=generator)
    ).to(dtype)
    original = inputs.clone()
    circuit = Circuit(8, bsz=3, dtype=dtype, inputs=inputs)
    for wire in range(8):
        circuit.ry(wire, 0.07 * (wire + 1)).rz(wire, -0.03 * (wire + 1))
    for wire in range(0, 8, 2):
        circuit.cx(wire, wire + 1)
    for wire in range(8):
        circuit.ry(wire, 0.02 * (wire + 1))

    monkeypatch.setenv("FQ_CPU_NATIVE_ROTATION_CLIFFORD_FUSION", "0")
    expected = circuit.state(refresh=True)
    monkeypatch.setenv("FQ_CPU_NATIVE_ROTATION_CLIFFORD_FUSION", "1")
    actual = circuit.state(refresh=True)

    tolerance = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(inputs, original, atol=0, rtol=0)
    if not native_available:
        assert all(
            not getattr(step, "fused_cx_controls", ())
            for program in circuit._backend_programs.values()
            for step in program
        )
    else:
        selected_program = next(
            value
            for key, value in circuit._backend_programs.items()
            if "cpu_native_rotation_clifford_fusion" in key
            and key[key.index("cpu_native_rotation_clifford_fusion") + 1]
        )
        fused_tiles = tuple(
            step for step in selected_program if getattr(step, "fused_cx_controls", ())
        )
        assert tuple(step.fused_cx_controls for step in fused_tiles) == (
            (0, 2, 4),
            (6,),
        )
        assert tuple(step.fused_cx_targets for step in fused_tiles) == (
            (1, 3, 5),
            (7,),
        )


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_native_scalar_rotation_clifford_matches_rollback(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator().manual_seed(9151)
    inputs = (
        torch.randn((1, 2**16), generator=generator)
        + 1j * torch.randn((1, 2**16), generator=generator)
    ).to(dtype)
    original = inputs.clone()
    circuit = Circuit(16, bsz=1, dtype=dtype, inputs=inputs)
    for wire in range(16):
        circuit.ry(wire, 0.03 * (wire + 1)).rz(wire, -0.02 * (wire + 1))
    for wire in range(0, 16, 2):
        circuit.cx(wire, wire + 1)

    monkeypatch.setenv("FQ_CPU_NATIVE_SCALAR_CLIFFORD_MATCHING", "0")
    expected = circuit.state(refresh=True)
    monkeypatch.setenv("FQ_CPU_NATIVE_SCALAR_CLIFFORD_MATCHING", "1")
    actual = circuit.state(refresh=True)

    tolerance = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(inputs, original, atol=0, rtol=0)
    if native_cpu_one_qubit_layer_available():
        assert (
            circuit._last_statevector_runtime[
                "native_cpu_parameterized_one_qubit_layer_regions"
            ]
            > 0
        )


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_native_scalar_fused_rotation_matches_chain_rollback(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator().manual_seed(9157)
    inputs = (
        torch.randn((1, 2**16), generator=generator)
        + 1j * torch.randn((1, 2**16), generator=generator)
    ).to(dtype)
    original = inputs.clone()
    circuit = Circuit(16, bsz=1, dtype=dtype, inputs=inputs)
    for wire in range(16):
        circuit.rx(wire, 0.01 * (wire + 1))
        circuit.ry(wire, 0.02 * (wire + 1))
        circuit.rz(wire, -0.03 * (wire + 1))
    for wire in range(15):
        circuit.cx(wire, wire + 1)

    monkeypatch.setenv("FQ_CPU_NATIVE_SCALAR_FUSED_ROTATION_LAYER", "0")
    expected = circuit.state(refresh=True)
    monkeypatch.setenv("FQ_CPU_NATIVE_SCALAR_FUSED_ROTATION_LAYER", "1")
    actual = circuit.state(refresh=True)

    tolerance = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(inputs, original, atol=0, rtol=0)
    if native_cpu_one_qubit_layer_available():
        assert (
            circuit._last_statevector_runtime[
                "native_cpu_parameterized_one_qubit_layer_regions"
            ]
            > 0
        )


def test_native_rotation_clifford_tiles_do_not_bypass_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = torch.randn((3, 64), dtype=torch.complex128, requires_grad=True)
    angles = torch.linspace(-0.2, 0.3, 3, dtype=torch.float64, requires_grad=True)
    circuit = _fused_rotation_batch_circuit(inputs, angles)
    circuit.cx(0, 1).cx(2, 3).cx(4, 5)
    monkeypatch.setenv("FQ_CPU_NATIVE_ROTATION_CLIFFORD_FUSION", "1")

    circuit.state(refresh=True).real.sum().backward()

    assert inputs.grad is not None
    assert angles.grad is not None
    assert all(
        not getattr(step, "fused_cx_controls", ())
        for program in circuit._backend_programs.values()
        for step in program
    )


def test_single_qubit_fusion_preserves_wire_order_and_reordering_evidence() -> None:
    layout = ((), ())
    program = tuple(
        statevector_ops._StatevectorGateStep(
            Instruction(name, (wire,)),
            layout,
        )
        for name, wire in (("h", 0), ("x", 1), ("s", 0), ("t", 1))
    )

    fused = statevector_ops._fuse_gate_sequences(program)

    assert tuple(step.wires for step in fused) == ((0,), (1,))
    assert tuple(
        tuple(instruction.name for instruction in step.instructions) for step in fused
    ) == (("h", "s"), ("x", "t"))
    assert all(step.dependency_reordered for step in fused)


def test_two_wire_diagonal_regions_are_partitioned_into_disjoint_matchings() -> None:
    layout = ((), ())
    regions = tuple(
        statevector_ops._StatevectorGateStep(
            Instruction("cz", (left, left + 1)),
            layout,
        )
        for left in range(5)
    )

    optimized = statevector_ops._fuse_cross_wire_diagonal_regions(regions)

    assert len(optimized) == 2
    assert all(
        isinstance(step, statevector_ops._StatevectorCrossWireDiagonalStep)
        for step in optimized
    )
    assert tuple(
        tuple(statevector_ops._region_wires(region) for region in step.regions)
        for step in optimized
        if isinstance(step, statevector_ops._StatevectorCrossWireDiagonalStep)
    ) == (((0, 1), (2, 3), (4, 5)), ((1, 2), (3, 4)))


def test_non_diagonal_region_ends_a_diagonal_matching_segment() -> None:
    layout = ((), ())
    regions = tuple(
        statevector_ops._StatevectorGateStep(Instruction(name, wires), layout)
        for name, wires in (
            ("cz", (0, 1)),
            ("cz", (2, 3)),
            ("cx", (0, 1)),
            ("cz", (0, 1)),
            ("cz", (2, 3)),
        )
    )

    optimized = statevector_ops._fuse_cross_wire_diagonal_regions(regions)

    assert len(optimized) == 3
    assert isinstance(optimized[0], statevector_ops._StatevectorCrossWireDiagonalStep)
    assert isinstance(optimized[1], statevector_ops._StatevectorGateStep)
    assert isinstance(optimized[2], statevector_ops._StatevectorCrossWireDiagonalStep)


def test_consecutive_cz_gates_compile_to_one_graph_step() -> None:
    layout = ((), ())
    program = tuple(
        statevector_ops._StatevectorGateStep(Instruction(name, wires), layout)
        for name, wires in (
            ("cz", (0, 1)),
            ("cz", (2, 0)),
            ("cz", (0, 1)),
            ("cz", (1, 2)),
            ("h", (0,)),
            ("cz", (2, 3)),
        )
    )

    optimized = _fuse_cz_graphs(program)

    assert optimized[0] == _StatevectorCZGraphStep(edges=((0, 2), (1, 2)))
    assert optimized[1:] == list(program[4:])


def test_cz_graph_compilation_respects_custom_matrix_barriers() -> None:
    layout = ((), ())
    custom = statevector_ops._StatevectorGateStep(
        Instruction("cz", (0, 1), matrix=torch.eye(4, dtype=torch.complex128)),
        layout,
    )
    exact = statevector_ops._StatevectorGateStep(Instruction("cz", (1, 2)), layout)

    assert _fuse_cz_graphs((custom, exact)) == [custom, exact]


def test_dense_single_wire_regions_are_packed_in_bounded_groups() -> None:
    assert statevector_ops._CPU_DISJOINT_DENSE_MAX_WIRES == 4
    layout = ((), ())
    regions = tuple(
        statevector_ops._StatevectorFusedGateStep(
            instructions=(Instruction("ry", (wire,), params={"theta": 0.1}),),
            wires=(wire,),
            layout=layout,
        )
        for wire in range(9)
    )

    optimized = statevector_ops._fuse_disjoint_dense_regions(regions)

    assert tuple(
        (
            len(step.regions)
            if isinstance(step, statevector_ops._StatevectorDisjointDenseStep)
            else 1
        )
        for step in optimized
    ) == (4, 4, 1)


def test_large_complex128_state_uses_measured_wider_dense_groups() -> None:
    assert _cpu_disjoint_dense_max_wires(22, 1, torch.complex128) == 8
    assert _cpu_disjoint_dense_max_wires(21, 1, torch.complex128) == 6
    assert _cpu_disjoint_dense_max_wires(20, 1, torch.complex128) == 4
    assert _cpu_disjoint_dense_max_wires(19, 1, torch.complex128) == 6
    assert _cpu_disjoint_dense_max_wires(18, 1, torch.complex128) == 6
    assert _cpu_disjoint_dense_max_wires(17, 1, torch.complex128) == 4
    assert _cpu_disjoint_dense_max_wires(24, 1, torch.complex128) == 6
    assert _cpu_disjoint_dense_max_wires(22, 2, torch.complex128) == 4
    assert _cpu_disjoint_dense_max_wires(22, 1, torch.complex64) == 4
    assert _cpu_disjoint_dense_max_wires(18, 8, torch.complex128) == 6
    assert _cpu_disjoint_dense_max_wires(19, 16, torch.complex128) == 6
    assert _cpu_disjoint_dense_max_wires(17, 32, torch.complex128) == 4
    assert _cpu_disjoint_dense_max_wires(20, 8, torch.complex128) == 4
    assert _cpu_disjoint_dense_max_wires(18, 32, torch.complex64) == 4


def test_adaptive_dense_fusion_width_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("FQ_CPU_ADAPTIVE_DENSE_FUSION_WIDTH", "0")

    assert _cpu_disjoint_dense_max_wires(18, 1, torch.complex128) == 4
    assert _cpu_disjoint_dense_max_wires(20, 1, torch.complex128) == 4
    assert _cpu_disjoint_dense_max_wires(22, 1, torch.complex128) == 6
    assert _cpu_disjoint_dense_max_wires(24, 1, torch.complex128) == 6
    assert _cpu_disjoint_dense_max_wires(18, 32, torch.complex128) == 4
    assert _cpu_disjoint_dense_max_wires(19, 8, torch.complex128) == 4


def test_batched_medium_dense_width_preserves_input_gradient(monkeypatch) -> None:
    generator = torch.Generator().manual_seed(2267)
    values = (
        torch.randn((2, 2**18), generator=generator)
        + 1j * torch.randn((2, 2**18), generator=generator)
    ).to(torch.complex128)

    def execute(enabled: str) -> tuple[torch.Tensor, torch.Tensor]:
        monkeypatch.setenv("FQ_CPU_ADAPTIVE_DENSE_FUSION_WIDTH", enabled)
        inputs = values.clone().requires_grad_(True)
        circuit = Circuit(18, bsz=2, dtype=torch.complex128, inputs=inputs)
        for wire in range(18):
            circuit.ry(wire, 0.03 * (wire + 1))
            circuit.rz(wire, -0.02 * (wire + 1))
        output = circuit.state(refresh=True)
        gradient = torch.autograd.grad(output[:, ::4096].real.sum(), inputs)[0]
        return output.detach(), gradient

    expected_output, expected_gradient = execute("0")
    actual_output, actual_gradient = execute("1")

    torch.testing.assert_close(actual_output, expected_output, atol=2e-13, rtol=2e-13)
    torch.testing.assert_close(
        actual_gradient, expected_gradient, atol=2e-13, rtol=2e-13
    )


def test_dense_single_wire_regions_accept_wider_large_state_bound() -> None:
    layout = ((), ())
    regions = tuple(
        statevector_ops._StatevectorFusedGateStep(
            instructions=(Instruction("ry", (wire,), params={"theta": 0.1}),),
            wires=(wire,),
            layout=layout,
        )
        for wire in range(13)
    )

    optimized = statevector_ops._fuse_disjoint_dense_regions(regions, max_wires=6)

    assert tuple(
        (
            len(step.regions)
            if isinstance(step, statevector_ops._StatevectorDisjointDenseStep)
            else 1
        )
        for step in optimized
    ) == (6, 6, 1)


def test_dense_single_wire_grouping_includes_diagonal_regions() -> None:
    layout = ((), ())
    dense = tuple(
        statevector_ops._StatevectorFusedGateStep(
            instructions=(Instruction("ry", (wire,), params={"theta": 0.1}),),
            wires=(wire,),
            layout=layout,
        )
        for wire in range(4)
    )
    diagonal = statevector_ops._StatevectorFusedGateStep(
        instructions=(Instruction("rz", (4,), params={"theta": 0.2}),),
        wires=(4,),
        layout=layout,
        diagonal=True,
    )

    optimized = statevector_ops._fuse_disjoint_dense_regions(
        (*dense[:2], diagonal, *dense[2:])
    )

    assert len(optimized) == 2
    assert isinstance(optimized[0], statevector_ops._StatevectorDisjointDenseStep)
    assert optimized[0].regions == (*dense[:2], diagonal, dense[2])
    assert optimized[1] is dense[3]


def test_unfused_dense_single_wire_layers_include_fixed_gates() -> None:
    layout = ((), ())
    rotations = tuple(
        statevector_ops._StatevectorGateStep(
            Instruction("ry", (wire,), params={"theta": 0.1}), layout
        )
        for wire in range(6)
    )
    fixed = statevector_ops._StatevectorGateStep(Instruction("x", (0,)), layout)

    optimized = statevector_ops._fuse_disjoint_dense_regions(
        (*rotations[:3], fixed, *rotations[3:])
    )

    assert len(optimized) == 2
    assert isinstance(optimized[0], statevector_ops._StatevectorDisjointDenseStep)
    assert optimized[0].regions == rotations[:3]
    assert isinstance(optimized[1], statevector_ops._StatevectorDisjointDenseStep)
    assert optimized[1].regions == (fixed, *rotations[3:])


def test_mixed_width_dense_regions_use_total_wire_bound() -> None:
    layout = ((), ())
    regions = tuple(
        statevector_ops._StatevectorGateStep(instruction, layout)
        for instruction in (
            Instruction("rxx", (0, 1), params={"theta": 0.1}),
            Instruction("ry", (2,), params={"theta": 0.2}),
            Instruction("crx", (3, 4), params={"theta": 0.3}),
            Instruction("ry", (5,), params={"theta": 0.4}),
        )
    )

    optimized = statevector_ops._fuse_disjoint_dense_regions(regions)

    assert len(optimized) == 2
    assert all(
        isinstance(step, statevector_ops._StatevectorDisjointDenseStep)
        for step in optimized
    )
    assert tuple(
        tuple(statevector_ops._region_wires(region) for region in step.regions)
        for step in optimized
        if isinstance(step, statevector_ops._StatevectorDisjointDenseStep)
    ) == (((0, 1), (2,)), ((3, 4), (5,)))


@pytest.mark.parametrize("gate", ("cx", "swap"))
def test_two_wire_permutation_gate_ends_dense_group(gate: str) -> None:
    layout = ((), ())
    regions = tuple(
        statevector_ops._StatevectorGateStep(instruction, layout)
        for instruction in (
            Instruction("ry", (0,), params={"theta": 0.1}),
            Instruction(gate, (1, 2)),
            Instruction("ry", (3,), params={"theta": 0.2}),
        )
    )

    optimized = statevector_ops._fuse_disjoint_dense_regions(regions)

    assert optimized == list(regions)


def test_two_dense_two_wire_regions_are_not_grouped() -> None:
    layout = ((), ())
    regions = tuple(
        statevector_ops._StatevectorGateStep(instruction, layout)
        for instruction in (
            Instruction("rxx", (0, 1), params={"theta": 0.1}),
            Instruction("crx", (2, 3), params={"theta": 0.2}),
        )
    )

    optimized = statevector_ops._fuse_disjoint_dense_regions(regions)

    assert optimized == list(regions)


def test_rotation_region_angles_preserve_values_and_gradients() -> None:
    circuit = Circuit(1)
    theta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    step = statevector_ops._StatevectorFusedGateStep(
        instructions=(Instruction("rx", (0,), params={"theta": theta}),),
        wires=(0,),
        layout=((), ()),
    )
    angles = _rotation_region_angles(
        circuit, (step, step), torch.zeros(2, 2, dtype=torch.complex128), None
    )
    assert angles is not None
    torch.testing.assert_close(angles, theta.expand(2, 2, 1))
    torch.testing.assert_close(
        torch.autograd.grad(angles.sum(), theta)[0], theta.new_tensor(4)
    )


def test_rotation_region_angles_decline_unparameterized_gate() -> None:
    step = statevector_ops._StatevectorFusedGateStep(
        instructions=(Instruction("h", (0,)),), wires=(0,), layout=((), ())
    )
    assert (
        _rotation_region_angles(
            Circuit(1), (step,), torch.zeros(1, 2, dtype=torch.complex128), None
        )
        is None
    )


def test_rotation_sequence_rejects_empty_topology() -> None:
    with pytest.raises(ValueError, match="RX/RY/RZ topology"):
        statevector_ops._batched_rotation_sequence_matrices(
            torch.empty(2, 1, 0), names=(), dtype=torch.complex64
        )


def test_rotation_sequence_matches_closed_form_values_and_gradients() -> None:
    angles = torch.linspace(-0.7, 0.9, 18, dtype=torch.float64).reshape(2, 3, 3)
    angles.requires_grad_()
    actual = statevector_ops._batched_rotation_sequence_matrices(
        angles, names=("rx", "ry", "rz"), dtype=torch.complex128
    )
    expected = statevector_ops._batched_rx_ry_rz_matrices(angles)
    actual_gradient = torch.autograd.grad(actual.real.sum(), angles, retain_graph=True)[
        0
    ]
    expected_gradient = torch.autograd.grad(expected.real.sum(), angles)[0]

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_zero_basis_indices_preserve_wire_order():
    indices = _zero_basis_local_indices(
        0,
        4,
        (1, 3),
        n_wires=4,
        rank_bits=0,
        device=torch.device("cpu"),
    )

    torch.testing.assert_close(indices, torch.tensor([0, 2, 8, 10]))


def test_basis_bit_extraction_preserves_requested_wire_order():
    basis = _basis_indices_for_wires(torch.arange(8), n_wires=3, wires=(2, 0))

    torch.testing.assert_close(basis, torch.tensor([0, 2, 0, 2, 1, 3, 1, 3]))


def test_gate_basis_offsets_preserve_wire_order():
    assert _wire_mask(4, 1) == 4
    assert tuple(_basis_offset(4, (1, 3), basis) for basis in range(4)) == (
        0,
        1,
        4,
        5,
    )


@pytest.mark.parametrize(
    ("wire_count", "gate_wires"),
    (
        (2, (0,)),
        (2, (1,)),
        (2, (0, 1)),
        (3, (0,)),
        (3, (2,)),
        (3, (0, 2)),
        (5, (1,)),
        (5, (0, 4)),
        (5, (1, 3)),
        (8, (3,)),
        (8, (2, 6)),
        (8, (0, 7)),
    ),
)
@pytest.mark.parametrize("rank_bits", (0, 1))
def test_device_basis_offset_table_matches_the_host_expansion(
    wire_count, gate_wires, rank_bits
):
    """The device offset table is the host expansion, computed without a copy.

    The host list it replaced was copied to the device once per local gate per
    execution. Deriving the same table from device arithmetic is only correct if
    it is the same table, so it is compared entry by entry against the scalar
    expansion that stays authoritative for the JAX and layout paths.
    """

    expected = torch.tensor(
        [
            _basis_offset(wire_count, gate_wires, basis) >> rank_bits
            for basis in range(1 << len(gate_wires))
        ],
        dtype=torch.long,
    )

    table = _basis_offsets_tensor(
        wire_count,
        gate_wires,
        rank_bits=rank_bits,
        device=torch.device("cpu"),
    )

    assert table.dtype == torch.long
    torch.testing.assert_close(table, expected)


def test_local_eager_gate_kernel_is_usable_without_runtime_models():
    amplitudes = torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64)
    x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64)

    evolved, peak_bytes = _apply_local_gate_eager(
        amplitudes,
        x,
        (1,),
        n_wires=2,
        rank_bits=0,
        chunk_amplitudes=2,
    )

    torch.testing.assert_close(
        evolved, torch.tensor([[0, 1, 0, 0]], dtype=torch.complex64)
    )
    assert peak_bytes >= evolved.numel() * evolved.element_size()


def test_diagonal_eager_gate_kernel_is_usable_without_runtime_models():
    amplitudes = torch.ones((1, 4), dtype=torch.complex64)
    diagonal = torch.tensor([1, 1j], dtype=torch.complex64)

    evolved, scratch_bytes = _apply_diagonal_gate_eager(
        amplitudes,
        diagonal,
        torch.arange(4),
        (1,),
        n_wires=2,
    )

    torch.testing.assert_close(
        evolved, torch.tensor([[1, 1j, 1, 1j]], dtype=torch.complex64)
    )
    assert scratch_bytes == evolved.numel() * evolved.element_size()


@pytest.mark.parametrize("rank_basis", (0, 1))
def test_rank_pair_gate_kernel_is_usable_without_runtime_models(rank_basis):
    local = torch.tensor([[1 + 2j, 3 + 4j]], dtype=torch.complex64)
    remote = torch.tensor([[5 + 6j, 7 + 8j]], dtype=torch.complex64)
    matrix = torch.tensor([[2, 3], [5, 7]], dtype=torch.complex64)
    basis_zero, basis_one = (local, remote) if rank_basis == 0 else (remote, local)

    updated, scratch_bytes = _combine_rank_pair_gate_eager(
        local, remote, matrix, rank_basis=rank_basis
    )

    expected = basis_zero * matrix[rank_basis, 0] + basis_one * matrix[rank_basis, 1]
    torch.testing.assert_close(updated, expected)
    assert scratch_bytes == 3 * updated.numel() * updated.element_size()


def test_gate_basis_block_combination_is_usable_without_runtime_models():
    basis_inputs = (
        torch.tensor([[1, 2]], dtype=torch.complex64),
        torch.tensor([[3, 4]], dtype=torch.complex64),
    )
    matrix = torch.tensor([[2, 3], [5, 7]], dtype=torch.complex64)
    output_basis = torch.tensor([0, 1])

    updated, scratch_bytes = _combine_gate_basis_blocks_eager(
        basis_inputs, matrix, output_basis
    )

    torch.testing.assert_close(updated, torch.tensor([[11, 38]], dtype=torch.complex64))
    assert scratch_bytes == 4 * updated.numel() * updated.element_size()


def test_gate_basis_block_combination_supports_batched_matrices():
    vectors = torch.tensor([[1, 3], [2, 4]], dtype=torch.complex64)
    matrices = torch.tensor(
        [[[2, 3], [5, 7]], [[11, 13], [17, 19]]], dtype=torch.complex64
    )
    basis_inputs = tuple(
        vectors[:, basis : basis + 1].expand(-1, 2) for basis in range(2)
    )

    updated, _ = _combine_gate_basis_blocks_eager(
        basis_inputs, matrices, torch.arange(2)
    )

    expected = torch.bmm(matrices, vectors.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(updated, expected)


def test_constant_gate_matrix_is_constructed_on_the_target_device(monkeypatch):
    """A constant gate is built where it runs, not on the host and copied.

    Building it on the host made every execution of a constant gate copy its
    matrix across, because `gate_matrix` caches a fixed gate per device and the
    cache key therefore named the host. The copy was a real transfer in the
    amplitudes' stream. Nothing about a two-by-two constant needs the host, so a
    constant gate is built on the device the gate runs on.
    """

    observed = {}

    def recording_gate_matrix(instruction, *, bsz, device, dtype):
        observed["device"] = torch.device(device)
        return torch.eye(2, dtype=dtype, device=device)

    monkeypatch.setattr(statevector_ops, "_gate_matrix", recording_gate_matrix)
    matrix = _instruction_matrix(
        Instruction("rx", (0,), {"theta": 0.2}),
        device=torch.device("meta"),
        dtype=torch.complex128,
    )

    assert observed["device"].type == "meta"
    assert matrix.device.type == "meta"
    assert matrix.dtype == torch.complex128


def test_constant_gate_matrix_is_still_built_on_the_host_for_a_host_run(
    monkeypatch,
):
    """The CPU fast path is unchanged: a CPU gate is constructed on the CPU."""

    observed = {}

    def recording_gate_matrix(instruction, *, bsz, device, dtype):
        observed["device"] = torch.device(device)
        return torch.eye(2, dtype=dtype, device=device)

    monkeypatch.setattr(statevector_ops, "_gate_matrix", recording_gate_matrix)
    matrix = _instruction_matrix(
        Instruction("rx", (0,), {"theta": 0.2}),
        device=torch.device("cpu"),
        dtype=torch.complex128,
    )

    assert observed["device"].type == "cpu"
    assert matrix.device.type == "cpu"


def test_tensor_parameter_matrix_preserves_device_autograd_path(monkeypatch):
    observed = {}
    theta = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)

    def recording_gate_matrix(instruction, *, bsz, device, dtype):
        observed["device"] = torch.device(device)
        return torch.eye(2, dtype=dtype, device=device)

    monkeypatch.setattr(statevector_ops, "_gate_matrix", recording_gate_matrix)
    _instruction_matrix(
        Instruction("rx", (0,), {"theta": theta}),
        device=torch.device("meta"),
        dtype=torch.complex128,
    )

    assert observed["device"].type == "meta"


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("wire", (0, 1, 3))
def test_cpu_single_qubit_direct_kernel_matches_layout_reference(dtype, wire):
    generator = torch.Generator().manual_seed(1729 + wire)
    state = torch.randn((3, 16), dtype=dtype, generator=generator)
    matrix = torch.randn((3, 2, 2), dtype=dtype, generator=generator)

    actual = _apply_matrix(state, matrix, (wire,), 4)
    expected = _apply_matrix_layout(state, matrix, (wire,), 4)

    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()


def test_cpu_single_qubit_direct_kernel_does_not_dispatch_bmm(monkeypatch):
    state = torch.randn((2, 32), dtype=torch.complex128)
    matrix = torch.randn((2, 2), dtype=torch.complex128)

    def reject_bmm(*args, **kwargs):
        raise AssertionError("CPU single-qubit fast path must not call torch.bmm")

    monkeypatch.setattr(torch, "bmm", reject_bmm)

    result = _apply_matrix(state, matrix, (2,), 5)

    assert result.shape == state.shape


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_single_qubit_preallocated_output_is_bitwise_rollback_safe(
    monkeypatch, dtype
):
    generator = torch.Generator().manual_seed(1731)
    state = torch.randn((3, 32), dtype=dtype, generator=generator)
    matrix = torch.randn((3, 2, 2), dtype=dtype, generator=generator)

    monkeypatch.setenv("FQ_CPU_SINGLE_QUBIT_PREALLOCATE_OUTPUT", "0")
    functional = _apply_matrix(state, matrix, (2,), 5)
    monkeypatch.setenv("FQ_CPU_SINGLE_QUBIT_PREALLOCATE_OUTPUT", "1")
    preallocated = _apply_matrix(state, matrix, (2,), 5)

    assert torch.equal(preallocated, functional)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_matrix_layout_early_release_is_bitwise_rollback_safe(monkeypatch, dtype):
    generator = torch.Generator().manual_seed(1732)
    state = torch.randn((3, 64), dtype=dtype, generator=generator)
    matrix = torch.randn((3, 16, 16), dtype=dtype, generator=generator)

    monkeypatch.setenv("FQ_CPU_RELEASE_MATRIX_LAYOUT_INPUT", "0")
    retained = _apply_matrix_layout(state, matrix, (3, 1, 5, 0), 6)
    monkeypatch.setenv("FQ_CPU_RELEASE_MATRIX_LAYOUT_INPUT", "1")
    released = _apply_matrix_layout(state, matrix, (3, 1, 5, 0), 6)

    assert torch.equal(released, retained)


def test_cpu_single_qubit_direct_kernel_preserves_state_and_matrix_gradients():
    generator = torch.Generator().manual_seed(1733)
    state = torch.randn(
        (2, 8), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    matrix = torch.randn(
        (2, 2, 2), dtype=torch.complex128, generator=generator, requires_grad=True
    )

    actual = _apply_matrix(state, matrix, (1,), 3)
    expected = _apply_matrix_layout(state, matrix, (1,), 3)
    actual_loss = torch.abs(actual).square().sum()
    expected_loss = torch.abs(expected).square().sum()
    actual_gradients = torch.autograd.grad(
        actual_loss, (state, matrix), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(expected_loss, (state, matrix))

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("batched_matrix", (False, True))
def test_cpu_reversed_trailing_two_qubit_kernel_matches_layout_reference(
    dtype, batched_matrix
):
    generator = torch.Generator().manual_seed(1739)
    state = torch.randn((3, 32), dtype=dtype, generator=generator)
    matrix_shape = (3, 4, 4) if batched_matrix else (4, 4)
    matrix = torch.randn(matrix_shape, dtype=dtype, generator=generator)

    actual = _apply_matrix(state, matrix, (4, 3), 5)
    expected = _apply_matrix_layout(state, matrix, (4, 3), 5)

    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()


def test_cpu_reversed_trailing_two_qubit_kernel_bypasses_layout(monkeypatch):
    state = torch.randn((2, 32), dtype=torch.complex128)
    matrix = torch.randn((4, 4), dtype=torch.complex128)

    def reject_layout(*args, **kwargs):
        raise AssertionError("reversed trailing two-qubit fast path must bypass layout")

    monkeypatch.setattr(statevector_ops, "_apply_matrix_layout", reject_layout)

    result = _apply_matrix(state, matrix, (4, 3), 5)

    assert result.shape == state.shape


def test_small_cpu_nonadjacent_two_qubit_orders_keep_layout_path(monkeypatch):
    state = torch.randn((2, 32), dtype=torch.complex128)
    matrix = torch.randn((4, 4), dtype=torch.complex128)
    observed = []

    def recording_layout(state, matrix, wires, n_wires, layout=None):
        observed.append(tuple(wires))
        return state.clone()

    monkeypatch.setattr(statevector_ops, "_apply_matrix_layout", recording_layout)

    # The strided kernel is reserved for a measured large-state shape class.
    _apply_matrix(state, matrix, (1, 3), 5)
    _apply_matrix(state, matrix, (3, 1), 5)

    assert observed == [(1, 3), (3, 1)]


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("batched_matrix", (False, True))
@pytest.mark.parametrize("wires", ((0, 2), (2, 0), (1, 4), (4, 1)))
def test_cpu_strided_two_qubit_kernel_matches_layout_reference(
    dtype, batched_matrix, wires
):
    generator = torch.Generator().manual_seed(1763 + sum(wires))
    state = torch.randn((3, 32), dtype=dtype, generator=generator)
    matrix_shape = (3, 4, 4) if batched_matrix else (4, 4)
    matrix = torch.randn(matrix_shape, dtype=dtype, generator=generator)

    actual = _apply_strided_two_qubit_matrix_cpu(state, matrix, wires, 5)
    expected = _apply_matrix_layout(state, matrix, wires, 5)

    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()


def test_cpu_strided_two_qubit_kernel_preserves_gradients():
    generator = torch.Generator().manual_seed(1777)
    state = torch.randn(
        (2, 32), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    matrix = torch.randn(
        (2, 4, 4), dtype=torch.complex128, generator=generator, requires_grad=True
    )

    actual = _apply_strided_two_qubit_matrix_cpu(state, matrix, (3, 0), 5)
    expected = _apply_matrix_layout(state, matrix, (3, 0), 5)
    actual_gradients = torch.autograd.grad(
        torch.abs(actual).square().sum(), (state, matrix), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(
        torch.abs(expected).square().sum(), (state, matrix)
    )

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize(
    ("dtype", "batch", "amplitudes", "threads", "wires", "expected"),
    (
        (torch.complex128, 4, 1 << 21, 4, (0, 2), True),
        (torch.complex128, 8, 1 << 21, 8, (5, 2), True),
        (torch.complex64, 4, 1 << 21, 4, (0, 2), False),
        (torch.complex128, 3, 1 << 21, 4, (0, 2), False),
        (torch.complex128, 4, 1 << 20, 4, (0, 2), False),
        (torch.complex128, 4, 1 << 21, 2, (0, 2), False),
        (torch.complex128, 4, 1 << 21, 4, (3, 5), False),
        (torch.complex128, 4, 1 << 21, 4, (0, 4), False),
    ),
)
def test_cpu_strided_two_qubit_cost_model_selects_measured_shape_class(
    monkeypatch, dtype, batch, amplitudes, threads, wires, expected
):
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    state = torch.empty((batch, amplitudes), dtype=dtype, device="meta")

    assert (
        two_qubit_cpu._prefer_strided_two_qubit_matrix_cpu(state, wires, 21) is expected
    )


def test_cpu_selected_nonadjacent_pair_bypasses_layout(monkeypatch):
    state = torch.randn((2, 32), dtype=torch.complex128)
    matrix = torch.randn((4, 4), dtype=torch.complex128)
    observed = []

    def selected(state, matrix, wires, n_wires):
        observed.append(tuple(wires))
        return state.clone()

    def reject_layout(*args, **kwargs):
        raise AssertionError("selected nonadjacent fast path must bypass layout")

    monkeypatch.setattr(
        two_qubit_cpu, "_apply_preferred_nonadjacent_two_qubit_matrix_cpu", selected
    )
    monkeypatch.setattr(statevector_ops, "_apply_matrix_layout", reject_layout)

    result = _apply_matrix(state, matrix, (0, 2), 5)

    assert result.shape == state.shape
    assert observed == [(0, 2)]


def test_cpu_reversed_trailing_two_qubit_kernel_preserves_gradients():
    generator = torch.Generator().manual_seed(1741)
    state = torch.randn(
        (2, 16), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    matrix = torch.randn(
        (2, 4, 4), dtype=torch.complex128, generator=generator, requires_grad=True
    )

    actual = _apply_matrix(state, matrix, (3, 2), 4)
    expected = _apply_matrix_layout(state, matrix, (3, 2), 4)
    actual_gradients = torch.autograd.grad(
        torch.abs(actual).square().sum(), (state, matrix), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(
        torch.abs(expected).square().sum(), (state, matrix)
    )

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("batched_matrix", (False, True))
@pytest.mark.parametrize("wires", ((0, 1), (1, 2), (2, 3), (3, 4)))
def test_cpu_adjacent_two_qubit_kernel_matches_layout_reference(
    dtype, batched_matrix, wires
):
    generator = torch.Generator().manual_seed(1801 + sum(wires))
    state = torch.randn((3, 32), dtype=dtype, generator=generator)
    matrix_shape = (3, 4, 4) if batched_matrix else (4, 4)
    matrix = torch.randn(matrix_shape, dtype=dtype, generator=generator)

    actual = _apply_matrix(state, matrix, wires, 5)
    expected = _apply_matrix_layout(state, matrix, wires, 5)

    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()


def test_cpu_adjacent_two_qubit_kernel_bypasses_layout(monkeypatch):
    state = torch.randn((2, 1 << 14), dtype=torch.complex128)
    matrix = torch.randn((4, 4), dtype=torch.complex128)

    def reject_layout(*args, **kwargs):
        raise AssertionError("adjacent two-qubit fast path must bypass layout")

    monkeypatch.setattr(statevector_ops, "_apply_matrix_layout", reject_layout)

    result = _apply_matrix(state, matrix, (0, 1), 14)

    assert result.shape == state.shape


def test_non_cpu_adjacent_pair_keeps_the_layout_path(monkeypatch):
    """The contiguous kernel is CPU-only; another device keeps the layout route.

    ``meta`` stands in for a device this host cannot allocate: the routing
    predicate is a device-type test, so a meta tensor exercises the same branch
    an accelerator would take without needing a CUDA device.
    """

    observed = []

    def recording_layout(state, matrix, wires, n_wires, layout=None):
        observed.append((tuple(wires), state.device.type))
        return state

    monkeypatch.setattr(statevector_ops, "_apply_matrix_layout", recording_layout)
    state = torch.empty((1, 32), dtype=torch.complex128, device="meta")
    matrix = torch.empty((4, 4), dtype=torch.complex128, device="meta")

    _apply_matrix(state, matrix, (1, 2), 5)

    assert observed == [((1, 2), "meta")]


@pytest.mark.parametrize(
    ("dtype", "threads", "n_wires", "first_wire", "expected"),
    (
        (torch.complex64, 1, 10, 4, True),
        (torch.complex64, 1, 16, 0, True),
        (torch.complex64, 1, 16, 5, False),
        (torch.complex64, 1, 16, 13, True),
        (torch.complex64, 1, 20, 16, False),
        (torch.complex64, 4, 20, 16, True),
        (torch.complex128, 1, 16, 5, True),
        (torch.complex128, 1, 16, 9, False),
        (torch.complex128, 1, 16, 12, True),
    ),
)
def test_cpu_adjacent_two_qubit_cost_model_selects_measured_shape_classes(
    monkeypatch, dtype, threads, n_wires, first_wire, expected
):
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    state = torch.empty((1, 1 << n_wires), dtype=dtype)

    assert (
        two_qubit_cpu._prefer_blocked_two_qubit_matrix_cpu(
            state,
            first_wire=first_wire,
            n_wires=n_wires,
        )
        is expected
    )


def test_cpu_reversed_adjacent_two_qubit_cost_model_keeps_tiny_states_on_layout():
    state = torch.empty((1, 32), dtype=torch.complex128)

    assert not two_qubit_cpu._prefer_blocked_two_qubit_matrix_cpu(
        state,
        first_wire=1,
        n_wires=5,
        matrix_is_bit_reversed=True,
    )


def test_cpu_adjacent_two_qubit_middle_stride_keeps_layout_path(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    state = torch.randn((2, 1 << 16), dtype=torch.complex64)
    matrix = torch.randn((4, 4), dtype=torch.complex64)
    observed = []

    def recording_layout(state, matrix, wires, n_wires, layout=None):
        observed.append(tuple(wires))
        return state.clone()

    monkeypatch.setattr(statevector_ops, "_apply_matrix_layout", recording_layout)

    _apply_matrix(state, matrix, (5, 6), 16)
    _apply_matrix(state, matrix, (6, 5), 16)

    assert observed == [(5, 6), (6, 5)]


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("batched_matrix", (False, True))
def test_cpu_reversed_adjacent_two_qubit_kernel_matches_layout_reference(
    dtype, batched_matrix
):
    generator = torch.Generator().manual_seed(1807)
    state = torch.randn((2, 1 << 14), dtype=dtype, generator=generator)
    matrix_shape = (2, 4, 4) if batched_matrix else (4, 4)
    matrix = torch.randn(matrix_shape, dtype=dtype, generator=generator)

    actual = _apply_matrix(state, matrix, (1, 0), 14)
    expected = _apply_matrix_layout(state, matrix, (1, 0), 14)

    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()


def test_cpu_reversed_adjacent_two_qubit_kernel_preserves_gradients():
    generator = torch.Generator().manual_seed(1809)
    state = torch.randn(
        (2, 1 << 10),
        dtype=torch.complex128,
        generator=generator,
        requires_grad=True,
    )
    matrix = torch.randn(
        (2, 4, 4), dtype=torch.complex128, generator=generator, requires_grad=True
    )

    actual = _apply_matrix(state, matrix, (2, 1), 10)
    expected = _apply_matrix_layout(state, matrix, (2, 1), 10)
    actual_gradients = torch.autograd.grad(
        torch.abs(actual).square().sum(), (state, matrix), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(
        torch.abs(expected).square().sum(), (state, matrix)
    )

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_cpu_ascending_trailing_pair_uses_the_adjacent_kernel(monkeypatch):
    """The pair ``(n - 2, n - 1)`` is index-adjacent and takes the shared kernel.

    Its block stride is one, so it runs the same multiplication sequence the
    dedicated trailing kernel used to own, while the descending trailing pair
    keeps that dedicated kernel.
    """

    observed = []
    adjacent_kernel = two_qubit_cpu._apply_adjacent_two_qubit_matrix_cpu

    def recording_kernel(state, matrix, *, first_wire, n_wires):
        observed.append((int(first_wire), int(n_wires)))
        return adjacent_kernel(state, matrix, first_wire=first_wire, n_wires=n_wires)

    monkeypatch.setattr(
        two_qubit_cpu, "_apply_adjacent_two_qubit_matrix_cpu", recording_kernel
    )
    state = torch.randn((2, 32), dtype=torch.complex128)
    matrix = torch.randn((4, 4), dtype=torch.complex128)

    _apply_matrix(state, matrix, (3, 4), 5)
    _apply_matrix(state, matrix, (4, 3), 5)

    assert observed == [(3, 5)]


def test_cpu_adjacent_two_qubit_kernel_preserves_gradients():
    generator = torch.Generator().manual_seed(1805)
    state = torch.randn(
        (2, 32), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    matrix = torch.randn(
        (2, 4, 4), dtype=torch.complex128, generator=generator, requires_grad=True
    )

    actual = _apply_matrix(state, matrix, (1, 2), 5)
    expected = _apply_matrix_layout(state, matrix, (1, 2), 5)
    actual_gradients = torch.autograd.grad(
        torch.abs(actual).square().sum(), (state, matrix), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(
        torch.abs(expected).square().sum(), (state, matrix)
    )

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_cpu_adjacent_two_qubit_kernel_refuses_wires_outside_the_statevector():
    state = torch.randn((1, 32), dtype=torch.complex128)
    matrix = torch.randn((4, 4), dtype=torch.complex128)

    with pytest.raises(ValueError, match="outside the statevector"):
        _apply_adjacent_two_qubit_matrix_cpu(state, matrix, first_wire=4, n_wires=5)


def _adjacent_two_wire_circuit(
    batch: int,
    dtype: torch.dtype,
    *,
    requires_grad: bool = False,
) -> tuple[Circuit, torch.Tensor, torch.Tensor]:
    """Build a circuit whose dense two-wire gates sit on adjacent wire pairs."""

    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    generator = torch.Generator().manual_seed(1811)
    inputs = torch.randn(
        (batch, 32),
        dtype=dtype,
        generator=generator,
        requires_grad=requires_grad,
    )
    angles = torch.linspace(-0.5, 0.6, 4, dtype=real_dtype, requires_grad=requires_grad)
    circuit = Circuit(5, dtype=dtype, inputs=inputs)
    circuit.rxx(0, 1, theta=angles[0])
    circuit.ryy(1, 2, theta=angles[1])
    circuit.rzz(2, 3, theta=angles[2])
    circuit.rxx(3, 4, theta=angles[3])
    return circuit, inputs, angles


def _route_adjacent_kernel_through_layout(monkeypatch) -> None:
    """Send the adjacent pairs back to the layout path.

    The kernel has no environment switch, so this substitution is the rollback
    reference for the tests below: it is the same circuit, the same gate order,
    and the same number of applies, differing only in the two-wire arithmetic.
    """

    def layout_only(state, matrix, *, first_wire, n_wires):
        return _apply_matrix_layout(
            state,
            matrix,
            (first_wire, first_wire + 1),
            n_wires,
        )

    monkeypatch.setattr(
        two_qubit_cpu, "_apply_adjacent_two_qubit_matrix_cpu", layout_only
    )


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("batch", (1, 3))
def test_cpu_adjacent_two_wire_circuit_matches_layout_execution(
    monkeypatch, dtype: torch.dtype, batch: int
) -> None:
    reference_circuit, _, _ = _adjacent_two_wire_circuit(batch, dtype)
    expected = reference_circuit.state(refresh=True)
    expected_applies = reference_circuit._last_statevector_runtime[
        "statevector_apply_count"
    ]

    _route_adjacent_kernel_through_layout(monkeypatch)
    layout_circuit, _, _ = _adjacent_two_wire_circuit(batch, dtype)
    actual = layout_circuit.state(refresh=True)

    torch.testing.assert_close(actual, expected)
    # The gain is a cheaper kernel per apply, not fewer statevector passes.
    assert (
        layout_circuit._last_statevector_runtime["statevector_apply_count"]
        == expected_applies
    )


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_adjacent_two_wire_circuit_preserves_parameter_autograd(
    monkeypatch, dtype: torch.dtype
) -> None:
    reference_circuit, reference_inputs, reference_angles = _adjacent_two_wire_circuit(
        2, dtype, requires_grad=True
    )
    expected = reference_circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        expected.real.sum(),
        (reference_inputs, reference_angles),
        retain_graph=True,
    )

    _route_adjacent_kernel_through_layout(monkeypatch)
    circuit, inputs, angles = _adjacent_two_wire_circuit(2, dtype, requires_grad=True)
    actual = circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(actual.real.sum(), (inputs, angles))

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("wires", ((0,), (2,), (0, 2), (2, 0)))
def test_cpu_diagonal_kernel_matches_layout_reference(wires):
    generator = torch.Generator().manual_seed(1741 + sum(wires))
    state = torch.randn((2, 8), dtype=torch.complex128, generator=generator)
    dim = 2 ** len(wires)
    diagonal = torch.randn((2, dim), dtype=torch.complex128, generator=generator)
    matrix = torch.diag_embed(diagonal)

    actual = _apply_diagonal_matrix(state, matrix, wires, 3)
    expected = _apply_matrix_layout(state, matrix, wires, 3)

    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("wires", ((0, 2, 4), (4, 1, 3)))
def test_cpu_cross_wire_diagonal_kernel_matches_sequential_application(dtype, wires):
    generator = torch.Generator().manual_seed(1753 + sum(wires))
    state = torch.randn((3, 32), dtype=dtype, generator=generator)
    diagonals = tuple(
        torch.randn((3, 2), dtype=dtype, generator=generator) for _ in wires
    )

    actual = _apply_cross_wire_diagonal_cpu(state, diagonals, wires, 5)
    expected = state
    for wire, diagonal in zip(wires, diagonals, strict=True):
        expected = _apply_diagonal_matrix(
            expected, torch.diag_embed(diagonal), (wire,), 5
        )

    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()


def test_cpu_cross_wire_diagonal_kernel_preserves_gradients():
    generator = torch.Generator().manual_seed(1759)
    state = torch.randn(
        (2, 16), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    diagonals = tuple(
        torch.randn(
            (2, 2), dtype=torch.complex128, generator=generator, requires_grad=True
        )
        for _ in range(3)
    )
    wires = (3, 0, 2)

    actual = _apply_cross_wire_diagonal_cpu(state, diagonals, wires, 4)
    expected = state
    for wire, diagonal in zip(wires, diagonals, strict=True):
        expected = _apply_diagonal_matrix(
            expected, torch.diag_embed(diagonal), (wire,), 4
        )
    actual_gradients = torch.autograd.grad(
        torch.abs(actual).square().sum(), (state, *diagonals), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(
        torch.abs(expected).square().sum(), (state, *diagonals)
    )

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_cz_graph_kernel_matches_sequential_application_and_gradient(dtype):
    generator = torch.Generator().manual_seed(1760)
    state = torch.randn((2, 64), dtype=dtype, generator=generator, requires_grad=True)
    edges = ((0, 5), (1, 3), (5, 2), (3, 0), (4, 2))
    signs, wires = _cz_graph_signs_cpu(edges, device=state.device)

    actual = _apply_cz_graph_cpu(state, signs, wires, n_wires=6)
    expected = state
    diagonal = torch.tensor((1, 1, 1, -1), dtype=dtype)
    for edge in edges:
        expected = _apply_diagonal_matrix(
            expected, torch.diag(diagonal), edge, n_wires=6
        )
    actual_gradient = torch.autograd.grad(actual.real.sum(), state, retain_graph=True)[
        0
    ]
    expected_gradient = torch.autograd.grad(expected.real.sum(), state)[0]

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert signs.dtype == torch.int8
    assert signs.numel() == 2 ** len(wires)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_cz_graph_can_update_an_owned_state_in_place(dtype):
    generator = torch.Generator().manual_seed(1762)
    state = torch.randn((2, 64), dtype=dtype, generator=generator)
    signs, wires = _cz_graph_signs_cpu(((0, 5), (1, 3), (4, 2)), device=state.device)
    expected = _apply_cz_graph_cpu(state.clone(), signs, wires, n_wires=6)
    storage = state.untyped_storage().data_ptr()

    actual = _apply_cz_graph_cpu(state, signs, wires, n_wires=6, inplace=True)

    assert actual is state
    assert actual.untyped_storage().data_ptr() == storage
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_disjoint_diagonal_regions_match_sequential_application(dtype):
    generator = torch.Generator().manual_seed(1761)
    state = torch.randn((2, 32), dtype=dtype, generator=generator)
    wire_groups = ((3, 1), (0,), (4, 2))
    diagonals = tuple(
        torch.randn((2, 2 ** len(wires)), dtype=dtype, generator=generator)
        for wires in wire_groups
    )

    actual = _apply_disjoint_diagonal_regions_cpu(
        state, diagonals, wire_groups, n_wires=5
    )
    expected = state
    for wires, diagonal in zip(wire_groups, diagonals, strict=True):
        expected = _apply_diagonal_matrix(
            expected, torch.diag_embed(diagonal), wires, n_wires=5
        )

    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()


def test_cpu_disjoint_diagonal_regions_reject_overlapping_wires():
    state = torch.ones((1, 8), dtype=torch.complex64)
    diagonals = (
        torch.ones((1, 4), dtype=torch.complex64),
        torch.ones((1, 4), dtype=torch.complex64),
    )

    with pytest.raises(ValueError, match="wire-disjoint"):
        _apply_disjoint_diagonal_regions_cpu(
            state, diagonals, ((0, 1), (1, 2)), n_wires=3
        )


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_batched_kronecker_product_matches_torch_kron(dtype):
    generator = torch.Generator().manual_seed(1762)
    matrices = tuple(
        torch.randn((2, dimension, dimension), dtype=dtype, generator=generator)
        for dimension in (2, 4, 2)
    )

    actual = _batched_kronecker_product(matrices, batch_size=2)
    expected = torch.stack(
        tuple(
            torch.kron(
                torch.kron(matrices[0][batch], matrices[1][batch]), matrices[2][batch]
            )
            for batch in range(2)
        )
    )

    torch.testing.assert_close(actual, expected)


def test_cpu_cross_wire_diagonal_circuit_preserves_parameter_autograd(monkeypatch):
    generator = torch.Generator().manual_seed(1763)
    inputs = torch.randn(
        (2, 16), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    angles = torch.linspace(-0.4, 0.5, 4, dtype=torch.float64, requires_grad=True)
    circuit = Circuit(4, dtype=torch.complex128, inputs=inputs)
    for wire in range(4):
        circuit.rz(wire, theta=angles[wire]).p(wire, theta=0.07 * (wire + 1))

    monkeypatch.setenv("FQ_CPU_CROSS_WIRE_DIAGONAL_FUSION", "0")
    expected = circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        torch.abs(expected).square().sum(), (inputs, angles), retain_graph=True
    )
    monkeypatch.setenv("FQ_CPU_CROSS_WIRE_DIAGONAL_FUSION", "1")
    actual = circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(
        torch.abs(actual).square().sum(), (inputs, angles)
    )

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)
    assert circuit._last_statevector_runtime["statevector_apply_count"] == 1


def test_cpu_two_wire_diagonal_matchings_preserve_parameter_autograd(monkeypatch):
    generator = torch.Generator().manual_seed(1767)
    inputs = torch.randn(
        (2, 64), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    angles = torch.linspace(-0.4, 0.5, 5, dtype=torch.float64, requires_grad=True)
    circuit = Circuit(6, dtype=torch.complex128, inputs=inputs)
    for left in range(5):
        if left % 2:
            circuit.cphase(left, left + 1, theta=angles[left])
        else:
            circuit.rzz(left, left + 1, theta=angles[left])

    monkeypatch.setenv("FQ_CPU_CROSS_WIRE_DIAGONAL_FUSION", "0")
    expected = circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        expected.real.sum(), (inputs, angles), retain_graph=True
    )
    monkeypatch.setenv("FQ_CPU_CROSS_WIRE_DIAGONAL_FUSION", "1")
    actual = circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(actual.real.sum(), (inputs, angles))

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)
    assert circuit._last_statevector_runtime["statevector_apply_count"] == 2


def test_cpu_cz_graph_circuit_preserves_state_and_parameter_autograd(monkeypatch):
    generator = torch.Generator().manual_seed(1769)
    inputs = torch.randn(
        (2, 64), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    angles = torch.linspace(-0.3, 0.4, 6, dtype=torch.float64, requires_grad=True)
    circuit = Circuit(6, dtype=torch.complex128, inputs=inputs)
    for left in range(6):
        for right in range(left + 1, 6):
            circuit.cz(left, right)
    for wire in range(6):
        circuit.ry(wire, theta=angles[wire])

    monkeypatch.setenv("FQ_CPU_CZ_GRAPH_FUSION", "0")
    expected = circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        expected.real.sum(), (inputs, angles), retain_graph=True
    )
    rollback_apply_count = circuit._last_statevector_runtime["statevector_apply_count"]
    monkeypatch.setenv("FQ_CPU_CZ_GRAPH_FUSION", "1")
    actual = circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(actual.real.sum(), (inputs, angles))

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)
    assert circuit._last_statevector_runtime["statevector_apply_count"] == 3
    assert circuit._last_statevector_runtime["diagonal_fused_regions"] == 1
    assert circuit._last_statevector_runtime["diagonal_elementwise_gates"] == 15
    assert rollback_apply_count > 3
    assert any(
        value.dtype == torch.int8 and value.numel() == 64
        for value in circuit._statevector_fused_matrices.values()
    )


def test_cpu_disjoint_single_wire_fusion_preserves_parameter_autograd(monkeypatch):
    generator = torch.Generator().manual_seed(1771)
    inputs = torch.randn(
        (2, 64), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    angles = torch.linspace(-0.4, 0.5, 12, dtype=torch.float64, requires_grad=True)
    circuit = Circuit(6, dtype=torch.complex128, inputs=inputs)
    for wire in range(6):
        circuit.rx(wire, theta=angles[wire]).ry(wire, theta=angles[wire + 6])

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
    expected = circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        expected.real.sum(), (inputs, angles), retain_graph=True
    )
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    actual = circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(actual.real.sum(), (inputs, angles))

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)
    assert circuit._last_statevector_runtime["statevector_apply_count"] == 2


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_unfused_single_wire_layer_matches_sequential_execution(monkeypatch, dtype):
    generator = torch.Generator().manual_seed(1773)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    inputs = torch.randn((2, 64), dtype=dtype, generator=generator)
    angles = torch.linspace(-0.4, 0.5, 6, dtype=real_dtype)
    circuit = Circuit(6, dtype=dtype, inputs=inputs)
    for wire in range(6):
        circuit.ry(wire, theta=angles[wire])

    monkeypatch.setenv("FQ_CPU_NATIVE_PARAMETERIZED_ONE_QUBIT_LAYER", "0")
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
    expected = circuit.state(refresh=True)
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    actual = circuit.state(refresh=True)

    torch.testing.assert_close(actual, expected)
    assert circuit._last_statevector_runtime["statevector_apply_count"] == 2


def test_cpu_unfused_single_wire_layer_preserves_parameter_autograd(monkeypatch):
    generator = torch.Generator().manual_seed(1775)
    inputs = torch.randn(
        (2, 64), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    angles = torch.linspace(-0.4, 0.5, 6, dtype=torch.float64, requires_grad=True)
    circuit = Circuit(6, dtype=torch.complex128, inputs=inputs)
    for wire in range(6):
        circuit.ry(wire, theta=angles[wire])

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
    expected = circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        expected.real.sum(), (inputs, angles), retain_graph=True
    )
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    actual = circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(actual.real.sum(), (inputs, angles))

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_mixed_single_wire_layer_preserves_parameter_autograd(
    monkeypatch, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(1777)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    inputs = torch.randn((2, 64), dtype=dtype, generator=generator, requires_grad=True)
    angles = torch.linspace(-0.4, 0.5, 3, dtype=real_dtype, requires_grad=True)
    circuit = Circuit(6, dtype=dtype, inputs=inputs)
    circuit.x(0).y(1).rz(2, theta=angles[0]).ry(3, theta=angles[1])
    circuit.x(4).p(5, theta=angles[2])

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
    expected = circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        expected.real.sum(), (inputs, angles), retain_graph=True
    )
    baseline_statistics = dict(circuit._last_statevector_runtime)

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    actual = circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(actual.real.sum(), (inputs, angles))
    fused_statistics = dict(circuit._last_statevector_runtime)

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)
    assert baseline_statistics["statevector_apply_count"] == 6
    assert baseline_statistics["permutation_gates"] == 2
    assert baseline_statistics["fixed_single_qubit_specialized_gates"] == 1
    assert baseline_statistics["diagonal_elementwise_gates"] == 2
    assert fused_statistics["statevector_apply_count"] == 2
    assert fused_statistics["permutation_gates"] == 0
    assert fused_statistics["fixed_single_qubit_specialized_gates"] == 0
    assert fused_statistics["diagonal_elementwise_gates"] == 0


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_mixed_width_layers_preserve_parameter_autograd(
    monkeypatch, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(1781)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    inputs = torch.randn((2, 64), dtype=dtype, generator=generator, requires_grad=True)
    angles = torch.linspace(-0.4, 0.5, 4, dtype=real_dtype, requires_grad=True)
    circuit = Circuit(6, dtype=dtype, inputs=inputs)
    circuit.rxx(0, 1, theta=angles[0]).ry(2, theta=angles[1])
    circuit.crx(3, 4, theta=angles[2]).rz(5, theta=angles[3])

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
    expected = circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        expected.real.sum(), (inputs, angles), retain_graph=True
    )
    baseline_statistics = dict(circuit._last_statevector_runtime)

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    actual = circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(actual.real.sum(), (inputs, angles))
    fused_statistics = dict(circuit._last_statevector_runtime)

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)
    assert baseline_statistics["statevector_apply_count"] == 4
    assert fused_statistics["statevector_apply_count"] == 2
    assert fused_statistics["diagonal_elementwise_gates"] == 0


@pytest.mark.parametrize(
    ("gate", "counter"),
    (("x", "permutation_gates"), ("y", "fixed_single_qubit_specialized_gates")),
)
def test_single_fixed_gate_keeps_its_specialized_cpu_path(
    gate: str, counter: str
) -> None:
    circuit = Circuit(1, dtype=torch.complex128)
    getattr(circuit, gate)(0)

    circuit.state(refresh=True)

    assert circuit._last_statevector_runtime["statevector_apply_count"] == 1
    assert circuit._last_statevector_runtime[counter] == 1


@pytest.mark.parametrize("gate", ("h", "s", "sdg", "y", "z"))
@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_fixed_single_qubit_clifford_kernel_matches_dense_reference(
    gate: str,
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator().manual_seed(914)
    state = torch.randn((1, 64), generator=generator, dtype=dtype)
    reference_circuit = Circuit(6, inputs=state, dtype=dtype)
    getattr(reference_circuit, gate)(3)

    reference = reference_circuit.state(refresh=True)
    actual = product_state._apply_fixed_clifford_gate(state, gate, 3, 6)

    tolerance = 2e-6 if dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)


def _two_disjoint_dense_two_wire_circuit(
    batch: int,
    dtype: torch.dtype,
    *,
    requires_grad: bool = False,
) -> tuple[Circuit, torch.Tensor, torch.Tensor]:
    """Build a batched circuit whose first layer holds two disjoint 2-wire gates."""

    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    generator = torch.Generator().manual_seed(1783)
    inputs = torch.randn(
        (batch, 16),
        dtype=dtype,
        generator=generator,
        requires_grad=requires_grad,
    )
    angles = torch.linspace(-0.4, 0.5, 4, dtype=real_dtype, requires_grad=requires_grad)
    circuit = Circuit(4, dtype=dtype, inputs=inputs)
    circuit.rxx(0, 1, theta=angles[0])
    circuit.ryy(2, 3, theta=angles[1])
    circuit.ry(0, theta=angles[2])
    circuit.rz(3, theta=angles[3])
    return circuit, inputs, angles


def _disjoint_dense_region_shapes(circuit: Circuit) -> tuple[tuple[int, ...], ...]:
    """Return the region widths of every cached disjoint dense step."""

    program = list(circuit._backend_programs.values())[-1]
    return tuple(
        tuple(len(statevector_ops._region_wires(region)) for region in step.regions)
        for step in program
        if isinstance(step, statevector_ops._StatevectorDisjointDenseStep)
    )


def test_batched_plan_groups_two_disjoint_dense_two_wire_regions() -> None:
    instructions = (
        Instruction("rxx", (0, 1), params={"theta": 0.1}),
        Instruction("ryy", (2, 3), params={"theta": 0.2}),
    )

    program = statevector_ops._compile_statevector_program(
        instructions,
        4,
        enable_triton_loop=False,
        enable_cpu_disjoint_single_wire=True,
        max_two_wire_regions=2,
    )

    assert len(program) == 1
    step = program[0]
    assert isinstance(step, statevector_ops._StatevectorDisjointDenseStep)
    assert tuple(
        tuple(statevector_ops._region_wires(region) for region in step.regions)
    ) == ((0, 1), (2, 3))


def test_single_state_plan_keeps_two_dense_two_wire_regions_separate() -> None:
    instructions = (
        Instruction("rxx", (0, 1), params={"theta": 0.1}),
        Instruction("ryy", (2, 3), params={"theta": 0.2}),
    )

    program = statevector_ops._compile_statevector_program(
        instructions,
        4,
        enable_triton_loop=False,
        enable_cpu_disjoint_single_wire=True,
        max_two_wire_regions=1,
    )

    assert [(type(step).__name__, step.instruction.name) for step in program] == [
        ("_StatevectorGateStep", "rxx"),
        ("_StatevectorGateStep", "ryy"),
    ]


@pytest.mark.parametrize("gate", ("cx", "swap"))
def test_batched_plan_keeps_standalone_permutation_gates_as_barriers(gate: str) -> None:
    instructions = (
        Instruction("rxx", (0, 1), params={"theta": 0.1}),
        Instruction(gate, (2, 3)),
        Instruction("ryy", (0, 1), params={"theta": 0.2}),
    )

    program = statevector_ops._compile_statevector_program(
        instructions,
        4,
        enable_triton_loop=False,
        enable_cpu_disjoint_single_wire=True,
        max_two_wire_regions=2,
    )

    assert not any(
        isinstance(step, statevector_ops._StatevectorDisjointDenseStep)
        for step in program
    )
    assert [step.instruction.name for step in program] == ["rxx", gate, "ryy"]


def test_batched_plan_keeps_cx_sequence_compilation() -> None:
    instructions = (
        Instruction("rxx", (0, 2), params={"theta": 0.1}),
        Instruction("ryy", (1, 3), params={"theta": 0.2}),
        *(Instruction("cx", (wire, wire + 4)) for wire in range(4)),
    )

    program = statevector_ops._compile_statevector_program(
        instructions,
        8,
        enable_triton_loop=False,
        enable_cpu_disjoint_single_wire=True,
        max_two_wire_regions=2,
    )

    assert isinstance(program[0], statevector_ops._StatevectorDisjointDenseStep)
    assert program[1] == statevector_ops._StatevectorCXSequenceStep(
        controls=(0, 1, 2, 3),
        targets=(4, 5, 6, 7),
    )


def test_batch_one_execution_plan_keeps_the_single_state_grouping(
    monkeypatch,
) -> None:
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    circuit, _, _ = _two_disjoint_dense_two_wire_circuit(1, torch.complex128)
    circuit.state(refresh=True)

    key = list(circuit._backend_programs)[-1]
    compiled = statevector_ops._compile_statevector_program(
        circuit._instructions,
        circuit.n_wires,
        enable_triton_loop=False,
        enable_cpu_cross_wire_diagonal=True,
        enable_cpu_disjoint_single_wire=True,
        max_two_wire_regions=1,
    )

    assert key[-4:-2] == ("cpu_disjoint_dense_max_two_wire_regions", 1)
    assert key[-2:] == ("cpu_disjoint_dense_max_wires", 4)
    assert circuit._backend_programs[key] == compiled
    assert _disjoint_dense_region_shapes(circuit) == ((2, 1),)

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
    rolled_back_circuit, _, _ = _two_disjoint_dense_two_wire_circuit(
        1, torch.complex128
    )
    rolled_back = rolled_back_circuit.state(refresh=True)
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    fused_circuit, _, _ = _two_disjoint_dense_two_wire_circuit(1, torch.complex128)

    torch.testing.assert_close(fused_circuit.state(refresh=True), rolled_back)


def test_batched_grouping_reduces_applies_only_at_batch_two_or_more(
    monkeypatch,
) -> None:
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    plans = {}
    for batch in (1, 2, 4):
        circuit, _, _ = _two_disjoint_dense_two_wire_circuit(batch, torch.complex64)
        circuit.state(refresh=True)
        plans[batch] = (
            circuit._last_statevector_runtime["statevector_apply_count"],
            _disjoint_dense_region_shapes(circuit),
        )

    assert plans[1] == (3, ((2, 1),))
    assert plans[2] == (2, ((2, 2), (1, 1)))
    assert plans[4] == (2, ((2, 2), (1, 1)))


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_batched_grouped_two_wire_regions_match_sequential_state(
    monkeypatch, dtype: torch.dtype
) -> None:
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
    reference_circuit, _, _ = _two_disjoint_dense_two_wire_circuit(2, dtype)
    expected = reference_circuit.state(refresh=True)

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    fused_circuit, _, _ = _two_disjoint_dense_two_wire_circuit(2, dtype)
    actual = fused_circuit.state(refresh=True)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_batched_grouped_two_wire_regions_preserve_gradients(
    monkeypatch, dtype: torch.dtype
) -> None:
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
    reference_circuit, reference_inputs, reference_angles = (
        _two_disjoint_dense_two_wire_circuit(2, dtype, requires_grad=True)
    )
    expected = reference_circuit.state(refresh=True)
    expected_gradients = torch.autograd.grad(
        expected.real.sum(),
        (reference_inputs, reference_angles),
        retain_graph=True,
    )

    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    fused_circuit, fused_inputs, fused_angles = _two_disjoint_dense_two_wire_circuit(
        2, dtype, requires_grad=True
    )
    actual = fused_circuit.state(refresh=True)
    actual_gradients = torch.autograd.grad(
        actual.real.sum(), (fused_inputs, fused_angles)
    )

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_batched_program_cache_key_distinguishes_batch_dependent_plans(
    monkeypatch,
) -> None:
    monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
    circuit, batch_inputs, _ = _two_disjoint_dense_two_wire_circuit(4, torch.complex128)
    circuit.state(refresh=True)
    batched_plan = _disjoint_dense_region_shapes(circuit)

    # Reusing one circuit at a different batch size must not reuse its plan.
    circuit._inputs = batch_inputs[:1].clone()
    circuit.state(refresh=True)
    single_state_plan = _disjoint_dense_region_shapes(circuit)

    assert batched_plan == ((2, 2), (1, 1))
    assert single_state_plan == ((2, 1),)
    assert len(circuit._backend_programs) == 2
    batched_key, single_state_key = circuit._backend_programs
    assert batched_key[-4:-2] == (
        "cpu_disjoint_dense_max_two_wire_regions",
        2,
    )
    assert single_state_key[-4:-2] == (
        "cpu_disjoint_dense_max_two_wire_regions",
        1,
    )
    assert batched_key[-2:] == ("cpu_disjoint_dense_max_wires", 4)
    assert single_state_key[-2:] == ("cpu_disjoint_dense_max_wires", 4)


def test_batched_two_wire_grouping_rolls_back_with_environment_switch(
    monkeypatch,
) -> None:
    monkeypatch.setenv("FQ_CPU_NATIVE_PARAMETERIZED_ONE_QUBIT_LAYER", "0")
    for batch in (2, 4):
        monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "1")
        fused_circuit, _, _ = _two_disjoint_dense_two_wire_circuit(
            batch, torch.complex64
        )
        fused = fused_circuit.state(refresh=True)
        fused_applies = fused_circuit._last_statevector_runtime[
            "statevector_apply_count"
        ]

        monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", "0")
        rolled_back_circuit, _, _ = _two_disjoint_dense_two_wire_circuit(
            batch, torch.complex64
        )
        rolled_back = rolled_back_circuit.state(refresh=True)
        rolled_back_applies = rolled_back_circuit._last_statevector_runtime[
            "statevector_apply_count"
        ]

        assert fused_applies < rolled_back_applies
        assert rolled_back_applies == 4
        assert _disjoint_dense_region_shapes(rolled_back_circuit) == ()
        torch.testing.assert_close(fused, rolled_back)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_controlled_phase_decomposition_fusion_matches_sequential_execution(
    monkeypatch, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(1789)
    inputs = torch.randn((2, 8), dtype=dtype, generator=generator, requires_grad=True)
    circuit = Circuit(3, dtype=dtype, inputs=inputs)
    half_angle = 0.185
    circuit.rz(0, theta=half_angle)
    circuit.rz(2, theta=half_angle)
    circuit.cx(0, 2)
    circuit.rz(2, theta=-half_angle)
    circuit.cx(0, 2)

    monkeypatch.setenv("FQ_CPU_CONTROLLED_PHASE_DECOMPOSITION_FUSION", "0")
    expected = circuit.state(refresh=True)
    expected_gradient = torch.autograd.grad(
        expected.real.sum(), inputs, retain_graph=True
    )[0]
    baseline_statistics = dict(circuit._last_statevector_runtime)

    monkeypatch.setenv("FQ_CPU_CONTROLLED_PHASE_DECOMPOSITION_FUSION", "1")
    actual = circuit.state(refresh=True)
    actual_gradient = torch.autograd.grad(actual.real.sum(), inputs)[0]
    fused_statistics = circuit._last_statevector_runtime

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert baseline_statistics["statevector_apply_count"] == 4
    assert fused_statistics["statevector_apply_count"] == 1
    assert fused_statistics["diagonal_fused_regions"] == 1
    assert fused_statistics["fused_gate_count"] == 5


def test_cpu_controlled_phase_decomposition_declines_trainable_angles(
    monkeypatch,
) -> None:
    generator = torch.Generator().manual_seed(1793)
    inputs = torch.randn(
        (1, 8), dtype=torch.complex128, generator=generator, requires_grad=True
    )
    angle = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    circuit = Circuit(3, dtype=torch.complex128, inputs=inputs)
    circuit.rz(0, theta=angle / 2)
    circuit.rz(2, theta=angle / 2)
    circuit.cx(0, 2)
    circuit.rz(2, theta=-angle / 2)
    circuit.cx(0, 2)

    monkeypatch.setenv("FQ_CPU_CONTROLLED_PHASE_DECOMPOSITION_FUSION", "1")
    state = circuit.state(refresh=True)
    input_gradient, angle_gradient = torch.autograd.grad(
        state.real.sum(), (inputs, angle)
    )

    assert input_gradient is not None
    assert angle_gradient is not None
    assert circuit._last_statevector_runtime["fused_gate_count"] == 0


def test_cpu_controlled_phase_decomposition_declines_near_match(
    monkeypatch,
) -> None:
    half_angle = 0.185
    circuit = Circuit(2, dtype=torch.complex128)
    circuit.rz(0, theta=half_angle)
    circuit.rz(1, theta=half_angle)
    circuit.cx(0, 1)
    circuit.rz(1, theta=-half_angle + 1e-12)
    circuit.cx(0, 1)

    monkeypatch.setenv("FQ_CPU_CONTROLLED_PHASE_DECOMPOSITION_FUSION", "1")
    circuit.state(refresh=True)

    assert circuit._last_statevector_runtime["fused_gate_count"] == 0


def _product_state_qft_circuit(
    n_wires: int,
    *,
    dtype: torch.dtype,
    prefix_angle: torch.Tensor | None = None,
) -> Circuit:
    circuit = Circuit(n_wires, dtype=dtype)
    if prefix_angle is not None:
        circuit.ry(0, theta=prefix_angle)
    for target in range(n_wires):
        circuit.h(target)
        for distance in range(1, min(3, n_wires - target - 1) + 1):
            control = target + distance
            half_angle = math.pi / (2 ** (distance + 1))
            circuit.rz(control, theta=half_angle)
            circuit.rz(target, theta=half_angle)
            circuit.cx(control, target)
            circuit.rz(target, theta=-half_angle)
            circuit.cx(control, target)
    for left in range(n_wires // 2):
        circuit.swap(left, n_wires - left - 1)
    return circuit


def _product_state_swap_routing_circuit(n_wires: int) -> Circuit:
    circuit = Circuit(n_wires, dtype=torch.complex128)
    for wire in range(0, n_wires - 1, 2):
        circuit.h(wire).cx(wire, wire + 1)
    for layer in range(4):
        for wire in range(1, n_wires - 1, 2):
            circuit.swap(wire, wire + 1)
        for wire in range(n_wires):
            circuit.ry(wire, theta=0.01 * (layer + 1) * (wire + 1))
    return circuit


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_cpu_product_state_execution_matches_dense_statevector(
    monkeypatch, dtype: torch.dtype
) -> None:
    dense_circuit = _product_state_qft_circuit(18, dtype=dtype)
    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_EXECUTION", "0")
    expected = dense_circuit.state(refresh=True)
    assert dense_circuit._initial_state_workspace is None

    product_circuit = _product_state_qft_circuit(18, dtype=dtype)
    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_EXECUTION", "1")
    actual = product_circuit.state(refresh=True)

    torch.testing.assert_close(actual, expected)
    assert product_circuit._initial_state_workspace is None
    assert any(
        key[0] == "cpu_product_state" for key in product_circuit._backend_programs
    )


def test_cpu_product_state_execution_preserves_parameter_autograd(monkeypatch) -> None:
    angle = torch.tensor(0.17, dtype=torch.float64, requires_grad=True)
    dense_circuit = _product_state_qft_circuit(
        18, dtype=torch.complex128, prefix_angle=angle
    )
    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_EXECUTION", "0")
    expected = dense_circuit.state(refresh=True)
    expected_gradient = torch.autograd.grad(
        expected.real.sum(), angle, retain_graph=True
    )[0]

    product_circuit = _product_state_qft_circuit(
        18, dtype=torch.complex128, prefix_angle=angle
    )
    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_EXECUTION", "1")
    actual = product_circuit.state(refresh=True)
    actual_gradient = torch.autograd.grad(actual.real.sum(), angle)[0]

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert product_circuit._initial_state_workspace is None


def test_cpu_product_state_swap_remapping_preserves_independent_components(
    monkeypatch,
) -> None:
    rollback_circuit = _product_state_swap_routing_circuit(18)
    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_SWAP_REMAPPING", "0")
    expected = rollback_circuit.state(refresh=True)
    assert rollback_circuit._initial_state_workspace is None

    remapped_circuit = _product_state_swap_routing_circuit(18)
    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_SWAP_REMAPPING", "1")
    actual = remapped_circuit.state(refresh=True)

    torch.testing.assert_close(actual, expected)
    assert remapped_circuit._initial_state_workspace is None


def test_cpu_product_state_execution_declines_custom_inputs(monkeypatch) -> None:
    generator = torch.Generator().manual_seed(1801)
    inputs = torch.randn((1, 2**18), dtype=torch.complex128, generator=generator)
    circuit = Circuit(18, dtype=torch.complex128, inputs=inputs)
    circuit.h(0).cx(0, 1)

    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_EXECUTION", "1")
    circuit.state(refresh=True)

    assert not any(key[0] == "cpu_product_state" for key in circuit._backend_programs)


def test_cpu_product_state_execution_declines_entanglement_dense_plan(
    monkeypatch,
) -> None:
    circuit = Circuit(18, dtype=torch.complex128)
    for wire in range(circuit.n_wires):
        circuit.h(wire)
    for control in range(circuit.n_wires):
        for target in range(control + 1, circuit.n_wires):
            circuit.cx(control, target)

    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_EXECUTION", "1")
    circuit.state(refresh=True)

    assert circuit._initial_state_workspace is None


def test_owned_zero_state_preserves_an_exposed_initial_state() -> None:
    circuit = Circuit(6, dtype=torch.complex128)
    initial = circuit.initial_state()
    expected_initial = initial.clone()
    for wire in range(circuit.n_qubits):
        circuit.ry(wire, theta=0.03 * (wire + 1))
    circuit.cx(0, 1).cx(2, 3)

    result = circuit.state(refresh=True)

    assert result.data_ptr() != initial.data_ptr()
    assert circuit.initial_state().data_ptr() == initial.data_ptr()
    torch.testing.assert_close(initial, expected_initial, rtol=0, atol=0)


def test_owned_zero_state_has_an_environment_rollback(monkeypatch) -> None:
    circuit = Circuit(6, dtype=torch.complex128)
    circuit.h(0).cx(0, 1)
    monkeypatch.setenv("FQ_CPU_STATEVECTOR_OWNED_ZERO_STATE", "0")

    circuit.state(refresh=True)

    assert circuit._initial_state_workspace is not None


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_batched_disjoint_one_wire_regions_preserve_state_and_gradients(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    monkeypatch.setenv("FQ_CPU_NATIVE_PARAMETERIZED_ONE_QUBIT_LAYER", "0")
    generator = torch.Generator().manual_seed(1784)
    initial = torch.randn((64, 16), dtype=dtype, generator=generator)
    weights = torch.randn((64, 16), dtype=dtype, generator=generator)
    angles = torch.randn((64, 4), dtype=initial.real.dtype, generator=generator)
    results = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("FQ_CPU_DISJOINT_SINGLE_WIRE_FUSION", enabled)
        state = initial.clone().requires_grad_()
        parameters = angles.clone().requires_grad_()
        circuit = Circuit(4, dtype=dtype, inputs=state)
        for wire in range(4):
            circuit.ry(wire, theta=parameters[:, wire])
        value = circuit.state(refresh=True)
        if enabled == "1":
            assert (1, 1, 1, 1) in _disjoint_dense_region_shapes(circuit)
        gradients = torch.autograd.grad(
            (value * weights.conj()).real.sum(), (state, parameters)
        )
        results.append((value, gradients))
    torch.testing.assert_close(*results)


@pytest.mark.parametrize("wires", [(0, 2), (2, 0), (1, 2), (2, 1)])
def test_local_cx_sector_swap_preserves_control_zero(wires: tuple[int, int]) -> None:
    state = torch.arange(16).to(torch.complex128).reshape(2, 8)
    original = state.clone()
    control, target = wires
    indices = torch.arange(8)
    mask = ((indices >> (2 - control)) & 1) << (2 - target)
    peak = statevector_ops._apply_local_controlled_(state, wires, 3)
    assert peak == state.nbytes + state.nbytes // 4
    assert torch.equal(state, original[:, indices ^ mask])
    statevector_ops._apply_local_controlled_(state, wires, 3)
    assert torch.equal(state, original)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("wires", [(4, 1), (3, 4), (2, 0), (1, 4, 0)])
def test_sharded_diagonal_derivatives_match_indexed_kernel(
    rank: int, wires: tuple[int, ...]
) -> None:
    generator = torch.Generator().manual_seed(509)
    state = torch.randn(2, 8, generator=generator, dtype=torch.complex128)
    diagonal = torch.randn(1 << len(wires), generator=generator, dtype=torch.complex128)
    indices = torch.arange(rank, 32, 4)

    def broadcast(x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        return statevector_ops._apply_sharded_diagonal(
            x, d, wires, n_qubits=5, rank_bits=2, rank=rank
        )

    def indexed(x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        return _apply_diagonal_gate_eager(x, d, indices, wires, n_wires=5)[0]

    inputs = (state, diagonal)
    tangents = (torch.ones_like(state), torch.ones_like(diagonal))
    torch.testing.assert_close(
        torch.func.jvp(broadcast, inputs, tangents),
        torch.func.jvp(indexed, inputs, tangents),
    )
    _, actual = torch.func.vjp(broadcast, *inputs)
    _, expected = torch.func.vjp(indexed, *inputs)
    torch.testing.assert_close(actual(state), expected(state))


@pytest.mark.parametrize("rank_basis", [0, 1])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("stride", [1, 4, 16])
@pytest.mark.parametrize("rank_first", [False, True])
def test_pair_update_matches_dense_for_both_wire_orders(
    rank_basis: int, dtype: torch.dtype, stride: int, rank_first: bool
) -> None:
    generator = torch.Generator().manual_seed(408)
    dense = torch.randn(2, 64, generator=generator, dtype=dtype)
    matrix = torch.randn(4, 4, generator=generator, dtype=dtype)
    local = dense[:, rank_basis::2].clone()
    remote = dense[:, 1 - rank_basis :: 2].clone()
    wire = 5 - stride.bit_length()
    wires = (5, wire) if rank_first else (wire, 5)
    expected = _apply_matrix_layout(dense, matrix, wires, 6)
    scratch = statevector_ops._combine_rank_pair_in_place(
        local, remote, matrix, rank_basis=rank_basis, mixed=(stride, rank_first)
    )
    assert scratch == local.nbytes // 2
    torch.testing.assert_close(local, expected[:, rank_basis::2])
    assert torch.equal(remote, dense[:, 1 - rank_basis :: 2])


@pytest.mark.parametrize("rank_basis", [0, 1])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("stride", [1, 4, 16])
@pytest.mark.parametrize("rank_first", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_parity_pair_update_uses_no_numeric_scratch(
    rank_basis: int, dtype: torch.dtype, stride: int, rank_first: bool, packed: bool
) -> None:
    generator = torch.Generator().manual_seed(628)
    dense = torch.randn(2, 64, generator=generator, dtype=dtype)
    matrix = torch.randn(4, 4, generator=generator, dtype=dtype)
    parity = torch.tensor([0, 1, 1, 0])
    matrix[parity[:, None] != parity] = 0
    local = dense[:, rank_basis::2].clone()
    remote = dense[:, 1 - rank_basis :: 2].clone()
    wire = 5 - stride.bit_length()
    wires = (5, wire) if rank_first else (wire, 5)
    expected = _apply_matrix_layout(dense, matrix, wires, 6)
    out = torch.empty_like(local) if packed else local
    sectors = out.view(2, -1, 2, stride)
    scratch = statevector_ops._combine_rank_pair_in_place(
        local,
        remote,
        matrix,
        rank_basis=rank_basis,
        mixed=(stride, rank_first),
        preserves_parity=True,
        destinations=(sectors[:, :, 0], sectors[:, :, 1]) if packed else None,
    )
    assert scratch == 0
    torch.testing.assert_close(out, expected[:, rank_basis::2])
    assert torch.equal(remote, dense[:, 1 - rank_basis :: 2])
    if packed:
        assert torch.equal(local, dense[:, rank_basis::2])


def test_pair_update_rejects_reverse_and_forward_tangents() -> None:
    state = torch.ones((1, 16), dtype=torch.complex64)
    matrix = torch.eye(2, dtype=state.dtype)
    assert statevector_ops._can_update_pair_in_place(state, matrix)
    assert not statevector_ops._can_update_pair_in_place(
        state, matrix.clone().requires_grad_()
    )
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(matrix, torch.ones_like(matrix))
        assert not statevector_ops._can_update_pair_in_place(state, dual)


@pytest.mark.parametrize("wires", [(0, 3), (3, 0), (1, 2), (2, 1)])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_local_controlled_block_matches_dense(
    wires: tuple[int, int], dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(119)
    state = torch.randn(3, 16, dtype=dtype, generator=generator)
    matrix = torch.eye(4, dtype=dtype)
    matrix[2:, 2:] = torch.randn(2, 2, dtype=dtype, generator=generator)
    expected = _apply_matrix_layout(state, matrix, wires, 4)
    inactive = (torch.arange(16) & (1 << (3 - wires[0]))) == 0
    unchanged = state[:, inactive].clone()
    peak = statevector_ops._apply_local_controlled_(
        state, wires, 4, target_matrix=matrix[2:, 2:]
    )
    assert peak == state.nbytes + state.nbytes // 4
    assert torch.equal(state[:, inactive], unchanged)
    torch.testing.assert_close(state, expected)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("wire", (0, 3, 15))
@pytest.mark.parametrize("symmetric", (False, True))
def test_owned_shard_matrix_updates_both_rows_without_scratch(
    dtype, wire, symmetric, monkeypatch
):
    from flagquantum.simulation.kernels.native_cpu import native_cpu_rotation_available

    if not native_cpu_rotation_available():
        pytest.skip("native CPU extension is not built in this source checkout")
    generator = torch.Generator().manual_seed(2500 + wire)
    state = torch.randn((3, 1 << 16), generator=generator, dtype=dtype)
    matrix = (
        torch.tensor([[0.8, -0.6j], [-0.6j, 0.8]], dtype=dtype)
        if symmetric
        else torch.randn((2, 2), generator=generator, dtype=dtype)
    )
    expected = _apply_matrix_layout(state, matrix, (wire,), 16)
    old = state.clone()
    result, scratch = _apply_local_gate_eager(
        state,
        matrix,
        (wire,),
        n_wires=19,
        rank_bits=3,
        chunk_amplitudes=3,
        output=state,
    )
    assert result is state and scratch == state.nbytes
    torch.testing.assert_close(result, expected)
    monkeypatch.setenv("FQ_NATIVE_CPU_ROTATION_FUSION", "0")
    fallback, scratch = _apply_local_gate_eager(
        old,
        matrix,
        (wire,),
        n_wires=19,
        rank_bits=3,
        chunk_amplitudes=1 << 16,
        output=old,
    )
    assert scratch == 2 * old.nbytes
    torch.testing.assert_close(fallback, expected)


@pytest.mark.parametrize(
    "case", ("batched", "conjugate", "transposed", "separate", "dual")
)
def test_shard_matrix_preserves_tensor_fallback(case):
    generator = torch.Generator().manual_seed(2519)
    x = torch.randn((2, 32), generator=generator, dtype=torch.complex128)
    m = torch.randn((2, 2), generator=generator, dtype=x.dtype)
    if case == "batched":
        m = torch.stack((m, m.conj()))
    if case == "conjugate":
        m = m.conj()
    if case == "transposed":
        m = m.T
    expected = _apply_matrix_layout(x, m, (1,), 5)
    with torch.autograd.forward_ad.dual_level():
        if case == "dual":
            tangent = torch.ones_like(m)
            expected_tangent = _apply_matrix_layout(x, tangent, (1,), 5)
            m = torch.autograd.forward_ad.make_dual(m, tangent)
        out = x.clone() if case == "separate" else x
        result, scratch = _apply_local_gate_eager(
            x, m, (1,), n_wires=7, rank_bits=2, chunk_amplitudes=32, output=out
        )
        assert result is out and scratch == 2 * x.nbytes
        torch.testing.assert_close(result, expected)
        if case == "dual":
            torch.testing.assert_close(
                torch.autograd.forward_ad.unpack_dual(result).tangent, expected_tangent
            )
