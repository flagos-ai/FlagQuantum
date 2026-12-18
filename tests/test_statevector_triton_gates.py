import subprocess
import sys
from contextlib import contextmanager
from textwrap import dedent
from weakref import ref

import pytest
import torch

import flagquantum as fq
import flagquantum.simulation.statevector.batching as statevector_batching
import flagquantum.simulation.statevector.cx_sequence_dispatch as cx_sequence_dispatch
import flagquantum.simulation.statevector.local as local_statevector
import flagquantum.simulation.statevector.ry_rz_dispatch as ry_rz_dispatch
import flagquantum.simulation.statevector.single_qubit_matrix_dispatch as single_qubit_matrix_dispatch
import flagquantum.simulation.statevector.two_qubit_matrix_dispatch as two_qubit_matrix_dispatch
from flagquantum.compute.local.pytorch import _CUDA_GRAPH_PAGEABLE_COPY
from flagquantum.errors import ExecutionError
from flagquantum.runtime.execution_plan_contract import local_statevector_execution
from flagquantum.simulation.statevector import _local_plan as statevector_plan
from flagquantum.simulation.statevector.operations import _apply_matrix

pytestmark = [pytest.mark.gpu, pytest.mark.integration, pytest.mark.triton]


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")


def test_public_triton_cuda_run_loads_only_selected_executors() -> None:
    _require_cuda()
    pytest.importorskip("triton")
    source = dedent("""\
        import sys

        import torch

        import flagquantum as fq

        circuit = fq.Circuit(2).h(0).cx(0, 1)
        options = fq.ExecutionOptions(backend="triton", device="cuda:0")
        result = fq.run(fq.plan(circuit, options=options))
        assert result.runtime["simulation_engine"] == "triton_cuda_statevector"
        torch.testing.assert_close(
            result.statevector(),
            torch.tensor(
                [[2**-0.5, 0, 0, 2**-0.5]], dtype=torch.complex64, device="cuda:0"
            ),
        )
        for executor in (
            "jax",
            "stabilizer",
            "statevector.forward_executor",
            "statevector.local_execution",
        ):
            assert f"flagquantum.runtime.executors.{executor}" not in sys.modules
        """)
    result = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr


def _reference_local_2q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    first_bit_position: int,
    second_bit_position: int,
) -> torch.Tensor:
    n_qubits = state.shape[1].bit_length() - 1
    wires = (
        n_qubits - 1 - first_bit_position,
        n_qubits - 1 - second_bit_position,
    )
    rest = tuple(qubit for qubit in range(n_qubits) if qubit not in wires)
    permutation = (0, wires[0] + 1, wires[1] + 1) + tuple(qubit + 1 for qubit in rest)
    inverse = [0] * len(permutation)
    for index, axis in enumerate(permutation):
        inverse[axis] = index
    tensor = state.reshape((state.shape[0],) + (2,) * n_qubits).permute(permutation)
    flat = tensor.reshape(state.shape[0], 4, -1)
    result = torch.matmul(matrix, flat)
    return (
        result.reshape((state.shape[0],) + (2,) * n_qubits)
        .permute(tuple(inverse))
        .reshape_as(state)
    )


def test_generic_local_2q_matches_layout_reference_and_exact_alias() -> None:
    _require_cuda()
    from flagquantum.simulation.kernels.triton.statevector.sharding.local import (
        apply_complex64_local_2q,
    )

    torch.manual_seed(43)
    state = torch.randn(2, 64, dtype=torch.complex64, device="cuda")
    matrix = torch.randn(4, 4, dtype=torch.complex64, device="cuda")
    for first_bit_position, second_bit_position in (
        (0, 1),
        (1, 0),
        (0, 5),
        (5, 0),
        (1, 4),
        (4, 2),
    ):
        expected = _reference_local_2q(
            state,
            matrix,
            first_bit_position,
            second_bit_position,
        )
        actual = apply_complex64_local_2q(
            state,
            matrix,
            first_bit_position=first_bit_position,
            second_bit_position=second_bit_position,
        )
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

        aliased = state.clone()
        returned = apply_complex64_local_2q(
            aliased,
            matrix,
            first_bit_position=first_bit_position,
            second_bit_position=second_bit_position,
            output=aliased,
        )
        assert returned.data_ptr() == aliased.data_ptr()
        torch.testing.assert_close(aliased, expected, atol=2e-6, rtol=2e-6)


def test_generic_local_2q_rejects_unsupported_contracts() -> None:
    _require_cuda()
    from flagquantum.simulation.kernels.triton.statevector.sharding.local import (
        apply_complex64_local_2q,
    )

    state = torch.randn(2, 64, dtype=torch.complex64, device="cuda")
    matrix = torch.randn(4, 4, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="two distinct local bit positions"):
        apply_complex64_local_2q(
            state,
            matrix,
            first_bit_position=2,
            second_bit_position=2,
        )
    with pytest.raises(ValueError, match="4x4 matrix"):
        apply_complex64_local_2q(
            state,
            matrix[:2, :2],
            first_bit_position=1,
            second_bit_position=4,
        )
    noncontiguous_output = torch.empty(
        64, 2, dtype=torch.complex64, device="cuda"
    ).transpose(0, 1)
    with pytest.raises(ValueError, match="contiguous and match"):
        apply_complex64_local_2q(
            state,
            matrix,
            first_bit_position=1,
            second_bit_position=4,
            output=noncontiguous_output,
        )


def test_public_local_2q_runtime_uses_catalog(monkeypatch) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_TRITON_TWO_QUBIT_MATRIX", "1")
    routes: list[str] = []
    load_launcher = two_qubit_matrix_dispatch._load_cataloged_tensor_kernel

    def capture_catalog_route(implementation):
        routes.append(implementation.implementation_id)
        return load_launcher(implementation)

    monkeypatch.setattr(
        two_qubit_matrix_dispatch,
        "_load_cataloged_tensor_kernel",
        capture_catalog_route,
    )
    generator = torch.Generator(device="cuda").manual_seed(47)
    state = torch.randn(
        1,
        1 << 16,
        generator=generator,
        dtype=torch.complex64,
        device="cuda",
    )
    matrix = torch.randn(
        4,
        4,
        generator=generator,
        dtype=torch.complex64,
        device="cuda",
    )
    expected = _reference_local_2q(state, matrix, 15, 0)

    actual = _apply_matrix(state, matrix, (0, 15), 16)

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert routes == ["FQKI-TRITON-SV-009-A"]


def test_public_local_2q_kill_switch_uses_reference(monkeypatch) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_TRITON_TWO_QUBIT_MATRIX", "0")
    state = torch.randn(1, 1 << 16, dtype=torch.complex64, device="cuda")
    matrix = torch.randn(4, 4, dtype=torch.complex64, device="cuda")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("disabled SV-009 route must not execute")

    monkeypatch.setattr(
        two_qubit_matrix_dispatch,
        "_apply_cataloged_two_qubit_matrix",
        fail_if_called,
    )
    expected = _reference_local_2q(state, matrix, 15, 0)

    actual = _apply_matrix(state, matrix, (0, 15), 16)

    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


def test_public_local_2q_gradient_request_preserves_reference(monkeypatch) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_TRITON_TWO_QUBIT_MATRIX", "1")
    state = torch.randn(
        1,
        1 << 16,
        dtype=torch.complex64,
        device="cuda",
        requires_grad=True,
    )
    matrix = torch.randn(
        4,
        4,
        dtype=torch.complex64,
        device="cuda",
        requires_grad=True,
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("gradient requests must stay on the reference path")

    monkeypatch.setattr(
        two_qubit_matrix_dispatch,
        "_apply_cataloged_two_qubit_matrix",
        fail_if_called,
    )
    output = _apply_matrix(state, matrix, (0, 15), 16)
    output.real.sum().backward()

    assert state.grad is not None
    assert matrix.grad is not None


def test_control_one_pack_unpack_matches_index_reference() -> None:
    _require_cuda()
    from flagquantum.simulation.kernels.triton.statevector.sharding.control import (
        pack_complex64_control_one,
        unpack_complex64_control_one,
    )

    torch.manual_seed(29)
    state = torch.randn(2, 64, dtype=torch.complex64, device="cuda")
    output = state.clone()
    bit_position = 3
    compressed_start, compressed_end = 5, 25
    compressed = torch.arange(
        compressed_start, compressed_end, dtype=torch.long, device="cuda"
    )
    low = compressed & ((1 << bit_position) - 1)
    indices = ((compressed - low) << 1) | low | (1 << bit_position)

    packed = pack_complex64_control_one(
        state,
        bit_position=bit_position,
        compressed_start=compressed_start,
        compressed_end=compressed_end,
    )
    torch.testing.assert_close(packed, state[:, indices])

    replacement = 2 * packed
    unpack_complex64_control_one(
        replacement,
        output,
        bit_position=bit_position,
        compressed_start=compressed_start,
    )
    expected = state.clone()
    expected[:, indices] = replacement
    torch.testing.assert_close(output, expected)


def test_local_cx_inplace_matches_index_reference() -> None:
    _require_cuda()
    from flagquantum.simulation.kernels.triton.statevector.sharding.control import (
        apply_complex64_local_cx_inplace,
    )

    state = torch.arange(16, device="cuda").reshape(1, 16).to(torch.complex64)
    expected = state.clone()
    indices = torch.arange(16, device="cuda")
    zero = indices[((indices >> 2) & 1).bool() & ~((indices >> 0) & 1).bool()]
    one = zero | 1
    expected[:, zero], expected[:, one] = state[:, one], state[:, zero]

    actual = state.clone()
    apply_complex64_local_cx_inplace(
        actual, control_bit_position=2, target_bit_position=0
    )

    torch.testing.assert_close(actual, expected)


def test_local_cx_segment_matches_reverse_source_permutation() -> None:
    _require_cuda()
    from flagquantum.simulation.kernels.triton.statevector.sharding.control import (
        _local_cx_segment_positions,
        apply_complex64_local_cx_segment,
    )

    state = torch.arange(16, device="cuda").reshape(1, 16).to(torch.complex64)
    controls = (3, 2)
    targets = (1, 0)
    source = torch.arange(16, device="cuda")
    for control, target in reversed(tuple(zip(controls, targets, strict=True))):
        source ^= ((source >> control) & 1) << target
    expected = state[:, source]

    _local_cx_segment_positions.cache_clear()
    output = torch.empty_like(state)
    actual = apply_complex64_local_cx_segment(
        state,
        control_bit_positions=controls,
        target_bit_positions=targets,
        output=output,
    )

    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual, expected)
    apply_complex64_local_cx_segment(
        state,
        control_bit_positions=controls,
        target_bit_positions=targets,
        output=output,
    )
    assert _local_cx_segment_positions.cache_info().hits == 1


def test_constant_ry_rz_triton_path_with_cx_matches_cpu(monkeypatch) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_TRITON_RY_RZ_PAIR", "1")
    catalog_routes = []
    require_cataloged_kernel = ry_rz_dispatch._require_ry_rz_pair_kernel

    def capture_catalog_route(*, device_type, dtype):
        implementation = require_cataloged_kernel(
            device_type=device_type,
            dtype=dtype,
        )
        catalog_routes.append(implementation.implementation_id)
        return implementation

    monkeypatch.setattr(
        ry_rz_dispatch,
        "_require_ry_rz_pair_kernel",
        capture_catalog_route,
    )
    cpu = fq.Circuit(5, device="cpu", dtype=torch.complex64)
    cuda = fq.Circuit(5, device="cuda", dtype=torch.complex64)
    for circuit in (cpu, cuda):
        for wire in range(5):
            circuit.ry(wire, -0.2 + wire * 0.03).rz(wire, 0.1 - wire * 0.02)
        for wire in range(4):
            circuit.cx(wire, wire + 1)

    expected = cpu.state()
    actual = cuda.state().cpu()

    assert torch.allclose(actual, expected, atol=3e-6, rtol=3e-6)
    assert cuda._last_statevector_runtime["triton_ry_rz_pair_executed"] == 5
    assert len(cuda._statevector_constant_parameters) == 10
    cached_pointers = {
        key: value.data_ptr()
        for key, value in cuda._statevector_constant_parameters.items()
    }
    cuda.state(refresh=True)
    assert {
        key: value.data_ptr()
        for key, value in cuda._statevector_constant_parameters.items()
    } == cached_pointers
    assert catalog_routes == ["FQKI-TRITON-SV-004-A"] * 10


def test_generic_constant_single_qubit_regions_preserve_input_gradient(
    monkeypatch,
) -> None:
    _require_cuda()
    catalog_routes = []
    require_cataloged_kernel = (
        single_qubit_matrix_dispatch._require_single_qubit_matrix_kernel
    )

    def capture_catalog_route(*, device_type, dtype):
        implementation = require_cataloged_kernel(
            device_type=device_type,
            dtype=dtype,
        )
        catalog_routes.append(implementation.implementation_id)
        return implementation

    monkeypatch.setattr(
        single_qubit_matrix_dispatch,
        "_require_single_qubit_matrix_kernel",
        capture_catalog_route,
    )
    torch.manual_seed(7)
    cpu_input = torch.randn(1, 16, dtype=torch.complex64, requires_grad=True)
    cuda_input = cpu_input.detach().cuda().requires_grad_(True)
    cpu = fq.Circuit(4, device="cpu", dtype=torch.complex64, inputs=cpu_input)
    cuda = fq.Circuit(4, device="cuda", dtype=torch.complex64, inputs=cuda_input)
    for circuit in (cpu, cuda):
        circuit.h(0).x(2).rx(0, 0.31).ry(2, -0.27)
        circuit.t(0).s(2).rz(2, 0.14)

    cpu_state = cpu.state()
    cuda_state = cuda.state()
    cpu_loss = cpu_state.real.square().sum()
    cuda_loss = cuda_state.real.square().sum()
    cpu_loss.backward()
    cuda_loss.backward()

    assert torch.allclose(cuda_state.cpu(), cpu_state, atol=3e-6, rtol=3e-6)
    assert torch.allclose(cuda_input.grad.cpu(), cpu_input.grad, atol=3e-6, rtol=3e-6)
    assert cuda._last_statevector_runtime["triton_single_qubit_matrix_regions"] == 2
    assert (
        cuda._last_statevector_runtime["dependency_reordered_single_qubit_regions"] == 2
    )
    assert catalog_routes == ["FQKI-TRITON-SV-001-B"] * 2


def test_cx_sequence_catalog_path_matches_cpu_forward_and_backward(monkeypatch) -> None:
    _require_cuda()
    catalog_routes = []
    require_cataloged_kernel = cx_sequence_dispatch._require_cx_sequence_kernel

    def capture_catalog_route(*, device_type, dtype):
        implementation = require_cataloged_kernel(
            device_type=device_type,
            dtype=dtype,
        )
        catalog_routes.append(implementation.implementation_id)
        return implementation

    monkeypatch.setattr(
        cx_sequence_dispatch,
        "_require_cx_sequence_kernel",
        capture_catalog_route,
    )
    torch.manual_seed(41)
    cpu_input = torch.randn(2, 16, dtype=torch.complex64, requires_grad=True)
    cuda_input = cpu_input.detach().cuda().requires_grad_(True)
    cpu = fq.Circuit(4, device="cpu", dtype=torch.complex64, inputs=cpu_input)
    cuda = fq.Circuit(4, device="cuda", dtype=torch.complex64, inputs=cuda_input)
    for circuit in (cpu, cuda):
        circuit.cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 0)

    cpu_state = cpu.state()
    cuda_state = cuda.state()
    weights = torch.arange(1, 17, dtype=torch.float32)
    cpu_loss = (cpu_state.real * weights).sum()
    cuda_loss = (cuda_state.real * weights.cuda()).sum()
    cpu_loss.backward()
    cuda_loss.backward()

    torch.testing.assert_close(cuda_state.cpu(), cpu_state)
    torch.testing.assert_close(cuda_input.grad.cpu(), cpu_input.grad)
    assert cuda._last_statevector_runtime["triton_cx_sequence_regions"] == 1
    assert catalog_routes == ["FQKI-TRITON-SV-003-B"]


def test_parameterized_ry_rz_uses_differentiable_fusion(monkeypatch) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_TRITON_PARAMETERIZED_SINGLE_QUBIT_MATRIX", "1")
    catalog_routes = []
    require_cataloged_kernel = (
        single_qubit_matrix_dispatch._require_single_qubit_matrix_kernel
    )

    def capture_catalog_route(*, device_type, dtype):
        implementation = require_cataloged_kernel(
            device_type=device_type,
            dtype=dtype,
        )
        catalog_routes.append(implementation.implementation_id)
        return implementation

    monkeypatch.setattr(
        single_qubit_matrix_dispatch,
        "_require_single_qubit_matrix_kernel",
        capture_catalog_route,
    )
    cpu_angle = torch.tensor(0.23, requires_grad=True)
    cuda_angle = cpu_angle.detach().cuda().requires_grad_(True)
    cpu = fq.Circuit(3, device="cpu", dtype=torch.complex64)
    cuda = fq.Circuit(3, device="cuda", dtype=torch.complex64)
    cpu.ry(0, cpu_angle).rz(0, -0.4 * cpu_angle).cx(0, 1).cx(1, 2)
    cuda.ry(0, cuda_angle).rz(0, -0.4 * cuda_angle).cx(0, 1).cx(1, 2)
    cpu_loss = cpu.state().real.square().sum()
    cuda_loss = cuda.state().real.square().sum()

    cpu_loss.backward()
    cuda_loss.backward()

    assert torch.allclose(cuda_loss.cpu(), cpu_loss, atol=3e-6, rtol=3e-6)
    assert torch.allclose(cuda_angle.grad.cpu(), cpu_angle.grad, atol=3e-6, rtol=3e-6)
    assert cuda._last_statevector_runtime["triton_ry_rz_pair_executed"] == 0
    assert cuda._last_statevector_runtime["triton_single_qubit_matrix_regions"] == 1
    assert cuda._last_statevector_runtime["triton_cx_sequence_regions"] == 1
    assert not cuda._statevector_constant_parameters
    assert catalog_routes == ["FQKI-TRITON-SV-001-B"]


def test_interleaved_parameterized_regions_match_all_gradients(monkeypatch) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_TRITON_PARAMETERIZED_SINGLE_QUBIT_MATRIX", "1")
    torch.manual_seed(19)
    cpu_input = torch.randn(1, 16, dtype=torch.complex64, requires_grad=True)
    cuda_input = cpu_input.detach().cuda().requires_grad_(True)
    cpu_parameters = [
        torch.tensor(value, requires_grad=True)
        for value in (0.13, -0.29, 0.41, 0.07, -0.17, 0.23)
    ]
    cuda_parameters = [
        parameter.detach().cuda().requires_grad_(True) for parameter in cpu_parameters
    ]

    def build(inputs, parameters, device):
        circuit = fq.Circuit(4, device=device, dtype=torch.complex64, inputs=inputs)
        circuit.rx(0, parameters[0]).rx(2, parameters[3])
        circuit.ry(0, parameters[1]).ry(2, parameters[4])
        circuit.rz(0, parameters[2]).rz(2, parameters[5])
        return circuit

    cpu = build(cpu_input, cpu_parameters, "cpu")
    cuda = build(cuda_input, cuda_parameters, "cuda")
    weights = torch.randn(1, 16, dtype=torch.complex64)
    cpu_loss = (cpu.state() * weights).real.sum()
    cuda_loss = (cuda.state() * weights.cuda()).real.sum()
    cpu_loss.backward()
    cuda_loss.backward()

    assert torch.allclose(cuda_loss.cpu(), cpu_loss, atol=3e-6, rtol=3e-6)
    assert torch.allclose(cuda_input.grad.cpu(), cpu_input.grad, atol=3e-6, rtol=3e-6)
    for cuda_parameter, cpu_parameter in zip(
        cuda_parameters, cpu_parameters, strict=True
    ):
        assert torch.allclose(
            cuda_parameter.grad.cpu(), cpu_parameter.grad, atol=3e-6, rtol=3e-6
        )
    assert cuda._last_statevector_runtime["triton_single_qubit_matrix_regions"] == 2
    assert cuda._last_statevector_runtime["batched_rx_ry_rz_regions"] == 2
    assert (
        cuda._last_statevector_runtime["dependency_reordered_single_qubit_regions"] == 2
    )


@pytest.mark.parametrize("use_triton", [True, False])
def test_static_plan_prepares_only_consumed_rotation_batches(
    monkeypatch: pytest.MonkeyPatch, use_triton: bool
) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_TRITON_SINGLE_QUBIT_MATRIX", str(int(use_triton)))
    monkeypatch.setenv("FQ_TRITON_RY_RZ_PAIR", "0")
    cpu_angle = torch.tensor(0.37, requires_grad=True)
    cuda_angle = cpu_angle.detach().cuda().requires_grad_(True)

    def make_plan(device: str, angle: torch.Tensor) -> fq.ExecutionPlan:
        circuit = fq.Circuit(2, device=device, dtype=torch.complex64)
        circuit.ry(0, 0.21).rz(0, 0.14).cx(0, 1)
        circuit.ry(1, angle).rz(1, -0.28)
        return fq.plan(circuit)

    cpu_state = fq.run(make_plan("cpu", cpu_angle)).statevector()
    (cpu_grad,) = torch.autograd.grad(cpu_state[0, 0].abs().square(), cpu_angle)

    rotation_region_angles = statevector_batching._rotation_region_angles
    prepared_wires: list[tuple[int, ...]] = []

    def capture(workspace, steps, state, parameter_bindings):
        prepared_wires.extend(step.wires for step in steps)
        return rotation_region_angles(workspace, steps, state, parameter_bindings)

    monkeypatch.setattr(statevector_batching, "_rotation_region_angles", capture)
    plan = make_plan("cuda", cuda_angle)
    for _ in range(2):
        prepared_wires.clear()
        state = fq.run(plan).statevector()
        (gradient,) = torch.autograd.grad(state[0, 0].abs().square(), cuda_angle)
        expected_wires = [(1,)] if use_triton else [(0,), (1,)]
        assert sorted(prepared_wires) == expected_wires
        torch.testing.assert_close(state.cpu(), cpu_state, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(gradient.cpu(), cpu_grad, atol=3e-6, rtol=3e-6)


def test_cuda_graph_plan_reuses_capture_and_owns_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_TRITON_SINGLE_QUBIT_MATRIX", "1")
    monkeypatch.setenv("FQ_TRITON_RY_RZ_PAIR", "0")
    monkeypatch.setenv("FQ_CUDA_STATEVECTOR_GRAPH", "0")
    circuit = fq.Circuit(4, device="cuda", dtype=torch.complex64)
    circuit.ry(0, 0.31).rz(0, 0.21).ry(2, -0.24).rz(2, 0.38)
    circuit.cx(0, 1).cx(2, 3)
    circuit.u3(0, -0.42, 0.17, 0.28).rz(0, 0.18).ry(2, 0.37).rz(2, -0.29)

    with torch.inference_mode():
        reference = fq.run(fq.plan(circuit)).statevector()

    captures = []
    capture = statevector_plan._capture_statevector_graph

    def counted_capture(workspace, steps, cuda):
        prepared = capture(workspace, steps, cuda)
        captures.append(torch.cuda.current_stream().cuda_stream)
        return prepared

    monkeypatch.setattr(statevector_plan, "_capture_statevector_graph", counted_capture)
    monkeypatch.setenv("FQ_CUDA_STATEVECTOR_GRAPH", "1")
    plan = fq.plan(circuit)
    with torch.inference_mode():
        first = fq.run(plan).statevector()
        assert not captures
        snapshot = fq.run(plan).statevector()
        assert len(captures) == 1
        torch.testing.assert_close(snapshot, reference, atol=0, rtol=0)
        snapshot.fill_(3)
        with monkeypatch.context() as warm:

            def unexpected_key(*args, **kwargs):
                pytest.fail("a sealed graph hit must avoid fingerprinting operands")

            warm.setattr(statevector_plan, "statevector_cache_key", unexpected_key)
            replay = fq.run(plan).statevector()
        assert len(captures) == 1
        torch.testing.assert_close(replay, reference, atol=0, rtol=0)
        torch.testing.assert_close(first, reference, atol=0, rtol=0)
        assert snapshot.data_ptr() != replay.data_ptr()
        assert torch.all(snapshot == 3)

        original_stream = torch.cuda.current_stream()
        new_stream = torch.cuda.Stream()
        new_stream.wait_stream(original_stream)
        with torch.cuda.stream(new_stream):
            fq.run(plan)
            assert len(captures) == 1
            other_stream_result = fq.run(plan).statevector()
            torch.testing.assert_close(other_stream_result, reference, atol=0, rtol=0)
        assert captures == [original_stream.cuda_stream, new_stream.cuda_stream]
        monkeypatch.setenv("FQ_TRITON_SINGLE_QUBIT_MATRIX", "0")
        with torch.cuda.stream(new_stream):
            torch.testing.assert_close(
                fq.run(plan).statevector(), reference, atol=3e-6, rtol=3e-6
            )
        monkeypatch.setenv("FQ_TRITON_SINGLE_QUBIT_MATRIX", "1")
        with torch.cuda.stream(new_stream):
            fq.run(plan)
        assert captures[-1] == new_stream.cuda_stream
        assert len(captures) == 3
        monkeypatch.setenv("FQ_CUDA_STATEVECTOR_GRAPH", "0")
        torch.testing.assert_close(
            fq.run(plan).statevector(), reference, atol=0, rtol=0
        )
        assert len(captures) == 3


def test_cuda_graph_opt_in_preserves_trainable_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_CUDA_STATEVECTOR_GRAPH", "1")
    theta = torch.tensor(0.31, device="cuda", requires_grad=True)
    circuit = fq.Circuit(2, device="cuda", dtype=torch.complex64)
    circuit.ry(0, theta).rz(0, 0.23).cx(0, 1).ry(1, 0.7).rz(1, -0.23)
    plan = fq.plan(circuit)

    def unexpected_capture(*args):
        pytest.fail("a plan with a tensor parameter must use eager execution")

    monkeypatch.setattr(
        statevector_plan, "_capture_statevector_graph", unexpected_capture
    )
    for _ in range(2):
        state = fq.run(plan).statevector()
        (gradient,) = torch.autograd.grad(state[0, 0].abs().square(), theta)
        expected = -0.5 * theta.sin() * torch.cos(torch.tensor(0.35)).square()
        torch.testing.assert_close(gradient, expected, atol=3e-6, rtol=3e-6)
    with torch.inference_mode():
        torch.testing.assert_close(
            fq.run(plan).statevector(), fq.run(plan).statevector(), atol=0, rtol=0
        )


def test_sealed_cuda_graph_plan_owns_constant_operands_after_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_cuda()
    monkeypatch.setenv("FQ_CUDA_STATEVECTOR_GRAPH", "1")
    monkeypatch.setenv("FQ_TRITON_SINGLE_QUBIT_MATRIX", "1")
    monkeypatch.setenv("FQ_TRITON_RY_RZ_PAIR", "0")
    circuit = fq.Circuit(4, device="cuda", dtype=torch.complex64)
    circuit.ry(0, 0.31).rz(0, 0.23).ry(2, -0.42).rz(2, 0.29)
    circuit.cx(0, 1).cx(2, 3)
    circuit.ry(0, 0.47).rz(0, 0.14).ry(2, 0.37).rz(2, -0.29)
    plan = fq.plan(circuit, options=fq.ExecutionOptions(method="statevector"))
    restored = fq.ExecutionPlan.from_json(plan.to_json())

    with torch.inference_mode():
        reference = fq.run(plan).statevector()
        fq.run(plan)
        for active in (plan, restored):
            rotation = next(
                gate
                for layer in active.layers
                for gate in layer.instructions
                if "theta" in gate.params
            )
            assert isinstance(rotation.params, dict)
            rotation.params["theta"] = 1.43
            payload = active.to_dict()
            payload["program"]["instructions"][0]["params"]["theta"] = -0.9
            attached = local_statevector_execution(active)
            assert attached is not None
            if active is restored:
                assert attached.cache.entry is None
            for _ in range(2):
                torch.testing.assert_close(
                    fq.run(active).statevector(), reference, atol=0, rtol=0
                )
            assert attached.cache.entry is not None
            assert attached.cache.entry.graph is not None


def _constant_cuda_graph_plan(monkeypatch: pytest.MonkeyPatch) -> fq.ExecutionPlan:
    _require_cuda()
    monkeypatch.setenv("FQ_CUDA_STATEVECTOR_GRAPH", "1")
    monkeypatch.setenv("FQ_TRITON_SINGLE_QUBIT_MATRIX", "1")
    monkeypatch.setenv("FQ_TRITON_RY_RZ_PAIR", "0")
    circuit = fq.Circuit(4, device="cuda", dtype=torch.complex64)
    circuit.ry(0, 0.31).rz(0, 0.21).ry(2, -0.24).rz(2, 0.38)
    circuit.cx(0, 1).cx(2, 3)
    circuit.ry(0, -0.42).rz(0, 0.18).ry(2, 0.37).rz(2, -0.29)
    return fq.plan(circuit, options=fq.ExecutionOptions(method="statevector"))


def test_cuda_graph_pageable_copy_reuses_eager_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _constant_cuda_graph_plan(monkeypatch)
    execute = local_statevector._execute_statevector_program
    attempts = 0

    def pageable_once(workspace, steps, state, bindings, *, owns_input=False):
        nonlocal attempts
        if torch.cuda.is_current_stream_capturing():
            attempts += 1
            if attempts == 1:
                state.zero_()
                torch.tensor((1,), dtype=torch.int64, device=state.device)
        return execute(workspace, steps, state, bindings, owns_input=owns_input)

    monkeypatch.setattr(
        local_statevector, "_execute_statevector_program", pageable_once
    )
    attached = local_statevector_execution(plan)
    assert attached is not None
    with torch.inference_mode():
        reference = fq.run(plan).statevector()
        assert attempts == 0
        assert attached.cache.entry is not None
        warmed_program = next(iter(attached.cache.entry.programs.values()))
        for _ in range(3):
            torch.testing.assert_close(
                fq.run(plan).statevector(), reference, atol=0, rtol=0
            )
        assert attempts == 1
        assert attached.cache.entry is not None
        assert attached.cache.entry.graph_capture_failed
        assert next(iter(attached.cache.entry.programs.values())) is warmed_program

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fq.run(plan)
            torch.testing.assert_close(
                fq.run(plan).statevector(), reference, atol=0, rtol=0
            )
        assert attempts == 2
        assert attached.cache.entry is not None
        assert attached.cache.entry.graph is not None


@pytest.mark.parametrize("cleanup_fails", (False, True))
def test_cuda_graph_propagates_original_unrecoverable_error(
    monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool
) -> None:
    plan = _constant_cuda_graph_plan(monkeypatch)
    execute = local_statevector._execute_statevector_program
    failure = RuntimeError(
        _CUDA_GRAPH_PAGEABLE_COPY
        if cleanup_fails
        else "unexpected CUDA execution error"
    )
    cleanup_error = RuntimeError("graph finalization failed")
    eager_calls = 0

    def fail_capture(workspace, steps, state, bindings, *, owns_input=False):
        nonlocal eager_calls
        if torch.cuda.is_current_stream_capturing():
            state.zero_()
            raise failure
        eager_calls += 1
        return execute(workspace, steps, state, bindings, owns_input=owns_input)

    monkeypatch.setattr(local_statevector, "_execute_statevector_program", fail_capture)
    if cleanup_fails:
        original_graph = torch.cuda.graph

        @contextmanager
        def fail_on_exit(*args, **kwargs):
            with original_graph(*args, **kwargs):
                yield
            raise cleanup_error

        monkeypatch.setattr(torch.cuda, "graph", fail_on_exit)

    with torch.inference_mode():
        caller = torch.cuda.current_stream()
        fq.run(plan)
        with pytest.raises(ExecutionError) as caught:
            fq.run(plan)
        assert caught.value.__cause__ is failure
        assert failure.__cause__ is (cleanup_error if cleanup_fails else None)
        assert torch.cuda.current_stream() == caller
        assert eager_calls == 1


def test_cuda_graph_eviction_keeps_results_across_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _constant_cuda_graph_plan(monkeypatch)
    attached = local_statevector_execution(plan)
    assert attached is not None
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    retained = []
    retired = []
    with torch.inference_mode():
        for index in range(6):
            with torch.cuda.stream(streams[index % 2]):
                retained.append(fq.run(plan).statevector())
                assert attached.cache.entry is not None
                assert attached.cache.entry.graph is None
                if retired:
                    assert retired[-1]() is None
                retained.append(fq.run(plan).statevector())
                assert attached.cache.entry is not None
                assert attached.cache.entry.graph is not None
                retired.append(ref(attached.cache.entry.graph))
                retained.append(fq.run(plan).statevector())

        del plan, attached
        assert all(graph() is None for graph in retired)
        torch.cuda.synchronize()
        assert len({state.data_ptr() for state in retained}) == len(retained)
        for state in retained[1:]:
            torch.testing.assert_close(state, retained[0], atol=0, rtol=0)
        retained[0].fill_(3)
        for state in retained[2:]:
            torch.testing.assert_close(state, retained[1], atol=0, rtol=0)
