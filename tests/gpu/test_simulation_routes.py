"""Real hardware route conformance; explicit lane selection fails closed.

FQ_SIMULATION_ROUTE=torch:cuda|jax:cuda|torch:flagos|triton:cuda|triton:flagos selects
one required route. FQ_SIMULATION_DEVICE may select an indexed device.
These tests never substitute an executor or copy execution to CPU.
"""

import os

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError
from flagquantum.runtime.execution_plan_contract import ExecutionPlanContractError

pytestmark = [pytest.mark.gpu, pytest.mark.integration]
ROUTES = [
    ("torch", "cuda"),
    ("jax", "cuda"),
    ("torch", "flagos"),
    ("triton", "cuda"),
    ("triton", "flagos"),
]


@pytest.fixture(params=ROUTES, ids=lambda r: ":".join(r))
def route(request):
    backend, family = request.param
    required = os.environ.get("FQ_SIMULATION_ROUTE")
    if required and required not in {":".join(r) for r in ROUTES}:
        pytest.fail(f"Invalid FQ_SIMULATION_ROUTE: {required}")
    if required and required != f"{backend}:{family}":
        pytest.skip("another dedicated hardware lane")
    device = os.environ.get("FQ_SIMULATION_DEVICE", family)
    if device.split(":", 1)[0] != family:
        pytest.fail("FQ_SIMULATION_DEVICE must match the selected route")
    try:
        from flagquantum.compute.local import resolve_platform_device

        physical_device = resolve_platform_device(device)
        if physical_device.type == "cpu":
            pytest.fail("accelerator route resolved to CPU")
        if physical_device.index is None:
            physical_device = torch.empty(0, device=physical_device).device
        if ":" in device:
            assert physical_device.index == int(device.split(":", 1)[1])
        fq.plan(
            fq.Circuit(1), options=fq.ExecutionOptions(backend=backend, device=device)
        )
    except (
        CapabilityError,
        RuntimeError,
        ImportError,
        ExecutionPlanContractError,
    ) as error:
        if required:
            pytest.fail(f"Required hardware route is unavailable: {error}")
        pytest.skip(str(error))
    return backend, device, physical_device


def test_bell_state_and_replay(route):
    backend, device, physical_device = route
    options = fq.ExecutionOptions(backend=backend, device=device)
    first = fq.run(fq.Circuit(3).h(2).cx(2, 0), options=options)
    restored = fq.ExecutionPlan.from_dict(first.plan.to_dict())
    second = fq.run(restored)
    expected = torch.tensor([[1, 0, 0, 0, 0, 1, 0, 0]], dtype=torch.complex64) / 2**0.5
    for result in (first, second):
        state = result.statevector()
        assert state.device == physical_device
        torch.testing.assert_close(state.cpu(), expected, atol=2e-5, rtol=2e-5)
    if backend == "jax":
        assert first.runtime["simulation_engine"] == "jax_statevector"
        assert first.runtime["jax_platform"] == "gpu"
    if backend == "triton" and device.split(":", 1)[0] == "cuda":
        assert first.runtime["simulation_engine"] == "triton_cuda_statevector"
        assert first.runtime["compiler_target"] == "cuda"
    if backend == "triton" and device.split(":", 1)[0] == "flagos":
        assert first.runtime["simulation_engine"] == "triton_tle_statevector"
        from flagquantum.simulation.kernels.flagtree import require_flagos_tle

        assert require_flagos_tle(device)
        from flagquantum.simulation.kernels.provenance import triton_compiler_provenance

        assert triton_compiler_provenance()[0] == "flagtree"


@pytest.mark.parametrize("rz_qubit,control,target", [(4, 4, 0), (4, 0, 4)])
def test_statevector_gate_fusion(route, monkeypatch, rz_qubit, control, target):
    backend, device, physical_device = route
    if backend != "triton":
        pytest.skip("requires the Triton fusion path")

    from flagquantum.simulation.statevector.triton import program as triton_program
    from flagquantum.simulation.statevector.triton import schedule as triton_schedule

    launches = []
    launch = triton_program._launch_rz_cx_ry_cx

    def record_launch(state, rz, ry, phase_qubit, control_qubit, target_qubit):
        launches.append((phase_qubit, control_qubit, target_qubit))
        return launch(state, rz, ry, phase_qubit, control_qubit, target_qubit)

    monkeypatch.setattr(triton_program, "_launch_rz_cx_ry_cx", record_launch)
    monkeypatch.setattr(triton_schedule, "_MIN_CUDA_QUBITS_FOR_MATRIX_FUSION", 5)
    circuit = (
        fq.Circuit(5, dtype=torch.complex64)
        .h(control)
        .h(target)
        .rx(rz_qubit, 0.27)
        .rz(rz_qubit, 0.31)
        .cx(control, target)
        .ry(target, 0.72)
        .cx(control, target)
    )
    with torch.no_grad():
        expected = fq.run(circuit, options=fq.ExecutionOptions(device="cpu"))
        actual = fq.run(
            circuit, options=fq.ExecutionOptions(backend=backend, device=device)
        )
    assert launches == [(rz_qubit, control, target)]
    assert actual.statevector().device == physical_device
    torch.testing.assert_close(
        actual.statevector().cpu(), expected.statevector(), atol=2e-5, rtol=2e-5
    )


def test_training_and_optimizer_update(route):
    backend, device, physical_device = route
    angle = torch.nn.Parameter(torch.tensor(0.7))
    circuit = fq.Circuit(3).ry(2, fq.Parameter("theta")).cx(2, 0).rz(0, 0.41)
    options = fq.ExecutionOptions(
        backend=backend, device=device, require_gradients=True
    )
    first = fq.run(circuit, options=options, inputs={"theta": angle})
    assert first.statevector().device == physical_device
    plan = fq.ExecutionPlan.from_dict(first.plan.to_dict())
    optimizer = torch.optim.SGD([angle], lr=0.2)
    initial = first.statevector()[0, 5].abs().square()
    initial.backward()
    torch.testing.assert_close(
        angle.grad, angle.detach().sin() / 2, atol=2e-5, rtol=2e-5
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss = fq.run(plan, inputs={"theta": angle}).statevector()[0, 5].abs().square()
    assert loss.detach().cpu() < initial.detach().cpu()
    loss.backward()
    torch.testing.assert_close(
        angle.grad, angle.detach().sin() / 2, atol=2e-5, rtol=2e-5
    )


def test_triton_cuda_fuses_same_qubit_matrices_with_gradients(
    route: tuple[str, str, torch.device], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, device, physical_device = route
    if backend != "triton" or physical_device.type != "cuda":
        pytest.skip("requires native CUDA Triton")

    from flagquantum.simulation.statevector.triton import program as triton_program
    from flagquantum.simulation.statevector.triton import schedule as triton_schedule

    monkeypatch.setattr(triton_schedule, "_MIN_CUDA_QUBITS_FOR_MATRIX_FUSION", 6)
    launched_qubits = []
    launch = triton_program._launch

    def record_launch(
        state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
    ) -> torch.Tensor:
        launched_qubits.append(qubits)
        return launch(state, matrix, qubits)

    monkeypatch.setattr(triton_program, "_launch", record_launch)
    circuit = (
        fq.Circuit(6, dtype=torch.complex64)
        .rx(5, fq.Parameter("alpha"))
        .h(1)
        .rz(5, 0.43)
        .ry(5, fq.Parameter("beta"))
        .cx(5, 0)
        .h(0)
    )
    results = []
    for options in (
        fq.ExecutionOptions(backend=backend, device=device, require_gradients=True),
        fq.ExecutionOptions(device="cpu", require_gradients=True),
    ):
        alpha = torch.tensor(0.41, requires_grad=True)
        beta = torch.tensor(0.73, requires_grad=True)
        result = fq.run(circuit, options=options, inputs={"alpha": alpha, "beta": beta})
        state = result.statevector()
        if options.backend == backend:
            assert launched_qubits == [(5,), (1,), (5, 0), (0,)]
            assert state.device == physical_device
        loss = state[0, 0].abs().square()
        gradients = torch.autograd.grad(loss, (alpha, beta))
        results.append((state.detach().cpu(), torch.stack(gradients).cpu()))
    torch.testing.assert_close(results[0], results[1], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "qubits,expected_pairs",
    [
        ((7, 8), []),
        ((8, 0), [(0, 8)]),
        ((8, 4, 0), [(0, 4)]),
    ],
    ids=["low-bits", "separated-bits", "prioritize-high-bits"],
)
def test_triton_cuda_fuses_local_amplitude_groups(
    route: tuple[str, str, torch.device],
    monkeypatch: pytest.MonkeyPatch,
    qubits: tuple[int, ...],
    expected_pairs: list[tuple[int, int]],
) -> None:
    backend, device, physical_device = route
    if backend != "triton" or physical_device.type != "cuda":
        pytest.skip("requires native CUDA Triton")

    from flagquantum.simulation.statevector.triton import program as triton_program
    from flagquantum.simulation.statevector.triton import schedule as triton_schedule

    monkeypatch.setattr(triton_schedule, "_MIN_CUDA_QUBITS_FOR_MATRIX_FUSION", 9)
    launched_pairs = []
    launch = triton_program._launch_two_local_matrices

    def record_pair(
        state: torch.Tensor,
        first: torch.Tensor,
        second: torch.Tensor,
        first_qubit: int,
        second_qubit: int,
    ) -> torch.Tensor:
        launched_pairs.append((first_qubit, second_qubit))
        return launch(state, first, second, first_qubit, second_qubit)

    monkeypatch.setattr(triton_program, "_launch_two_local_matrices", record_pair)
    circuit = fq.Circuit(9, dtype=torch.complex64)
    for index, qubit in enumerate(qubits):
        circuit = circuit.rx(qubit, 0.33 + index * 0.17)
    for index, qubit in enumerate(reversed(qubits)):
        circuit = circuit.ry(qubit, -0.27 + index * 0.23).rz(qubit, 0.74 + index)
    circuit = circuit.cx(qubits[0], qubits[-1])

    with torch.no_grad():
        expected = fq.run(circuit, options=fq.ExecutionOptions(device="cpu"))
        actual = fq.run(
            circuit, options=fq.ExecutionOptions(backend=backend, device=device)
        )
    assert actual.statevector().device == physical_device
    torch.testing.assert_close(
        actual.statevector().cpu(), expected.statevector(), atol=2e-5, rtol=2e-5
    )
    assert launched_pairs == expected_pairs


def test_triton_cuda_cx_region_matches_cpu_state_and_gradient(
    route: tuple[str, str, torch.device], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, device, physical_device = route
    if backend != "triton" or physical_device.type != "cuda":
        pytest.skip("requires native CUDA Triton")

    from flagquantum.simulation.statevector.triton import program as triton_program
    from flagquantum.simulation.statevector.triton import schedule as triton_schedule

    monkeypatch.setattr(triton_schedule, "_MIN_CUDA_QUBITS_FOR_CX_FUSION", 5)
    launched_regions = []
    launch = triton_program._launch_cx_region

    def record_region(
        state: torch.Tensor, qubits: tuple[tuple[int, ...], ...], n_qubits: int
    ) -> torch.Tensor:
        launched_regions.append(qubits)
        return launch(state, qubits, n_qubits)

    monkeypatch.setattr(triton_program, "_launch_cx_region", record_region)
    circuit = (
        fq.Circuit(5, dtype=torch.complex64)
        .ry(0, fq.Parameter("alpha"))
        .h(2)
        .cx(0, 4)
        .cx(4, 2)
        .cx(2, 0)
        .rz(0, 0.43)
    )
    results = []
    for options in (
        fq.ExecutionOptions(backend=backend, device=device, require_gradients=True),
        fq.ExecutionOptions(device="cpu", require_gradients=True),
    ):
        alpha = torch.tensor(0.41, requires_grad=True)
        result = fq.run(circuit, options=options, inputs={"alpha": alpha})
        state = result.statevector()
        if options.backend == backend:
            assert launched_regions == [((0, 4), (4, 2), (2, 0))]
            assert state.device == physical_device
        weights = torch.arange(32, device=state.device)
        loss = (state.abs().square() * weights).sum()
        (gradient,) = torch.autograd.grad(loss, alpha)
        results.append((state.detach().cpu(), gradient.cpu()))
    torch.testing.assert_close(results[0], results[1], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("qubits", [(2,), (2, 0)])
def test_triton_cuda_explicit_unitary_and_serialized_replay(
    route: tuple[str, str, torch.device], qubits: tuple[int, ...]
) -> None:
    backend, device, physical_device = route
    if backend != "triton" or physical_device.type != "cuda":
        pytest.skip("requires native CUDA Triton")

    matrix = torch.eye(2 ** len(qubits), dtype=torch.complex64)
    matrix[-2:, -2:] = torch.tensor([[1, 1j], [1j, 1]]) / 2**0.5
    circuit = (
        fq.Circuit(3, dtype=torch.complex64)
        .h(2)
        .x(0)
        .gate("unitary", qubits, matrix=matrix)
    )
    expected = fq.run(circuit, options=fq.ExecutionOptions(device="cpu")).statevector()
    plan = fq.plan(circuit, options=fq.ExecutionOptions(backend=backend, device=device))
    restored = fq.ExecutionPlan.from_dict(plan.to_dict())

    assert any(
        item.name == "unitary" for layer in plan.layers for item in layer.instructions
    )
    for candidate in (plan, restored):
        result = fq.run(candidate)
        assert result.statevector().device == physical_device
        assert result.runtime["simulation_engine"] == "triton_cuda_statevector"
        torch.testing.assert_close(
            result.statevector().cpu(), expected, atol=2e-5, rtol=2e-5
        )


def test_triton_cuda_dense_unitary_preserves_upstream_rotation_gradient(
    route: tuple[str, str, torch.device],
) -> None:
    backend, device, physical_device = route
    if backend != "triton" or physical_device.type != "cuda":
        pytest.skip("requires native CUDA Triton")

    from flagquantum.simulation.statevector.triton.program import evolve_matrix_program

    angle = torch.tensor(0.74, requires_grad=True)
    half_angle = angle / 2
    c, s = half_angle.cos(), half_angle.sin()
    rotation = torch.stack((c, -s, s, c)).reshape(2, 2)
    matrix = torch.eye(4, dtype=torch.complex64)
    matrix[-2:, -2:] = torch.tensor([[0, 1j], [1j, 0]])
    state = evolve_matrix_program(
        (rotation.to(device, torch.complex64), matrix.to(device)),
        qubits=((2,), (2, 0)),
        n_qubits=3,
        device=device,
        gate_names=("ry", ""),
    )
    assert state.device == physical_device
    (gradient,) = torch.autograd.grad(state[0, 5].abs().square(), angle)
    torch.testing.assert_close(gradient, angle.detach().sin() / 2, atol=2e-5, rtol=2e-5)


def test_triton_cuda_replay_reuses_constants_without_caching_bound_angles(
    route: tuple[str, str, torch.device],
) -> None:
    backend, device, physical_device = route
    if backend != "triton" or physical_device.type != "cuda":
        pytest.skip("requires native CUDA Triton")

    from flagquantum.runtime.executors.statevector.triton_local import (
        _constant_cuda_gate_matrix,
    )

    # Start with an inference-mode cache fill, then differentiate through the
    # constant gate in a new execution with a different bound angle.
    _constant_cuda_gate_matrix.cache_clear()
    options = fq.ExecutionOptions(
        backend=backend, device=device, require_gradients=True
    )
    circuit = fq.Circuit(1).ry(0, fq.Parameter("theta")).rz(0, 0.76)
    with torch.inference_mode():
        first = fq.run(circuit, options=options, inputs={"theta": 0.21})
    first_cache = _constant_cuda_gate_matrix.cache_info()
    angle = torch.tensor(0.63, requires_grad=True)
    replay = fq.run(first.plan, inputs={"theta": angle})
    final_cache = _constant_cuda_gate_matrix.cache_info()
    assert final_cache.hits > first_cache.hits
    assert final_cache.misses == first_cache.misses
    state = replay.statevector()
    assert state.device == physical_device
    loss = state[0, 1].abs().square()
    (gradient,) = torch.autograd.grad(loss, angle)
    torch.testing.assert_close(gradient, angle.detach().sin() / 2, atol=2e-5, rtol=2e-5)


def test_triton_cuda_fuses_diagonals_on_overlapping_qubits(
    route: tuple[str, str, torch.device], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, device, physical_device = route
    if backend != "triton" or physical_device.type != "cuda":
        pytest.skip("requires native CUDA Triton")

    from flagquantum.simulation.statevector.triton import program as triton_program
    from flagquantum.simulation.statevector.triton import schedule as triton_schedule

    monkeypatch.setattr(triton_schedule, "_MIN_CUDA_QUBITS_FOR_DIAGONAL_FUSION", 4)
    launch = triton_program._launch_diagonal_region
    regions = []

    def record(
        state: torch.Tensor,
        matrices: tuple[torch.Tensor, ...],
        qubits: tuple[tuple[int, ...], ...],
    ) -> torch.Tensor:
        regions.append(qubits)
        return launch(state, matrices, qubits)

    monkeypatch.setattr(triton_program, "_launch_diagonal_region", record)
    circuit = (
        fq.Circuit(4, dtype=torch.complex64)
        .h(0)
        .h(1)
        .h(2)
        .h(3)
        .rzz(3, 0, 0.43)
        .cz(0, 2)
        .rzz(2, 1, -0.71)
        .ry(1, 0.28)
    )
    expected = fq.run(circuit, options=fq.ExecutionOptions(device="cpu"))
    actual = fq.run(
        circuit, options=fq.ExecutionOptions(backend=backend, device=device)
    )
    assert actual.statevector().device == physical_device
    assert sum(len(region) for region in regions) == 3
    torch.testing.assert_close(
        actual.statevector().cpu(), expected.statevector(), atol=2e-5, rtol=2e-5
    )


def test_triton_diagonal_search_preserves_deep_training_gradient(
    route: tuple[str, str, torch.device], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, device, physical_device = route
    if backend != "triton" or physical_device.type != "cuda":
        pytest.skip("requires native CUDA Triton")

    from flagquantum.simulation.statevector.triton import schedule as triton_schedule

    def unexpected_search(*args: object, **kwargs: object) -> None:
        pytest.fail("the forward-only diagonal search ran in a differentiable circuit")

    monkeypatch.setattr(triton_schedule, "_MIN_CUDA_QUBITS_FOR_DIAGONAL_FUSION", 4)
    monkeypatch.setattr(triton_schedule, "_search_diagonal_schedule", unexpected_search)
    circuit = fq.Circuit(4, dtype=torch.complex64).ry(0, fq.Parameter("theta")).h(2)
    for layer in range(8):
        circuit.rzz(3, 0, 0.31 + 0.07 * layer).cz(0, 2).rzz(2, 1, -0.41)
        circuit.rx(1, 0.23).cx(2, 3)

    def run(options: fq.ExecutionOptions) -> tuple[torch.Tensor, torch.Tensor]:
        angle = torch.tensor(0.41, requires_grad=True)
        state = fq.run(circuit, options=options, inputs={"theta": angle}).statevector()
        weights = torch.arange(16, device=state.device)
        (gradient,) = torch.autograd.grad((state.abs().square() * weights).sum(), angle)
        return state.detach().cpu(), gradient.cpu()

    torch.testing.assert_close(
        run(
            fq.ExecutionOptions(backend=backend, device=device, require_gradients=True)
        ),
        run(fq.ExecutionOptions(device="cpu", require_gradients=True)),
        atol=2e-5,
        rtol=2e-5,
    )


def test_empty_circuit_stays_on_requested_device(route):
    backend, device, physical_device = route
    result = fq.run(
        fq.Circuit(2), options=fq.ExecutionOptions(backend=backend, device=device)
    )
    state = result.statevector()
    assert state.device == physical_device
    torch.testing.assert_close(
        state.cpu(), torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64)
    )


def test_copyable_route_example(route, monkeypatch):
    import importlib
    import sys

    backend, device, _ = route
    family = device.split(":", 1)[0]
    example = importlib.import_module(
        f"examples.simulation.routes.{backend}_{family}_statevector"
    )
    monkeypatch.setattr(sys, "argv", [example.__file__, "--device", device])
    example.main()
