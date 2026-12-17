"""Unified routes preserve public execution and first-order training semantics."""

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.runtime.execution_plan_contract import ExecutionPlanContractError

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("backend", ["torch", "pytorch", "jax"])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
@pytest.mark.parametrize("device", ["cpu", "cpu:0"])
def test_cpu_bell_state_and_serialized_replay(backend, precision, device):
    if backend == "jax":
        pytest.importorskip("jax")
    circuit = fq.Circuit(2, dtype=getattr(torch, precision)).h(0).cx(0, 1)
    options = fq.ExecutionOptions(backend=backend, device=device, method="statevector")
    direct = fq.run(circuit, options=options)
    payload = direct.plan.to_dict()
    assert payload["requested_options"]["device"] == device
    assert payload["decision"]["device"] == (device if backend == "jax" else "cpu")
    restored = fq.ExecutionPlan.from_dict(payload)
    replay = fq.run(restored)
    expected = torch.tensor([[1, 0, 0, 1]], dtype=getattr(torch, precision)) / 2**0.5
    torch.testing.assert_close(direct.statevector(), expected)
    torch.testing.assert_close(replay.statevector(), expected)
    assert direct.statevector().device == torch.device("cpu")
    assert replay.statevector().device == torch.device("cpu")
    assert restored.identity == direct.plan.identity
    if backend == "jax":
        assert direct.runtime["simulation_engine"] == "jax_statevector"


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_named_angle_gradients_and_optimizer_update(backend, precision):
    if backend == "jax":
        pytest.importorskip("jax")
    real = torch.float64 if precision == "complex128" else torch.float32
    angle = torch.nn.Parameter(torch.tensor(0.7, dtype=real))
    circuit = (
        fq.Circuit(2, dtype=getattr(torch, precision))
        .ry(0, fq.Parameter("theta"))
        .cx(0, 1)
    )
    options = fq.ExecutionOptions(backend=backend, device="cpu", require_gradients=True)
    first = fq.run(circuit, options=options, inputs={"theta": angle})
    plan = first.plan
    optimizer = torch.optim.SGD([angle], lr=0.2)
    initial = first.statevector()[0, 3].abs().square()
    initial.backward()
    torch.testing.assert_close(angle.grad, angle.detach().sin() / 2)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    second = fq.run(plan, inputs={"theta": angle})
    loss = second.statevector()[0, 3].abs().square()
    assert loss.detach() < initial.detach()
    loss.backward()
    torch.testing.assert_close(angle.grad, angle.detach().sin() / 2)


@pytest.mark.parametrize("backend,device", [("jax", "flagos"), ("triton", "cpu")])
def test_invalid_builtin_combinations_fail_before_device_discovery(backend, device):
    with pytest.raises(ValidationError, match="does not support device"):
        fq.plan(
            fq.Circuit(1), options=fq.ExecutionOptions(backend=backend, device=device)
        )


@pytest.mark.parametrize("fallback", [False, True])
def test_tle_flagos_does_not_silently_run_torch(fallback, monkeypatch):
    from flagquantum.compute.local.contracts import PlatformUnavailableError

    def unavailable(device):
        raise PlatformUnavailableError("test platform is unavailable")

    with monkeypatch.context() as patch:
        # Resolve the registry while the real platform resolver is still visible.
        patch.setattr(
            "flagquantum.runtime.backend_registry.resolve_platform_device", unavailable
        )
        patch.setattr("flagquantum.compute.local.resolve_platform_device", unavailable)
        with pytest.raises(CapabilityError, match="FlagOS TLE kernels"):
            fq.run(
                fq.Circuit(1).h(0),
                options=fq.ExecutionOptions(
                    backend="triton",
                    device="flagos",
                    allow_backend_fallback=fallback,
                ),
            )

    result = fq.run(
        fq.Circuit(1).x(0), options=fq.ExecutionOptions(backend="torch", device="cpu")
    )
    torch.testing.assert_close(
        result.statevector(), torch.tensor([[0, 1]], dtype=torch.complex64)
    )


def test_jax_executor_can_be_replaced_without_changing_public_consumer(monkeypatch):
    pytest.importorskip("jax")
    circuit = fq.Circuit(1).x(0)
    plan = fq.plan(circuit, options=fq.ExecutionOptions(backend="jax", device="cpu"))
    calls = []

    def substitute(program, *, device, precision):
        calls.append((program.n_wires, device, precision))
        return torch.tensor([[0, 1]], dtype=getattr(torch, precision))

    monkeypatch.setattr(
        "flagquantum.runtime.executors.jax.statevector.local.execute_local_jax",
        substitute,
    )
    torch.testing.assert_close(
        fq.run(plan).statevector(), torch.tensor([[0, 1]], dtype=torch.complex64)
    )
    assert calls == [(1, "cpu", "complex64")]


@pytest.mark.parametrize(
    ("restore", "nested_metadata"),
    [(None, False), ("json", False), ("dict", False), (None, True)],
)
def test_triton_cuda_executor_replay_does_not_require_flagos(
    monkeypatch, restore, nested_metadata
):
    import sys

    from flagquantum.runtime import backend_registry, simulation_routes
    from flagquantum.runtime.executors.statevector import triton_local

    calls = []
    device_checks = []
    replay_caches = []
    gate_checks = 0
    device_available = True
    decodes = 0
    decode = CircuitIR.from_dict
    validate_gates = simulation_routes._validate_triton_instructions

    def require_cuda(device):
        device_checks.append(device)
        if not device_available:
            raise CapabilityError("test CUDA device became unavailable")

    def count_gate_checks(program, *, cuda):
        nonlocal gate_checks
        gate_checks += 1
        validate_gates(program, cuda=cuda)

    def count_decode(payload):
        nonlocal decodes
        decodes += 1
        return decode(payload)

    def substitute(program, *, device, precision, replay):
        calls.append((program.n_wires, device, precision))
        replay_caches.append(replay)
        assert program.instructions[0].params == {"theta": 0.41}
        return torch.tensor([[0, 1]], dtype=torch.complex64)

    monkeypatch.setitem(sys.modules, "torch_fl", None)
    monkeypatch.setitem(sys.modules, "triton.experimental.tle", None)
    monkeypatch.setattr(simulation_routes, "_require_triton_cuda", require_cuda)
    monkeypatch.setattr(
        "flagquantum.runtime.backend_registry.resolve_platform_device", torch.device
    )
    monkeypatch.setattr(triton_local, "execute_local_triton", substitute)
    monkeypatch.setattr(CircuitIR, "from_dict", staticmethod(count_decode))
    source = fq.Circuit(1).rx(0, 0.41)
    if nested_metadata:
        source = replace(source.to_ir(), metadata={"nested": {"values": [1, 2]}})
    plan = fq.plan(
        source,
        options=fq.ExecutionOptions(backend="triton", device="cuda:0"),
    )
    assert decodes == 0
    payload = plan.to_dict()
    decodes = 0
    monkeypatch.setattr(
        simulation_routes, "_validate_triton_instructions", count_gate_checks
    )
    device_checks.clear()
    if restore == "json":
        plan = fq.ExecutionPlan.from_json(json.dumps(payload))
    elif restore == "dict":
        plan = fq.ExecutionPlan.from_dict(payload)
    assert decodes == int(restore is not None)
    assert not device_checks
    expected = torch.tensor([[0, 1]], dtype=torch.complex64)
    params = plan.layers[0].instructions[0].params
    assert isinstance(params, dict)
    params["theta"] = 0.87
    first = fq.run(plan)
    expected_decodes = int(restore is not None or nested_metadata)
    assert decodes == expected_decodes
    assert gate_checks == 1
    params["theta"] = 0.93
    replay = fq.run(plan)
    assert decodes == expected_decodes
    assert gate_checks == 1
    assert device_checks == ["cuda:0"] * 2
    assert calls == [(1, "cuda:0", "complex64")] * 2
    assert replay_caches[0] is not None and replay_caches[0] is replay_caches[1]
    for result in (first, replay):
        torch.testing.assert_close(result.statevector(), expected)
        assert result.plan is plan
        assert result.runtime["simulation_engine"] == "triton_cuda_statevector"

    device_available = False
    with pytest.raises(CapabilityError, match="test CUDA device became unavailable"):
        fq.run(plan)
    device_available = True

    class ChangedWorld:
        effective_world_size = 2

    with monkeypatch.context() as changed_environment:
        changed_environment.setattr(
            "flagquantum.runtime.distributed.backend_policy.resolve_distributed_backend_policy",
            lambda: ChangedWorld(),
        )
        with pytest.raises(ExecutionPlanContractError, match="world_size_mismatch"):
            fq.run(plan)

    with monkeypatch.context() as changed_registry:

        class RestrictedExecutor:
            def execute(self, *args, **kwargs):
                raise AssertionError("incompatible backend reached execution")

            def close(self) -> None:
                pass

        capabilities = backend_registry.get_backend_capabilities("triton")
        registry = ContextVar("test_triton_replay_backends")
        registry.set(backend_registry.list_backends())
        changed_registry.setattr(
            backend_registry,
            "_BACKENDS",
            registry,
        )
        backend_registry.register_backend(
            replace(capabilities, devices=("flagos",), executor=RestrictedExecutor())
        )
        with pytest.raises(
            ExecutionPlanContractError, match="environment_incompatible"
        ):
            fq.run(plan)
    assert gate_checks == 1
    assert calls == [(1, "cuda:0", "complex64")] * 2

    payload = plan.to_dict()
    payload["program"]["instructions"][0]["params"]["theta"] = 0.99
    object.__setattr__(plan, "_contract_payload_json", json.dumps(payload))
    with pytest.raises(
        ExecutionPlanContractError, match="program_fingerprint_mismatch"
    ):
        fq.run(plan)
    assert calls == [(1, "cuda:0", "complex64")] * 2


@pytest.mark.gpu
@pytest.mark.triton
def test_static_triton_plan_reuses_operands_on_multiple_streams(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from flagquantum.runtime.executors.statevector import triton_local

    device = torch.device("cuda:0")
    if triton_local.cuda_launch_costs(device, 24) is None:
        pytest.skip("requires calibrated CUDA product preparation")
    options = fq.ExecutionOptions(backend="triton", device=str(device))

    def make_plan(angle):
        circuit = fq.Circuit(24, dtype=torch.complex64)
        for wire in range(24):
            circuit.h(wire)
        for _ in range(8):
            circuit.cx(1, 0).ry(0, angle)
        return fq.plan(circuit, options=options)

    calls = 0
    prepare = triton_local.prepare_product_subsystem

    def count(*args):
        nonlocal calls
        calls += 1
        return prepare(*args)

    monkeypatch.setattr(triton_local, "prepare_product_subsystem", count)
    plan, changed = make_plan(0.1), make_plan(0.4)
    reference = fq.run(plan).statevector()
    streams = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
    states = []
    for stream in streams:
        with torch.cuda.stream(stream):
            states.append(fq.run(plan).statevector())
    for stream in streams:
        stream.synchronize()
    assert calls == 1
    assert len({reference.data_ptr(), *(state.data_ptr() for state in states)}) == 3
    for state in states:
        torch.testing.assert_close(state, reference)
    changed_state = fq.run(changed).statevector()
    assert calls == 2
    assert not torch.allclose(changed_state, reference)


@pytest.mark.parametrize(
    ("qubits", "matrix", "error_type", "message"),
    [
        ((0, 1, 2), torch.eye(8), CapabilityError, "one or two qubits"),
        ((1,), [[1, 0, 0]], ValidationError, "2x2 matrix"),
        ((1,), [[1, 0], [0, 2]], ValidationError, "must satisfy"),
    ],
)
def test_triton_cuda_rejects_invalid_explicit_unitary_before_device_discovery(
    qubits: tuple[int, ...],
    matrix: torch.Tensor | list[list[int]],
    error_type: type[Exception],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_discovery(device: str) -> None:
        pytest.fail(f"Invalid unitary reached device discovery on {device}")

    monkeypatch.setattr(
        "flagquantum.runtime.simulation_routes._require_triton_cuda",
        unexpected_discovery,
    )
    program = fq.CircuitIR(3, (fq.Instruction("unitary", qubits, matrix=matrix),))
    with pytest.raises(error_type, match=message):
        fq.plan(program, options=fq.ExecutionOptions(backend="triton", device="cuda"))


def test_triton_cuda_rejects_unsupported_explicit_unitary_from_compiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from flagquantum.runtime import planner, simulation_routes

    def substitute(program: fq.CircuitIR, **kwargs: object) -> fq.CircuitIR:
        return replace(
            program,
            instructions=(fq.Instruction("unitary", (0, 1, 2), matrix=torch.eye(8)),),
        )

    monkeypatch.setattr(simulation_routes, "_require_triton_cuda", lambda device: None)
    monkeypatch.setattr(
        "flagquantum.runtime.backend_registry.resolve_platform_device", torch.device
    )
    monkeypatch.setattr(planner, "compile_program", substitute)
    with pytest.raises(CapabilityError, match="one or two qubits"):
        fq.plan(
            fq.Circuit(3).h(0),
            options=fq.ExecutionOptions(backend="triton", device="cuda:0"),
        )


def test_triton_cuda_defers_target_discovery_until_kernel_execution(
    monkeypatch, tmp_path
):
    from flagquantum.runtime.execution_plan_contract import validate_plan_environment
    from flagquantum.runtime.executors.statevector import triton_local
    from flagquantum.simulation.kernels import provenance
    from flagquantum.simulation.statevector.triton_program import _DenseExecution

    monkeypatch.setenv("FQ_TRITON_AOT_DIRECTORY", str(tmp_path))
    checked = []
    evolved = []

    def require_target(device):
        checked.append(device)
        raise CapabilityError("test device has no NVIDIA Triton target")

    def evolve(*args, **kwargs):
        evolved.append(kwargs["dense_matmul"])
        return torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64)

    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(
        "flagquantum.compute.local.resolve_platform_device", torch.device
    )
    monkeypatch.setattr(
        "flagquantum.runtime.backend_registry.resolve_platform_device", torch.device
    )
    monkeypatch.setattr(provenance, "triton_module_spec", lambda: object())
    monkeypatch.setattr(triton_local, "require_nvidia_triton_target", require_target)
    monkeypatch.setattr(provenance, "require_nvidia_triton_target", require_target)
    monkeypatch.setattr(triton_local, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(triton_local, "cuda_launch_costs", lambda *_: None)
    monkeypatch.setattr(triton_local, "evolve_matrix_program", evolve)

    plan = fq.plan(
        fq.Circuit(2).h(0).cx(0, 1),
        options=fq.ExecutionOptions(backend="triton", device="cuda:0"),
    )
    assert checked == []
    with pytest.raises(CapabilityError, match="no NVIDIA Triton target"):
        validate_plan_environment(plan)
    assert checked == ["cuda:0"]
    checked.clear()
    with pytest.raises(CapabilityError, match="no NVIDIA Triton target"):
        fq.run(plan)
    assert checked == [torch.device("cuda:0")]
    assert evolved == []

    monkeypatch.setattr(
        triton_local,
        "select_precomposed_regions",
        lambda *_, **__: _DenseExecution(((0, 2, (0, 1)),), matmul=True),
    )

    def lower(instructions, regions, device):
        gate = fq.Instruction("unitary", (0, 1), matrix=torch.eye(4))
        return (gate,), frozenset({0})

    monkeypatch.setattr(triton_local, "prepare_dense_instructions", lower)
    monkeypatch.setattr(
        triton_local, "gate_matrix", lambda *_args, **_kwargs: torch.eye(4)
    )
    fq.run(plan)
    assert checked == [torch.device("cuda:0")]
    assert evolved == [True]


@pytest.mark.parametrize("candidate_qubits", [(0, 1), (0, 1, 2)])
def test_triton_compiler_compares_only_executable_candidates(
    candidate_qubits: tuple[int, ...],
) -> None:
    from flagquantum.runtime.planner.plan_assembly import select_triton_cuda_program

    circuit = fq.Circuit(3)
    for _ in range(150):
        circuit.rx(0, 0.49)
    source = circuit.to_ir()
    candidate = fq.CircuitIR(
        3,
        (
            fq.Instruction(
                "unitary",
                candidate_qubits,
                matrix=torch.eye(2 ** len(candidate_qubits)),
            ),
        ),
    )
    selected = select_triton_cuda_program(
        source,
        compile_python=lambda _: source,
        compile_rust=lambda _: candidate,
        gradients=False,
    )
    assert selected is (candidate if len(candidate_qubits) == 2 else source)


def test_triton_compiler_skips_rust_on_short_program() -> None:
    from flagquantum.runtime.planner.plan_assembly import select_triton_cuda_program

    source = fq.Circuit(2).h(0).cx(0, 1).to_ir()

    def unexpected_candidate(program: fq.CircuitIR) -> fq.CircuitIR:
        pytest.fail("a short program reached the second compiler")

    assert (
        select_triton_cuda_program(
            source,
            compile_python=lambda _: source,
            compile_rust=unexpected_candidate,
            gradients=False,
        )
        is source
    )


def test_jax_rejects_unified_mps_instead_of_changing_representation():
    with pytest.raises(CapabilityError, match="noiseless statevector"):
        fq.plan(
            fq.Circuit(2),
            options=fq.ExecutionOptions(backend="jax", device="cpu", method="mps"),
        )


def test_jax_empty_program_returns_zero_basis_state():
    pytest.importorskip("jax")
    result = fq.run(
        fq.Circuit(2), options=fq.ExecutionOptions(backend="jax", device="cpu")
    )
    torch.testing.assert_close(
        result.statevector(), torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64)
    )


def test_jax_dependency_failure_is_actionable(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "jax", None)
    with pytest.raises(CapabilityError, match="JAX device.*unavailable"):
        fq.plan(fq.Circuit(1), options=fq.ExecutionOptions(backend="jax", device="cpu"))


@pytest.mark.parametrize("backend", ["jax", "triton"])
@pytest.mark.parametrize(
    "option_changes,message",
    [
        ({"batch_size": 2}, "batch_size=1"),
        ({"method": "mps"}, "noiseless statevector"),
        ({"shots": 10}, "without shots"),
    ],
)
def test_unsupported_workload_fails_before_device_discovery(
    backend, option_changes, message, monkeypatch
):
    def unexpected_discovery(*args, **kwargs):
        pytest.fail("unsupported workload reached device discovery")

    monkeypatch.setattr(
        "flagquantum.compute.local.resolve_platform_device", unexpected_discovery
    )
    monkeypatch.setattr(
        "flagquantum.runtime.executors.jax.statevector.local.require_jax_device",
        unexpected_discovery,
    )
    device = "cpu" if backend == "jax" else "flagos"
    with pytest.raises(CapabilityError, match=message):
        fq.plan(
            fq.Circuit(2, bsz=option_changes.get("batch_size", 1)),
            options=fq.ExecutionOptions(
                backend=backend, device=device, **option_changes
            ),
        )


def test_tle_rejects_complex128_before_device_discovery(monkeypatch):
    def unexpected_discovery(*args, **kwargs):
        pytest.fail("unsupported precision reached device discovery")

    monkeypatch.setattr(
        "flagquantum.compute.local.resolve_platform_device", unexpected_discovery
    )
    with pytest.raises(CapabilityError, match="complex64 only"):
        fq.plan(
            fq.Circuit(1, dtype=torch.complex128),
            options=fq.ExecutionOptions(backend="triton", device="flagos"),
        )


@pytest.mark.parametrize("fallback", [False, True])
def test_jax_cuda_does_not_silently_select_cpu(fallback, monkeypatch):
    import sys
    from types import SimpleNamespace

    requested_platforms = []

    def devices(platform):
        requested_platforms.append(platform)
        if platform == "gpu":
            raise RuntimeError("test CUDA runtime is unavailable")
        pytest.fail("explicit CUDA request attempted CPU discovery")

    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(devices=devices))
    with pytest.raises(CapabilityError, match="JAX device.*unavailable"):
        fq.plan(
            fq.Circuit(1),
            options=fq.ExecutionOptions(
                backend="jax", device="cuda", allow_backend_fallback=fallback
            ),
        )
    assert requested_platforms == ["gpu"]


def test_scalar_snapshot_shares_only_immutable_gate_data(monkeypatch):
    from copy import deepcopy

    from flagquantum.runtime import simulation_routes
    from flagquantum.runtime.execution_plan_contract import local_statevector_execution

    monkeypatch.setattr(simulation_routes, "_require_triton_cuda", lambda device: None)
    monkeypatch.setattr(
        "flagquantum.runtime.backend_registry.resolve_platform_device", torch.device
    )
    source = fq.Circuit(2).rx(0, 0.41).cx(0, 1).to_ir()
    plan = fq.plan(
        source, options=fq.ExecutionOptions(backend="triton", device="cuda:0")
    )
    prepared = local_statevector_execution(plan)
    assert prepared is not None
    private = prepared.program.instructions
    public = tuple(gate for layer in plan.layers for gate in layer.instructions)
    assert len(private) == len(public) == 2
    for gate, original in zip(private, public, strict=True):
        assert gate is not original
        assert gate.wires is original.wires
        assert gate.params == original.params
        for mapping in (gate.params, gate.metadata):
            with pytest.raises(TypeError):
                mapping["changed"] = True
    assert private[1].params is private[0].metadata
    snapshot = prepared.program.to_json()
    source.instructions[0].params["theta"] = 0.7
    public[0].params.clear()
    public[1].params["extra"] = True
    public[1].metadata["is_dynamic"] = True
    exported = plan.to_dict()
    exported["program"]["instructions"][0]["params"].clear()
    assert prepared.program.to_json() == snapshot
    assert deepcopy(prepared.program).to_json() == snapshot
    assert plan.to_dict()["program"] == json.loads(snapshot)


@pytest.mark.parametrize("empty", [False, True])
def test_streamed_snapshot_matches_standard_plan_bytes(monkeypatch, empty):
    from flagquantum.runtime import execution_plan_contract as contract
    from flagquantum.runtime import simulation_routes

    monkeypatch.setattr(simulation_routes, "_require_triton_cuda", lambda device: None)
    monkeypatch.setattr(
        "flagquantum.runtime.backend_registry.resolve_platform_device", torch.device
    )
    circuit = fq.Circuit(2)
    if not empty:
        circuit.rx(0, 0.41).cx(0, 1).rz(1, -0.37)
    source = replace(
        circuit.to_ir(),
        metadata={"note": '\u91cf\u5b50 "program":{},\\\n', "low": -0.0},
    )
    options = fq.ExecutionOptions(
        backend="triton", device="cuda:0", require_gradients=False
    )
    plan = fq.plan(source, options=options)
    prepared = contract.local_statevector_execution(plan)
    assert prepared is not None
    assert prepared.program.metadata["note"] == source.metadata["note"]
    assert plan._contract_payload_json == plan.to_json()
    assert prepared.program.content_hash == plan.to_dict()["fingerprints"]["program"]
    monkeypatch.setattr(contract, "_encode_triton_snapshot", lambda *args: None)
    reference = fq.plan(source, options=options)
    assert plan._contract_payload_json == reference._contract_payload_json


def test_streamed_snapshot_declines_live_and_tagged_operands():
    from flagquantum.runtime._triton_plan_snapshot import _encode_triton_snapshot

    decision = dict(
        backend="triton",
        device="cuda:0",
        method="statevector",
        world_size=1,
        require_gradients=False,
    )
    raw = fq.Circuit(1).rx(0, 0.25).to_ir()
    source = replace(raw, metadata={})
    assert _encode_triton_snapshot(decision, source) is not None
    assert (
        _encode_triton_snapshot({**decision, "require_gradients": True}, source) is None
    )
    assert (
        _encode_triton_snapshot(decision, replace(source, metadata={"$tensor": 1}))
        is None
    )
    source.instructions[0].params["theta"] = torch.tensor(0.25)
    assert _encode_triton_snapshot(decision, source) is None
