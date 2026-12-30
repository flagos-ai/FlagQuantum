"""Focused contracts for the PyTorch-native sharded forward executor."""

import sys
from dataclasses import replace
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch

import flagquantum as fq
import flagquantum.runtime.executors.statevector.kernel_dispatch as kernel_dispatch
from flagquantum.core import OPERATOR_SCHEMAS, CircuitIR, Instruction
from flagquantum.errors import CapabilityError
from flagquantum.runtime.executors.statevector import forward_fusion
from flagquantum.runtime.executors.statevector.control_subspace_dispatch import (
    _triton_control_subspace_pack_decision,
    _triton_control_subspace_unpack_decision,
)
from flagquantum.runtime.executors.statevector.cx_segment_dispatch import (
    _triton_local_cx_segment_decision,
    _triton_local_cx_segment_enabled,
)
from flagquantum.runtime.executors.statevector.forward import (
    FullStateMaterializationError,
    StatevectorExchangeWorkspace,
    _independent_tensor_bytes,
    _vectorized_cross_shard_cx,
    _vectorized_local_gate,
    _vectorized_pair_exchange_gate,
    _wait_for_exchange,
    communication_aware_qubit_layout,
)
from flagquantum.runtime.executors.statevector.forward_executor import (
    execute_torch_distributed_statevector,
)
from flagquantum.runtime.executors.statevector.forward_sweep import (
    _ShardedForwardSweep,
)
from flagquantum.runtime.executors.statevector.kernel_dispatch import (
    KernelDispatchEvidence,
)
from flagquantum.runtime.executors.statevector.local_gate_dispatch import (
    _triton_local_1q_requested,
    _triton_local_cx_requested,
)
from flagquantum.runtime.executors.statevector.models import (
    StatevectorShard,
    StatevectorShardState,
)
from flagquantum.runtime.executors.statevector.program_cache import (
    remap_instruction_qubits,
)
from flagquantum.runtime.executors.statevector.transpose_dispatch import (
    _triton_transpose_1q_decision,
)
from flagquantum.simulation.kernels.catalog import (
    IMPLEMENTATIONS,
    match_kernel_implementations,
)

pytestmark = pytest.mark.unit


class _ExchangeRequest:
    def __init__(self):
        self.block_current_stream_calls = 0
        self.wait_calls = 0

    def block_current_stream(self):
        self.block_current_stream_calls += 1

    def wait(self):
        self.wait_calls += 1


def test_flagos_exchange_uses_provider_neutral_wait():
    flagos_request = _ExchangeRequest()
    cuda_request = _ExchangeRequest()

    _wait_for_exchange(flagos_request, SimpleNamespace(type="flagos"))
    _wait_for_exchange(cuda_request, SimpleNamespace(type="cuda"))

    assert flagos_request.wait_calls == 1
    assert flagos_request.block_current_stream_calls == 0
    assert cuda_request.wait_calls == 0
    assert cuda_request.block_current_stream_calls == 1


def test_cx_segment_default_window_and_override(monkeypatch):
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_available",
        lambda: True,
    )
    scheduled = CircuitIR(
        n_wires=2,
        instructions=(),
        metadata={
            "statevector_dependency_scheduled": True,
            "statevector_dependency_schedule_changed": True,
        },
    )

    monkeypatch.delenv("FQ_STATEVECTOR_TRITON_CX_SEGMENT", raising=False)
    assert _triton_local_cx_segment_enabled(scheduled, shape=(1, 1 << 24))
    assert not _triton_local_cx_segment_enabled(scheduled, shape=(1, 1 << 20))
    assert not _triton_local_cx_segment_enabled(scheduled, shape=(2, 1 << 24))
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_CX_SEGMENT", "")
    assert _triton_local_cx_segment_enabled(scheduled, shape=(1, 1 << 24))
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_CX_SEGMENT", "0")
    assert not _triton_local_cx_segment_enabled(scheduled, shape=(1, 1 << 24))
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_CX_SEGMENT", "1")
    assert _triton_local_cx_segment_enabled(scheduled, shape=(1, 1 << 20))


def test_local_cx_default_window_and_override(monkeypatch):
    monkeypatch.delenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", raising=False)
    assert _triton_local_cx_requested((1, 1 << 24))
    assert not _triton_local_cx_requested((1, 1 << 20))
    assert not _triton_local_cx_requested((2, 1 << 24))

    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "1")
    assert _triton_local_cx_requested((1, 1 << 20))
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "0")
    assert not _triton_local_cx_requested((1, 1 << 24))


def test_local_cx_segment_decision_binds_catalog_identity(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_CX_SEGMENT", "1")
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_compiler_provenance",
        lambda: ("triton", "3.7.1", "direct", "resolved"),
    )

    decision = _triton_local_cx_segment_decision(
        device_type="cuda",
        dtype="complex64",
        shape=(1, 1 << 24),
    )

    assert decision.accelerated
    assert decision.semantic_id == "statevector.apply.cnot_sequence.local"
    assert decision.implementation_id == "FQKI-TRITON-SV-003-A"
    assert decision.catalog_mismatches == ()


@pytest.mark.parametrize(
    ("device_type", "dtype", "mismatch"),
    (("cpu", "complex64", "device"), ("cuda", "complex128", "dtype")),
)
def test_local_cx_segment_decision_reports_catalog_mismatch(
    monkeypatch, device_type, dtype, mismatch
):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_CX_SEGMENT", "1")

    decision = _triton_local_cx_segment_decision(
        device_type=device_type,
        dtype=dtype,
        shape=(1, 1 << 24),
    )

    assert not decision.accelerated
    assert decision.reason == "input_not_supported"
    assert decision.implementation_id is None
    assert decision.catalog_mismatches == (mismatch,)


def test_transpose_1q_decision_binds_catalog_identity(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_TRANSPOSE_1Q", "1")
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_compiler_provenance",
        lambda: ("triton", "3.7.1", "direct", "resolved"),
    )

    decision = _triton_transpose_1q_decision(
        device_type="cuda",
        dtype="complex64",
    )

    assert decision.accelerated
    assert decision.semantic_id == "statevector.distributed.transpose_apply_1q"
    assert decision.implementation_id == "FQKI-TRITON-SV-006-A"
    assert decision.catalog_mismatches == ()


def test_control_subspace_transport_decisions_bind_catalog_identity(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_compiler_provenance",
        lambda: ("triton", "3.7.1", "direct", "resolved"),
    )

    pack = _triton_control_subspace_pack_decision(
        device_type="cuda",
        dtype="complex64",
    )
    unpack = _triton_control_subspace_unpack_decision(
        device_type="cuda",
        dtype="complex64",
    )

    assert pack.accelerated
    assert pack.semantic_id == "statevector.transport.control_subspace_pack"
    assert pack.implementation_id == "FQKI-TRITON-SV-007-A"
    assert pack.catalog_mismatches == ()
    assert unpack.accelerated
    assert unpack.semantic_id == "statevector.transport.control_subspace_unpack"
    assert unpack.implementation_id == "FQKI-TRITON-SV-008-A"
    assert unpack.catalog_mismatches == ()


@pytest.mark.parametrize(
    ("device_type", "dtype", "mismatch"),
    (("cpu", "complex64", "device"), ("cuda", "complex128", "dtype")),
)
def test_control_subspace_transport_decisions_report_catalog_mismatch(
    monkeypatch, device_type, dtype, mismatch
):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")

    decisions = (
        _triton_control_subspace_pack_decision(
            device_type=device_type,
            dtype=dtype,
        ),
        _triton_control_subspace_unpack_decision(
            device_type=device_type,
            dtype=dtype,
        ),
    )

    for decision in decisions:
        assert not decision.accelerated
        assert decision.reason == "input_not_supported"
        assert decision.implementation_id is None
        assert decision.catalog_mismatches == (mismatch,)


def test_control_subspace_transport_decisions_preserve_runtime_contract(
    monkeypatch,
):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_available",
        lambda: True,
    )

    decisions = (
        _triton_control_subspace_pack_decision(
            runtime_supported=False,
            device_type="cuda",
            dtype="complex64",
        ),
        _triton_control_subspace_unpack_decision(
            runtime_supported=False,
            device_type="cuda",
            dtype="complex64",
        ),
    )

    for decision in decisions:
        assert not decision.accelerated
        assert decision.reason == "input_not_supported"
        assert decision.catalog_mismatches == ()


def test_control_subspace_transport_decisions_report_unavailable_triton(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_available",
        lambda: False,
    )

    decisions = (
        _triton_control_subspace_pack_decision(
            device_type="cuda",
            dtype="complex64",
        ),
        _triton_control_subspace_unpack_decision(
            device_type="cuda",
            dtype="complex64",
        ),
    )

    for decision in decisions:
        assert not decision.accelerated
        assert decision.reason == "triton_unavailable"
        assert decision.catalog_mismatches == ()


@pytest.mark.parametrize(
    ("device_type", "dtype", "mismatch"),
    (("cpu", "complex64", "device"), ("cuda", "complex128", "dtype")),
)
def test_transpose_1q_decision_reports_catalog_mismatch(
    monkeypatch, device_type, dtype, mismatch
):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_TRANSPOSE_1Q", "1")

    decision = _triton_transpose_1q_decision(
        device_type=device_type,
        dtype=dtype,
    )

    assert not decision.accelerated
    assert decision.reason == "input_not_supported"
    assert decision.implementation_id is None
    assert decision.catalog_mismatches == (mismatch,)


@pytest.mark.parametrize(
    ("enabled", "runtime_supported", "reason"),
    (("0", True, "disabled_by_policy"), ("1", False, "input_not_supported")),
)
def test_transpose_1q_decision_preserves_runtime_policy(
    monkeypatch, enabled, runtime_supported, reason
):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_TRANSPOSE_1Q", enabled)
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.kernel_dispatch.triton_available",
        lambda: True,
    )

    decision = _triton_transpose_1q_decision(
        runtime_supported=runtime_supported,
        device_type="cuda",
        dtype="complex64",
    )

    assert not decision.accelerated
    assert decision.reason == reason
    assert decision.catalog_mismatches == ()


def test_cpu_cx_segment_gather_is_single_process_only(monkeypatch):

    monkeypatch.setattr(
        forward_fusion, "_single_process_cpu_direct_enabled", lambda: True
    )
    sweep = object.__new__(_ShardedForwardSweep)
    sweep.local_compilation = True
    sweep.world_size = 2
    sweep.resolved_device = torch.device("cpu")
    sweep.cx_segment_scratch = None

    instruction = Instruction(name="cx", wires=(0, 1))
    assert forward_fusion._cx_segment(sweep, 0, instruction, touched=False) is None


def test_exchange_workspace_classifies_peers_by_its_placement_not_the_environment(
    monkeypatch,
):
    import flagquantum.runtime.executors.statevector.forward as forward

    # LOCAL_WORLD_SIZE describes the world torchrun was handed. A workspace
    # carrying an explicit placement must not re-derive one from it, or a
    # two-node run reports its cross-network exchanges as intra-node.
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(forward.dist, "get_rank", lambda: 9)
    workspace = StatevectorExchangeWorkspace(local_world_size=8, rank=9)

    workspace.record_peer_exchange(10, 64)
    workspace.record_peer_exchange(1, 128)

    assert workspace.intra_node_message_count == 1
    assert workspace.intra_node_bytes == 64
    assert workspace.inter_node_message_count == 1
    assert workspace.inter_node_bytes == 128


def test_exchange_workspace_defaults_to_one_rank_per_host():
    # A bare workspace stands for one rank on one host, so every other global
    # rank is a network hop rather than silently assumed local.
    workspace = StatevectorExchangeWorkspace()

    workspace.record_peer_exchange(1, 64)

    assert workspace.intra_node_message_count == 0
    assert workspace.inter_node_message_count == 1
    assert workspace.inter_node_bytes == 64


@pytest.mark.parametrize("world_size", [3, 5, 6, 12])
def test_a_world_size_the_executor_cannot_shard_is_refused_not_silently_run(
    monkeypatch, world_size: int
):
    """The planner describes an arbitrary shard count; this executor does not run it.

    `contiguous_amplitude_range` leaves `sharded_qubits` empty, so every gate
    resolves to a rank-local kernel and no exchange is issued. Each rank would
    return its own contiguous slice of a gate nobody applied -- wrong
    amplitudes reported as a successful distributed run, and `indexed_all_to_all`
    has no transport here. Refusing is the only honest outcome.
    """
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: world_size
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
    circuit = fq.Circuit(4).h(0).cx(0, 3).ry(2, 0.3)

    with pytest.raises(NotImplementedError) as error:
        _ShardedForwardSweep(circuit, device=torch.device("cpu"))

    message = str(error.value)
    assert f"power-of-two world_size (received {world_size})" in message
    assert "contiguous_amplitude_range" in message


def test_single_rank_uses_same_executor_contract_without_distributed_claim():
    circuit = fq.Circuit(3).h(0).cx(0, 2).ry(1, 0.2)
    result = execute_torch_distributed_statevector(circuit)
    assert torch.allclose(result.shard_state.amplitudes, circuit.state())
    assert result.summary()["distribution_semantics"] == "single_device_fast_path"
    assert result.peak_scratch_bytes >= result.plan.per_rank_state_bytes
    assert result.summary()["scratch_accounting"].endswith("including_output_buffer")
    dispatch = result.summary()["kernel_dispatch"]
    assert dispatch["triton_execution_count"] == 0
    assert dispatch["pytorch_fallback_count"] == 3
    assert {
        (record["feature"], record["reason"], record["count"])
        for record in dispatch["decisions"]
    } == {
        ("local_1q", "disabled_by_policy", 2),
        ("local_cx", "disabled_by_policy", 1),
    }
    local_1q_dispatch = next(
        record for record in dispatch["decisions"] if record["feature"] == "local_1q"
    )
    local_cx_dispatch = next(
        record for record in dispatch["decisions"] if record["feature"] == "local_cx"
    )
    assert local_1q_dispatch["device_runtime"] == {
        "provider": "pytorch",
        "device_type": "cpu",
    }
    assert local_1q_dispatch["kernel_compiler"] is None
    assert local_1q_dispatch["kernel_route"] == {
        "semantic_id": "statevector.apply.matrix_1q.local",
        "implementation": "pytorch_eager",
        "integration_path": "pytorch",
        "fallback": False,
        "implementation_id": None,
        "catalog_mismatches": ("device",),
    }
    assert local_cx_dispatch["kernel_route"] == {
        "semantic_id": "statevector.apply.cnot.local",
        "implementation": "pytorch_eager",
        "integration_path": "pytorch",
        "fallback": False,
        "implementation_id": None,
        "catalog_mismatches": ("device",),
    }
    with pytest.raises(FullStateMaterializationError, match="forbidden"):
        result.full_state()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_local_1q_triton_execution_records_catalog_identity(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", "1")
    circuit = fq.Circuit(3).h(0)

    result = execute_torch_distributed_statevector(circuit, device="cuda")

    torch.testing.assert_close(result.shard_state.amplitudes.cpu(), circuit.state())
    dispatch = result.summary()["kernel_dispatch"]
    assert dispatch["triton_execution_count"] == 1
    route = dispatch["decisions"][0]["kernel_route"]
    assert route["semantic_id"] == "statevector.apply.matrix_1q.local"
    assert route["implementation_id"] == "FQKI-TRITON-SV-001-A"
    assert route["catalog_mismatches"] == ()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_local_cnot_triton_execution_records_catalog_identity(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "1")
    circuit = fq.Circuit(3).x(0).cx(0, 1)

    result = execute_torch_distributed_statevector(circuit, device="cuda")

    torch.testing.assert_close(result.shard_state.amplitudes.cpu(), circuit.state())
    dispatch = result.summary()["kernel_dispatch"]
    assert dispatch["triton_execution_count"] == 1
    route = next(
        record["kernel_route"]
        for record in dispatch["decisions"]
        if record["feature"] == "local_cx"
    )
    assert route["semantic_id"] == "statevector.apply.cnot.local"
    assert route["implementation_id"] == "FQKI-TRITON-SV-002-A"
    assert route["catalog_mismatches"] == ()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_local_cnot_sequence_records_catalog_identity(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_CX_SEGMENT", "1")
    circuit = fq.Circuit(3).x(0).cx(0, 1).cx(1, 2)

    result = execute_torch_distributed_statevector(circuit, device="cuda")

    torch.testing.assert_close(result.shard_state.amplitudes.cpu(), circuit.state())
    record = next(
        record
        for record in result.summary()["kernel_dispatch"]["decisions"]
        if record["feature"] == "local_cx_segment"
    )
    route = record["kernel_route"]
    assert record["count"] == 1
    assert route["semantic_id"] == "statevector.apply.cnot_sequence.local"
    assert route["implementation_id"] == "FQKI-TRITON-SV-003-A"
    assert route["catalog_mismatches"] == ()


def test_single_rank_parameterized_gates_preserve_complex128_precision():
    circuit = (
        fq.Circuit(3, dtype=torch.complex128)
        .h(0)
        .rx(2, theta=0.2)
        .cx(0, 2)
        .rz(1, theta=-0.3)
        .cx(2, 1)
    )

    result = execute_torch_distributed_statevector(
        circuit,
        dtype=torch.complex128,
        persistent_qubit_layout=False,
    )

    torch.testing.assert_close(
        result.shard_state.amplitudes,
        circuit.state(),
        atol=1e-13,
        rtol=1e-13,
    )


@pytest.mark.parametrize("explicit_world", [False, True])
def test_local_world_size_defaults_from_torchrun_environment(
    monkeypatch, explicit_world
):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")

    world = object()
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=world))
    result = execute_torch_distributed_statevector(
        fq.Circuit(3), process_group=world if explicit_world else None
    )

    assert result.plan.local_world_size == 2
    assert result.plan.node_count == 2


@pytest.mark.parametrize("launcher_local", [1, 8])
def test_subgroup_defaults_local_world_size_to_subgroup_size(
    monkeypatch, launcher_local
):
    subgroup = object()
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(launcher_local))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")

    result = execute_torch_distributed_statevector(
        fq.Circuit(2), process_group=subgroup
    )

    assert result.plan.local_world_size == 2
    assert result.plan.node_count == 1


def test_scratch_accounting_does_not_count_aliasing_chunk_storage():
    owner = torch.empty((1, 8), dtype=torch.complex64)
    view = owner[:, :4].contiguous()
    copy = view.clone()

    assert _independent_tensor_bytes(view, owner) == 0
    assert _independent_tensor_bytes(copy, owner) == copy.numel() * copy.element_size()


def test_scratch_accounting_reads_storage_through_forward_ad_wrappers():
    owner = torch.empty((1, 8), dtype=torch.complex64)
    view = owner[:, :4].contiguous()

    accounting, _ = torch.func.jvp(
        lambda value: torch.tensor(
            [
                _independent_tensor_bytes(value, value),
                _independent_tensor_bytes(value.clone(), value),
            ],
            dtype=torch.long,
        ),
        (view,),
        (torch.zeros_like(view),),
    )

    assert accounting[0].item() == 0
    assert accounting[1].item() == view.numel() * view.element_size()


def test_unsupported_gate_fails_before_state_initialization(monkeypatch):
    ir = CircuitIR(
        n_wires=1,
        instructions=(
            Instruction(name="bit_flip", wires=(0,), params={"probability": 0.5}),
        ),
    )
    initialized = False

    def forbidden(*args, **kwargs):
        nonlocal initialized
        initialized = True
        raise AssertionError("state must not initialize")

    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.local_execution.initialize_statevector_shard",
        forbidden,
    )
    with pytest.raises(CapabilityError, match="carrying no Kraus operators"):
        execute_torch_distributed_statevector(ir)
    assert not initialized


def test_every_declared_unitary_operator_executes_in_arbitrary_sequence():
    circuit = fq.Circuit(3)
    for schema in OPERATOR_SCHEMAS.values():
        if not schema.unitary:
            continue
        params = dict.fromkeys(schema.parameters, 0.17)
        circuit.gate(schema.opcode, tuple(range(schema.arity)), **params)
    result = execute_torch_distributed_statevector(circuit)
    assert torch.allclose(result.shard_state.amplitudes, circuit.state(), atol=1e-5)


def test_pytorch_executor_import_does_not_initialize_optional_jax():
    import subprocess
    import sys

    code = (
        "import sys; "
        "import flagquantum.runtime.executors.statevector.forward_executor; "
        "import flagquantum.runtime.executors.statevector.forward_sweep; "
        "assert 'jax' not in sys.modules and 'jaxlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_communication_aware_layout_moves_inactive_wire_to_rank_bits():
    theta = torch.tensor(0.23, requires_grad=True)
    ir = fq.Circuit(6).ry(5, theta).cx(5, 4).ry(4, theta).to_ir()

    remapped, mapping = communication_aware_qubit_layout(
        ir, world_size=4, preferred_local_qubits=(4,)
    )

    assert mapping[4] < 4 and mapping[5] < 4
    assert {mapping[0], mapping[1]} == {4, 5}
    assert tuple(instruction.wires for instruction in remapped.instructions) == (
        (mapping[5],),
        (mapping[5], mapping[4]),
        (mapping[4],),
    )


def test_training_layout_accounts_for_forward_reverse_and_parameter_work():
    theta = torch.tensor(0.23, requires_grad=True)
    circuit = fq.Circuit(5)
    for _ in range(4):
        circuit.ry(0, theta)
    for _ in range(5):
        circuit.x(1)
    ir = circuit.to_ir()

    _, forward_mapping = communication_aware_qubit_layout(
        ir,
        world_size=2,
        preferred_local_qubits=(2, 3, 4),
        optimization_target="forward",
    )
    remapped, training_mapping = communication_aware_qubit_layout(
        ir,
        world_size=2,
        preferred_local_qubits=(2, 3, 4),
        optimization_target="training_step",
    )

    assert forward_mapping[0] == 4
    assert training_mapping[1] == 4
    assert (
        remapped.metadata["statevector_layout_optimization_target"] == "training_step"
    )


def test_communication_aware_layout_rejects_unknown_optimization_target():
    with pytest.raises(ValueError, match="forward or training_step"):
        communication_aware_qubit_layout(
            fq.Circuit(3).to_ir(),
            world_size=2,
            optimization_target="backward_only",
        )


def test_repeat_layout_reuses_the_remapped_program(monkeypatch):
    """A repeat execution must not re-validate the parameters it already has.

    Remapping rebuilds every instruction, and rebuilding one re-validates its
    parameters. Validation of an accelerator-resident angle decides finiteness by
    reading the value back, so rebuilding the program inside the execution region
    synchronized the device once per parameterized gate on every execution. The
    count is what makes that regression observable: an execution that rebuilds
    the program calls the validator again.
    """

    from flagquantum.core.ir import circuit as ir_module
    from flagquantum.runtime.executors.statevector import program_cache

    program_cache._REMAPPED_PROGRAM_CACHE.clear()
    validated = 0
    original = ir_module._normalize_angle

    def counting_normalize_angle(value, *, opcode, parameter):
        nonlocal validated
        validated += 1
        return original(value, opcode=opcode, parameter=parameter)

    monkeypatch.setattr(ir_module, "_normalize_angle", counting_normalize_angle)
    theta = torch.tensor(0.23, requires_grad=True)
    ir = fq.Circuit(5).h(0).ry(4, theta).cx(4, 1).rx(3, theta).cx(0, 4).to_ir()

    first, first_mapping = communication_aware_qubit_layout(
        ir, world_size=2, local_world_size=1
    )
    after_first = validated
    second, second_mapping = communication_aware_qubit_layout(
        ir, world_size=2, local_world_size=1
    )

    assert first_mapping == second_mapping and first_mapping != (0, 1, 2, 3, 4)
    assert after_first == 4, "the first layout validates the two bound parameters twice"
    assert validated == after_first, "a repeat layout re-validated the parameters"
    assert tuple(instruction.wires for instruction in second.instructions) == tuple(
        instruction.wires for instruction in first.instructions
    )


def test_layout_does_not_reuse_another_circuits_parameters():
    """A cached program carries its own parameters, not the new circuit's."""

    from flagquantum.runtime.executors.statevector import program_cache

    program_cache._REMAPPED_PROGRAM_CACHE.clear()
    first = fq.Circuit(5).h(0).ry(4, 0.31).cx(4, 1).rx(3, -0.27).cx(0, 4).to_ir()
    second = fq.Circuit(5).h(0).ry(4, 0.77).cx(4, 1).rx(3, 0.11).cx(0, 4).to_ir()

    remapped_first, _ = communication_aware_qubit_layout(
        first, world_size=2, local_world_size=1
    )
    remapped_second, _ = communication_aware_qubit_layout(
        second, world_size=2, local_world_size=1
    )

    def angles(program):
        return [
            instruction.params["theta"]
            for instruction in program.instructions
            if "theta" in instruction.params
        ]

    assert angles(remapped_first) == [0.31, -0.27]
    assert angles(remapped_second) == [0.77, 0.11]


def test_instruction_relabelling_does_not_revalidate_its_parameters(monkeypatch):
    """The persistent layout relabels per step, and must not read back per step.

    The sweep relabels each instruction against the mapping it currently holds.
    Rebuilding an instruction re-validates its parameters, and validating an
    accelerator-resident angle decides finiteness by reading the value back, so a
    rebuild inside the execution region is a device synchronization in the
    measured path. The validator's call count is what makes that visible.
    """

    from flagquantum.core.ir import circuit as ir_module
    from flagquantum.runtime.executors.statevector import program_cache

    program_cache._REMAPPED_INSTRUCTION_CACHE.clear()
    validated = 0
    original = ir_module._normalize_angle

    def counting_normalize_angle(value, *, opcode, parameter):
        nonlocal validated
        validated += 1
        return original(value, opcode=opcode, parameter=parameter)

    monkeypatch.setattr(ir_module, "_normalize_angle", counting_normalize_angle)
    instruction = fq.Circuit(4).ry(2, 0.4).to_ir().instructions[0]
    mapping = [0, 1, 3, 2]
    before = validated

    once = remap_instruction_qubits(instruction, mapping)
    after_first = validated
    twice = remap_instruction_qubits(instruction, mapping)

    assert tuple(once.wires) == (3,)
    assert once is twice, "the relabelled instruction was rebuilt a second time"
    assert after_first - before == 1
    assert validated == after_first
    # A mapping that leaves the wires alone must not rebuild at all.
    identity = remap_instruction_qubits(instruction, [0, 1, 2, 3])
    assert identity is instruction
    assert validated == after_first


def test_instruction_relabelling_keeps_cached_entries_distinct():
    """Two instructions that relabel to the same wires stay separate.

    The cache is keyed on the source instruction, so an entry must never be
    handed to a different instruction that happens to share its destination
    wires and its id -- which is only impossible while the source is alive.
    """

    from flagquantum.runtime.executors.statevector import program_cache

    program_cache._REMAPPED_INSTRUCTION_CACHE.clear()
    first = fq.Circuit(4).ry(2, 0.4).to_ir().instructions[0]
    second = fq.Circuit(4).rx(3, -0.9).to_ir().instructions[0]

    remapped_first = remap_instruction_qubits(first, [0, 1, 3, 2])
    remapped_second = remap_instruction_qubits(second, [1, 0, 3, 2])

    assert remapped_first is not remapped_second
    assert remapped_first.name == "ry" and remapped_second.name == "rx"
    assert remapped_first.params != remapped_second.params
    assert tuple(remapped_first.wires) == (3,)
    assert tuple(remapped_second.wires) == (2,)


def test_communication_aware_layout_penalizes_full_shard_subgroup_alignment():
    circuit = fq.Circuit(6)
    for wire in range(6):
        circuit.ry(wire, torch.tensor(0.1 + wire * 0.01, requires_grad=True))
    for wire in range(5):
        circuit.cx(wire, wire + 1)

    _, mapping = communication_aware_qubit_layout(
        circuit.to_ir(), world_size=2, preferred_local_qubits=(3,)
    )

    # Both endpoints have the same gate-touch score.  Sharding wire 0 would
    # map its CX partner to the highest local address bit and force subgroup
    # exchange to align every chunk to the complete shard.  Wire 5 keeps the
    # partner on the lowest local bit and therefore preserves bounded chunks.
    assert mapping == tuple(range(6))


def test_multi_node_rank_bit_order_puts_low_activity_wire_on_node_bit(monkeypatch):
    circuit = fq.Circuit(28)
    for wire in range(28):
        circuit.ry(wire, torch.tensor(0.1 + wire * 0.001, requires_grad=True))
    for wire in range(27):
        circuit.cx(wire, wire + 1)

    _, mapping = communication_aware_qubit_layout(
        circuit.to_ir(),
        world_size=16,
        local_world_size=8,
        preferred_local_qubits=(14,),
    )

    assert mapping[27] == 24
    assert {mapping[24], mapping[25], mapping[26]} == {25, 26, 27}

    monkeypatch.setenv("FQ_STATEVECTOR_TOPOLOGY_AWARE_RANK_BITS", "0")
    _, canonical_rank_bits = communication_aware_qubit_layout(
        circuit.to_ir(),
        world_size=16,
        local_world_size=8,
        preferred_local_qubits=(14,),
    )
    assert canonical_rank_bits[24] == 24
    assert canonical_rank_bits[27] == 27


def test_the_layout_placement_comes_from_the_caller_not_the_environment(monkeypatch):
    # `LOCAL_WORLD_SIZE` describes the world torchrun was handed, which for a
    # subgroup run is not the placement the ranks are actually in. A caller that
    # states the placement gets that one, and an unlaunched process gets the
    # placement-free single-node answer rather than whatever is exported around
    # it.
    circuit = fq.Circuit(28)
    for wire in range(28):
        circuit.ry(wire, torch.tensor(0.1 + wire * 0.001, requires_grad=True))
    for wire in range(27):
        circuit.cx(wire, wire + 1)
    ir = circuit.to_ir()
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")

    _, stated = communication_aware_qubit_layout(
        ir, world_size=16, local_world_size=8, preferred_local_qubits=(14,)
    )
    _, from_environment = communication_aware_qubit_layout(
        ir, world_size=16, preferred_local_qubits=(14,)
    )

    assert stated[27] == 24
    assert from_environment != stated


def test_a_placement_that_is_not_a_rank_count_is_refused():
    with pytest.raises(ValueError, match="positive rank count"):
        communication_aware_qubit_layout(
            fq.Circuit(4).to_ir(), world_size=4, local_world_size=0
        )


def test_single_rank_communication_aware_result_declares_basis_order():
    result = execute_torch_distributed_statevector(
        fq.Circuit(3).h(2), qubit_layout="communication_aware"
    )
    assert result.logical_to_physical_qubits == (0, 1, 2)
    assert result.summary()["amplitude_basis_order"] == "canonical_logical"


class _FakeCollective:
    """A request that reports the wait the executor is required to perform."""

    def __init__(self):
        self.wait_calls = 0
        self.block_current_stream_calls = 0

    def wait(self):
        self.wait_calls += 1

    def block_current_stream(self):
        self.block_current_stream_calls += 1


def _pair_exchange_plan(world_size: int, local_amplitudes: int) -> SimpleNamespace:
    """Enough of a plan for the pair-exchange path, and nothing else."""

    shard = StatevectorShard(
        rank=0,
        world_size=world_size,
        amplitude_start=0,
        amplitude_end=local_amplitudes,
        local_amplitudes=local_amplitudes,
        local_state_bytes=local_amplitudes * 8,
    )
    return SimpleNamespace(
        sharded_qubits=(3,),
        world_size=world_size,
        shards=(shard,),
        n_qubits=4,
        rank_address_bits=1,
    )


def _pair_exchange_state(plan: SimpleNamespace, amplitudes: torch.Tensor):
    return StatevectorShardState(
        rank=0,
        shard=plan.shards[0],
        amplitudes=amplitudes,
        global_indices=torch.empty(0, dtype=torch.long),
    )


def test_cross_shard_cx_records_each_control_subspace_fallback_invocation(
    monkeypatch,
):
    plan = _pair_exchange_plan(world_size=2, local_amplitudes=8)
    amplitudes = torch.arange(8, dtype=torch.float32).to(torch.complex64).reshape(1, 8)
    evidence = KernelDispatchEvidence()

    class _FakeP2POp:
        def __init__(self, operation, tensor, peer, group=None, tag=0):
            self.operation = operation
            self.tensor = tensor
            self.peer = peer
            self.group = group
            self.tag = tag

    def batch_isend_irecv(operations):
        operations[1].tensor.copy_(operations[0].tensor)
        return (_FakeCollective(), _FakeCollective())

    monkeypatch.setattr(torch.distributed, "P2POp", _FakeP2POp)
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", batch_isend_irecv)

    _, communication_count, _, _ = _vectorized_cross_shard_cx(
        _pair_exchange_state(plan, amplitudes),
        (0, 3),
        plan=plan,
        chunk_amplitudes=2,
        kernel_dispatch_evidence=evidence,
    )

    assert communication_count == 2
    records = {record["feature"]: record for record in evidence.summary()["decisions"]}
    assert records["control_subspace_pack"]["count"] == 2
    assert records["control_subspace_unpack"]["count"] == 2
    for record in records.values():
        assert record["selected"] == "pytorch"
        assert record["reason"] == "input_not_supported"
        assert record["kernel_route"]["implementation_id"] is None
        assert record["kernel_route"]["catalog_mismatches"] == ("device",)


def test_cross_shard_cx_records_owned_control_local_x_evidence():
    plan = _pair_exchange_plan(world_size=2, local_amplitudes=8)
    amplitudes = torch.arange(8, dtype=torch.float32).to(torch.complex64).reshape(1, 8)
    evidence = KernelDispatchEvidence()
    state = StatevectorShardState(
        rank=1,
        shard=plan.shards[0],
        amplitudes=amplitudes,
        global_indices=torch.empty(0, dtype=torch.long),
    )

    result, communication_count, communication_bytes, _ = _vectorized_cross_shard_cx(
        state,
        (3, 0),
        plan=plan,
        chunk_amplitudes=8,
        kernel_dispatch_evidence=evidence,
    )

    assert communication_count == 0
    assert communication_bytes == 0
    assert torch.equal(
        result.amplitudes,
        torch.tensor(
            [[4, 5, 6, 7, 0, 1, 2, 3]],
            dtype=torch.complex64,
        ),
    )
    records = {record["feature"]: record for record in evidence.summary()["decisions"]}
    assert records["local_1q"]["count"] == 1
    assert "control_subspace_pack" not in records
    assert "control_subspace_unpack" not in records


# The peak the pair-exchange path reports is an exact sum of four live buffers:
# the rank-local output buffer, the chunk when it does not alias the input, the
# exchange buffer, and the numeric temporaries of one combine. Which exchange
# buffer it is depends on the path, and that is the only difference between the
# two cases below -- so the two constants are asserted where they are true
# rather than at a call site that runs at several rank counts.
#
# These exist because the harness that runs on the accelerator could only assert
# a bound that holds everywhere, and a bound that holds everywhere does not
# notice a dropped term. Here the accounting is driven directly, one chunk at a
# time, so the identity is exact.
@pytest.mark.parametrize("with_workspace", [False, True])
def test_two_rank_pair_exchange_counts_both_ranks_gathered_blocks(
    monkeypatch, with_workspace: bool
):
    plan = _pair_exchange_plan(world_size=2, local_amplitudes=8)
    amplitudes = torch.zeros((1, 8), dtype=torch.complex64)
    per_rank = plan.shards[0].local_state_bytes
    requests = []
    workspace = StatevectorExchangeWorkspace() if with_workspace else None

    def all_gather(gathered, local, *, group=None, async_op=False):
        rows = local.shape[0]
        gathered[:rows] = local
        gathered[rows:] = local
        request = _FakeCollective()
        requests.append(request)
        return request

    # `all_gather_single` is preferred when the build provides it, so patching
    # that name is what pins which collective the path takes.
    monkeypatch.setattr(
        torch.distributed, "all_gather_single", all_gather, raising=False
    )

    _, _, _, peak = _vectorized_pair_exchange_gate(
        _pair_exchange_state(plan, amplitudes),
        torch.eye(2, dtype=torch.complex64),
        3,
        plan=plan,
        chunk_amplitudes=8,
        process_group=None,
        workspace=workspace,
        pipeline=False,
    )

    assert requests and requests[0].wait_calls == 1
    # output 1x + gathered 2x + numeric 3x
    assert peak == 6 * per_rank
    assert peak > per_rank
    if workspace is not None:
        # Both ranks' blocks are held at once. A workspace sized for one block
        # would make the peak smaller, and the peak is what a capacity report
        # reads.
        assert workspace.reserved_bytes == 2 * per_rank


@pytest.mark.parametrize("with_workspace", [False, True])
def test_peer_to_peer_pair_exchange_counts_one_peer_buffer(
    monkeypatch, with_workspace: bool
):
    plan = _pair_exchange_plan(world_size=4, local_amplitudes=4)
    amplitudes = torch.zeros((1, 4), dtype=torch.complex64)
    per_rank = plan.shards[0].local_state_bytes
    requests = []
    workspace = StatevectorExchangeWorkspace() if with_workspace else None

    class _FakeP2POp:
        def __init__(self, operation, tensor, peer, group=None, tag=0):
            self.operation = operation
            self.tensor = tensor
            self.peer = peer
            self.tag = tag

    def batch_isend_irecv(operations):
        sent, received = operations
        received.tensor.copy_(sent.tensor)
        request = _FakeCollective()
        requests.append(request)
        return [request]

    monkeypatch.setattr(torch.distributed, "P2POp", _FakeP2POp)
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", batch_isend_irecv)

    _, _, _, peak = _vectorized_pair_exchange_gate(
        _pair_exchange_state(plan, amplitudes),
        torch.eye(2, dtype=torch.complex64),
        3,
        plan=plan,
        chunk_amplitudes=4,
        process_group=None,
        workspace=workspace,
        pipeline=False,
    )

    assert requests and requests[0].wait_calls == 1
    # output 1x + one peer buffer 1x + numeric 3x. The gathered path above is
    # one buffer larger, which is the whole of the difference between 6x and 5x.
    assert peak == 5 * per_rank
    assert peak > per_rank
    if workspace is not None:
        assert workspace.reserved_bytes == per_rank


# A rank-local gate reads and writes exactly the amplitudes it owns, and the
# sweep walks that set in disjoint chunks, so the state buffer can be its own
# output buffer. It must only be invited to do so when nothing else needs the
# pre-gate amplitudes, because the backward pass of a training program does.
# These three tests pin the invitation, its effect on the buffer, and the
# decision that withholds it.
def test_rank_local_gate_writes_into_the_caller_buffer_when_invited():
    plan = _pair_exchange_plan(world_size=2, local_amplitudes=8)
    amplitudes = torch.arange(8, dtype=torch.float32).to(torch.complex64).reshape(1, 8)
    # An X on wire 0 pairs each local address with the one that differs in that
    # wire's bit. The bit is taken from the plan rather than written out, so the
    # expectation follows the addressing instead of restating it.
    swap = 1 << (plan.n_qubits - 1 - 0 - len(plan.sharded_qubits))
    indices = torch.arange(amplitudes.shape[1])
    expected = amplitudes[:, indices ^ swap].clone()

    returned, _ = _vectorized_local_gate(
        _pair_exchange_state(plan, amplitudes),
        torch.tensor(((0, 1), (1, 0)), dtype=torch.complex64),
        (0,),
        plan=plan,
        chunk_amplitudes=2,
        output=amplitudes,
    )

    assert returned.amplitudes is amplitudes
    assert torch.equal(amplitudes, expected)


def test_rank_local_gate_executes_the_selected_catalog_launcher(monkeypatch):
    implementation_id = "FQKI-TRITON-SV-001-A"
    provider = ModuleType("test_runtime_gate_provider")
    original = next(
        item for item in IMPLEMENTATIONS if item.implementation_id == implementation_id
    )
    replacement = replace(
        original, module=provider.__name__, symbol="apply_gate", devices=("cpu",)
    )
    implementations = tuple(
        replacement if item is original else item for item in IMPLEMENTATIONS
    )
    launches = []

    def apply_gate(amplitudes, matrix, *, bit_position, output):
        launches.append((bit_position, output))
        indices = torch.arange(amplitudes.shape[-1]) ^ (1 << bit_position)
        output.copy_(amplitudes[:, indices])
        return output

    monkeypatch.setattr(provider, "apply_gate", apply_gate, raising=False)
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    monkeypatch.setattr(
        kernel_dispatch,
        "match_kernel_implementations",
        lambda request: match_kernel_implementations(
            request, implementations=implementations
        ),
    )
    monkeypatch.setattr(kernel_dispatch, "triton_available", lambda: True)
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", "1")
    plan = _pair_exchange_plan(world_size=2, local_amplitudes=8)
    amplitudes = torch.arange(8, dtype=torch.float32).to(torch.complex64).reshape(1, 8)
    output = torch.empty_like(amplitudes)
    evidence = KernelDispatchEvidence()
    returned, _ = _vectorized_local_gate(
        _pair_exchange_state(plan, amplitudes),
        torch.tensor(((0, 1), (1, 0)), dtype=torch.complex64),
        (0,),
        plan=plan,
        chunk_amplitudes=2,
        output=output,
        kernel_dispatch_evidence=evidence,
    )

    [(bit_position, destination)] = launches
    (decision,) = evidence.decisions
    assert decision.implementation is replacement
    assert destination is output
    assert returned.amplitudes is output
    torch.testing.assert_close(
        output, amplitudes[:, torch.arange(8) ^ (1 << bit_position)]
    )


def test_rank_local_gate_keeps_the_caller_buffer_without_an_invitation():
    plan = _pair_exchange_plan(world_size=2, local_amplitudes=8)
    amplitudes = torch.arange(8, dtype=torch.float32).to(torch.complex64).reshape(1, 8)
    untouched = amplitudes.clone()

    returned, _ = _vectorized_local_gate(
        _pair_exchange_state(plan, amplitudes),
        torch.tensor(((0, 1), (1, 0)), dtype=torch.complex64),
        (0,),
        plan=plan,
        chunk_amplitudes=2,
    )

    assert returned.amplitudes is not amplitudes
    assert torch.equal(amplitudes, untouched)
    assert not torch.equal(returned.amplitudes, untouched)


def test_a_program_that_trains_keeps_a_separate_output_buffer():
    """The decision follows the gradient requirement, not the rank count."""

    parameter = torch.tensor(0.43, requires_grad=True)
    trained = _ShardedForwardSweep(
        fq.Circuit(3).h(0).cx(0, 2).ry(1, parameter), device=torch.device("cpu")
    )
    inferred = _ShardedForwardSweep(
        fq.Circuit(3).h(0).cx(0, 2).ry(1, 0.43), device=torch.device("cpu")
    )

    assert any(matrix.requires_grad for matrix in trained.matrices)
    assert trained.local_output_in_place is False
    assert inferred.local_output_in_place is True


@pytest.mark.parametrize(
    ("shape", "expected"),
    (
        ((1, 1 << 10), True),
        ((1, 1 << 16), True),
        ((1, 1 << 20), True),
        ((1, 1 << 24), True),
        ((1, 1 << 12), False),
        ((2, 1 << 20), False),
    ),
)
def test_local_1q_default_window_and_override(monkeypatch, shape, expected):
    monkeypatch.delenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", raising=False)
    assert _triton_local_1q_requested(shape) is expected

    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", "0")
    assert not _triton_local_1q_requested(shape)

    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", "1")
    assert _triton_local_1q_requested(shape)


def _explicit_layout_sweep(swaps, persistent_plan):
    from flagquantum.runtime.executors.statevector.layout import (
        StatevectorLayoutSwap,
    )

    assert all(isinstance(swap, StatevectorLayoutSwap) for swap in swaps)
    amplitudes = torch.zeros((1, 8), dtype=torch.complex64)
    shard = StatevectorShard(
        rank=0,
        world_size=2,
        amplitude_start=0,
        amplitude_end=8,
        local_amplitudes=8,
        local_state_bytes=amplitudes.numel() * amplitudes.element_size(),
    )
    sweep = SimpleNamespace(
        auto_layout=False,
        swaps_before={0: swaps},
        ir=fq.Circuit(28).ry(0, 0.2).to_ir(),
        matrices=(torch.eye(2, dtype=torch.complex64),),
        shard_state=StatevectorShardState(
            rank=0,
            shard=shard,
            amplitudes=amplitudes,
            global_indices=torch.empty(0, dtype=torch.int64),
        ),
        local_compilation=True,
        rank=0,
        world_size=16,
        local_world_size=8,
        dtype=torch.complex64,
        plan=SimpleNamespace(rank_address_bits=4),
        process_group=None,
        layout_send_buffer=torch.zeros_like(amplitudes),
        layout_receive_buffer=torch.zeros_like(amplitudes),
        layout_slots=None,
        persistent_mapping=list(range(28)),
        persistent_plan=persistent_plan,
        communication_count=0,
        communication_bytes=0,
        kernel_dispatch_evidence=SimpleNamespace(record=lambda decision: None),
        peak_scratch=0,
        persistent_inter_node_ket_checkpoints=[],
        local_rank_bits=3,
        pipeline_pair_exchange=False,
        backend="nccl",
        exchange_workspace=None,
        last_exchange=None,
    )
    sweep._apply_swaps = MethodType(_ShardedForwardSweep._apply_swaps, sweep)
    return sweep


def test_apply_swaps_honors_persistent_plan_when_auto_layout_is_off(monkeypatch):
    import flagquantum.runtime.executors.statevector.forward_sweep as forward_sweep
    import flagquantum.runtime.executors.statevector.sharding.communication.exchange as exchange
    import flagquantum.runtime.executors.statevector.sharding.communication.joint as joint
    import flagquantum.runtime.executors.statevector.sharding.communication.topology as topology
    from flagquantum.runtime.executors.statevector.layout import (
        StatevectorLayoutSwap,
    )

    decision = SimpleNamespace(accelerated=False, require_implementation=lambda: None)
    monkeypatch.setattr(
        forward_sweep, "_triton_transpose_1q_tensor_decision", lambda *a, **k: decision
    )
    monkeypatch.setattr(forward_sweep, "_ket_checkpoint_mode", lambda: "off")

    class _BoundExchange:
        def __init__(self, consumed, events, name):
            self.consumed = consumed
            self.events = events
            self.name = name

        def submit(self, sweep):
            self.events.append((self.name, sweep))
            return False

    joint_swaps = (
        StatevectorLayoutSwap(0, 0, 24, 0, 24),
        StatevectorLayoutSwap(0, 1, 25, 1, 25),
    )
    joint_events = []
    joint_boundaries = []

    def joint_boundary(model, bits, swaps):
        assert model.cross_node_rank_bits == frozenset({3})
        assert model.local_bits == 24
        assert bits == 4
        assert swaps == joint_swaps
        joint_boundaries.append((model, bits, swaps))
        return 1.0

    monkeypatch.setattr(topology, "joint_boundary", joint_boundary)
    monkeypatch.setattr(
        joint,
        "bind_joint",
        lambda sweep, swaps, fuse=True: _BoundExchange(
            2, joint_events, f"joint:{fuse}:{len(swaps)}"
        ),
    )
    monkeypatch.setattr(
        exchange,
        "bind",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("joint path unexpectedly used single-swap bind")
        ),
    )
    sweep = _explicit_layout_sweep(joint_swaps, object())

    assert sweep._apply_swaps(0) == 2
    assert joint_events == [("joint:True:2", sweep)]
    assert len(joint_boundaries) == 1

    single_swap = (StatevectorLayoutSwap(0, 0, 24, 0, 24),)
    single_events = []
    monkeypatch.setattr(
        joint,
        "bind_joint",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("single swap unexpectedly used joint bind")
        ),
    )
    monkeypatch.setattr(
        exchange,
        "bind",
        lambda sweep, swap, transpose: (
            _BoundExchange(1, single_events, "single")
            if swap == single_swap[0] and transpose is decision
            else None
        ),
    )
    sweep = _explicit_layout_sweep(single_swap, object())

    assert sweep._apply_swaps(0) == 1
    assert single_events == [("single", sweep)]


def test_apply_swaps_without_persistent_plan_uses_the_legacy_exchange(monkeypatch):
    import flagquantum.runtime.executors.statevector.forward_sweep as forward_sweep
    import flagquantum.runtime.executors.statevector.sharding.communication.exchange as exchange
    import flagquantum.runtime.executors.statevector.sharding.communication.joint as joint
    from flagquantum.runtime.executors.statevector.layout import (
        StatevectorLayoutSwap,
    )

    swaps = (
        StatevectorLayoutSwap(0, 0, 24, 0, 24),
        StatevectorLayoutSwap(0, 1, 25, 1, 25),
    )
    sweep = _explicit_layout_sweep(swaps, None)
    fallback_calls = []

    monkeypatch.setattr(
        forward_sweep,
        "_triton_transpose_1q_tensor_decision",
        lambda *a, **k: SimpleNamespace(
            accelerated=False, require_implementation=lambda: None
        ),
    )
    monkeypatch.setattr(forward_sweep, "_ket_checkpoint_mode", lambda: "off")
    monkeypatch.setattr(
        forward_sweep,
        "distributed_swap_rank_local_bits",
        lambda amplitudes, **kwargs: (
            fallback_calls.append(amplitudes) or (amplitudes, 0, 0)
        ),
    )
    monkeypatch.setattr(
        joint,
        "bind_joint",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("persistent joint path ran without a persistent plan")
        ),
    )
    monkeypatch.setattr(
        exchange,
        "bind",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("persistent single path ran without a persistent plan")
        ),
    )

    assert sweep._apply_swaps(0) == 0
    assert len(fallback_calls) == 2


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("projected", [False, True])
def test_projected_cx_uses_shard_dispatch_for_owned_control(
    monkeypatch, rank, projected
):
    from flagquantum.runtime.executors.statevector import forward_sweep as fs
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        LocalProjection,
    )

    monkeypatch.setattr(fs, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(fs, "_collective_rank", lambda group: rank)
    monkeypatch.setattr(fs, "_cross_shard_cx_packing_enabled", lambda: True)
    sweep = _ShardedForwardSweep(
        fq.Circuit(4).cx(0, 1), device="cpu", local_world_size=2, infer_literals=True
    )
    mapping = (3, 1, 2, 0)
    sweep.persistent_mapping[:] = mapping
    if projected:
        sweep.local_projection = LocalProjection(mapping, (0,), (0,), 1, 0, True)
    source = torch.arange(8, dtype=torch.float32).to(torch.complex64).reshape(1, 8)
    sweep.shard_state.amplitudes.copy_(source)
    calls = []
    apply = forward_fusion._vectorized_local_gate

    def record(*args, **kwargs):
        calls.append(kwargs["local_1q"])
        return apply(*args, **kwargs)

    monkeypatch.setattr(forward_fusion, "_vectorized_local_gate", record)
    assert sweep.after_swap(0) == 1
    expected = source.view(2, 2, 2).flip(1).reshape_as(source) if rank else source
    torch.testing.assert_close(sweep.shard_state.amplitudes, expected)
    assert calls == ([sweep._local_1q] if projected and rank else [])


def test_rank_control_requires_proven_block_structure_and_local_target() -> None:
    sweep = object.__new__(_ShardedForwardSweep)
    sweep.plan = _pair_exchange_plan(2, 8)
    matrix = torch.eye(4, dtype=torch.complex64)
    control, mixing = fq.Circuit(4).cy(3, 0).rxx(3, 0, 0.2).to_ir().instructions
    carried = replace(control, matrix=matrix)
    assert not forward_fusion._rank_controlled(sweep, (3, 0), (carried,), matrix)
    assert not forward_fusion._rank_controlled(sweep, (3, 0), (control, mixing), matrix)
    assert not forward_fusion._rank_controlled(sweep, (0, 3), (control,), matrix)
    sweep.plan.sharded_qubits = (2, 3)
    assert not forward_fusion._rank_controlled(sweep, (3, 2), (control,), matrix)


@pytest.mark.parametrize("wires", [(0,), (4,), (2, 0), (3, 4), (4, 1), (0, 3)])
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_shard_diagonal_broadcast_uses_only_output_storage(
    wires: tuple[int, ...], compact: bool, dtype: torch.dtype
) -> None:
    from flagquantum.runtime.executors.statevector import (
        initialize_statevector_shard,
        plan_distributed_statevector,
    )
    from flagquantum.runtime.executors.statevector.forward import (
        _vectorized_local_diagonal_gate,
    )

    plan = plan_distributed_statevector(fq.Circuit(5), world_size=4, bsz=2)
    generator = torch.Generator().manual_seed(231)
    entries = torch.randn(2, 1 << len(wires), dtype=dtype, generator=generator)
    for rank in range(4):
        shard = initialize_statevector_shard(
            plan, rank=rank, compact_global_indices=compact, dtype=dtype, device="cpu"
        )
        amplitudes = shard.amplitudes
        amplitudes.copy_(
            torch.randn(amplitudes.shape, dtype=dtype, generator=generator)
        )
        expected = amplitudes.clone()
        for local in range(8):
            bits = f"{4 * local + rank:05b}"
            column = int("".join(bits[q] for q in wires), 2)
            expected[:, local] *= entries[:, column]
        actual, scratch = _vectorized_local_diagonal_gate(
            shard,
            torch.diag_embed(entries),
            wires,
            plan=plan,
            chunk_amplitudes=3,
            output=amplitudes,
        )
        torch.testing.assert_close(actual.amplitudes, expected)
        assert actual.amplitudes is amplitudes
        assert scratch == amplitudes.numel() * amplitudes.element_size()


@pytest.mark.parametrize("rank", (0, 1))
@pytest.mark.parametrize("chunk", (3, 8))
def test_pair_exchange_reuses_owned_output_after_wait(
    monkeypatch: pytest.MonkeyPatch, rank: int, chunk: int
) -> None:
    plan = _pair_exchange_plan(world_size=2, local_amplitudes=8)
    state = torch.arange(8).to(torch.complex64).reshape(1, -1)
    remote = 3j + state
    snapshot = state.clone()
    matrix = torch.tensor([[1j, 2], [3, -2j]], dtype=state.dtype)
    posted = 0

    def gather(gathered, local, *, group, async_op):
        nonlocal posted
        start = posted
        posted += local.shape[1]
        stop = posted

        def wait():
            torch.testing.assert_close(local, snapshot[:, start:stop])
            gathered[rank].copy_(local[0])
            gathered[1 - rank].copy_(remote[0, start:stop])

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(torch.distributed, "all_gather_single", gather, raising=False)
    workspace = StatevectorExchangeWorkspace()
    result, count, sent, peak = _vectorized_pair_exchange_gate(
        replace(_pair_exchange_state(plan, state), rank=rank),
        matrix,
        3,
        plan=plan,
        chunk_amplitudes=chunk,
        workspace=workspace,
        output=state,
    )
    assert result.amplitudes is state
    torch.testing.assert_close(
        state, snapshot * matrix[rank, rank] + remote * matrix[rank, 1 - rank]
    )
    assert count == (8 + chunk - 1) // chunk
    assert sent == state.nbytes
    assert workspace.pipeline_prefetch_count == count - 1
    assert peak == state.nbytes + workspace.reserved_bytes


@pytest.mark.parametrize(
    "case", ["native", "small_chunk", "custom", "gradient", "batched"]
)
def test_local_controlled_dispatch_preserves_fallbacks(case: str) -> None:
    sweep = object.__new__(_ShardedForwardSweep)
    sweep.world_size = 2
    sweep.plan = _pair_exchange_plan(2, 8)
    sweep.kernel_dispatch_evidence = KernelDispatchEvidence()
    sweep.forward_only = False
    sweep.local_output_in_place = case != "gradient"
    sweep.chunk_amplitudes = 1 if case == "small_chunk" else 2
    sweep.peak_scratch = sweep.local_count = 0
    sweep.dtype = torch.complex64
    state = torch.arange(8).to(sweep.dtype).reshape(1, 8)
    sweep.shard_state = _pair_exchange_state(sweep.plan, state)
    gate = fq.Circuit(4).cy(2, 0).to_ir().instructions[0]
    matrix = torch.eye(4, dtype=sweep.dtype)
    matrix[2:, 2:] = torch.tensor([[0, -1j], [1j, 0]])
    if case == "custom":
        matrix[0, 0] = -1
        gate = replace(gate, matrix=matrix)
    if case == "batched":
        matrix = matrix.unsqueeze(0)
    if case == "gradient":
        matrix.requires_grad_()
    expected = _vectorized_local_gate(
        sweep.shard_state,
        matrix,
        gate.wires,
        plan=sweep.plan,
        chunk_amplitudes=sweep.chunk_amplitudes,
    )
    assert sweep._local(0, gate, matrix, False)
    torch.testing.assert_close(sweep.shard_state.amplitudes, expected[0].amplitudes)
    assert sweep.peak_scratch == (
        state.nbytes * 5 // 4 if case == "native" else expected[1]
    )
    assert sweep.local_count == 1
    if case == "gradient":
        sweep.shard_state.amplitudes.real.sum().backward()
        assert matrix.grad is not None


@pytest.mark.parametrize("target", [3, 4])
@pytest.mark.parametrize("control", [0, 1, 2])
@pytest.mark.parametrize("chunk", [1, 3, 4])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("phase", [False, True])
def test_packed_controlled_exchange_matches_dense(
    monkeypatch, target, control, chunk, dtype, phase
):
    from flagquantum.runtime.executors.statevector.forward import (
        _vectorized_subgroup_exchange_gate,
    )
    from flagquantum.simulation.statevector.operations import _apply_matrix_layout

    plan = _pair_exchange_plan(4, 8)
    plan.n_qubits = 5
    plan.sharded_qubits = (3, 4)
    gen = torch.Generator().manual_seed(35)
    state = torch.randn(2, 32, generator=gen, dtype=dtype)
    matrix = torch.eye(4, dtype=dtype)
    matrix[2:, 2:] = torch.randn(2, 2, generator=gen, dtype=dtype)
    if phase:
        matrix[0, 0], matrix[1, 1] = 1j, -1j
    wires = (control, target)
    expected = _apply_matrix_layout(state, matrix, wires, 5)
    active = torch.arange(8)[torch.arange(8).bitwise_and(1 << (2 - control)) != 0]

    def operation(op, tensor, peer, group, tag):
        return SimpleNamespace(tensor=tensor, peer=peer, tag=tag)

    def transfer(ops):
        send, recv = ops
        peer = rank ^ (1 << (4 - target))
        assert send.peer == recv.peer == peer
        first = send.tag * chunk
        indices = active[first : first + chunk]
        source = state[:, rank::4][:, indices]

        def finish():
            torch.testing.assert_close(send.tensor, source)
            recv.tensor.copy_(state[:, peer::4][:, indices])

        return _FakeCollective(), SimpleNamespace(wait=finish)

    monkeypatch.setattr(torch.distributed, "P2POp", operation)
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", transfer)
    for rank in range(4):
        amplitudes = state[:, rank::4].contiguous()
        workspace = StatevectorExchangeWorkspace(local_world_size=2, rank=rank)
        result, count, sent, peak = _vectorized_subgroup_exchange_gate(
            replace(_pair_exchange_state(plan, amplitudes), rank=rank),
            matrix,
            wires,
            plan=plan,
            chunk_amplitudes=chunk,
            workspace=workspace,
            output=amplitudes,
            preserves_control=True,
            scale_inactive=phase,
        )
        assert count == (4 + chunk - 1) // chunk
        assert sent == amplitudes.nbytes // 2
        assert workspace.inter_node_bytes == (sent if target == 3 else 0)
        assert workspace.intra_node_bytes == (sent if target == 4 else 0)
        assert result.amplitudes is amplitudes
        if chunk == 4:
            assert peak == amplitudes.nbytes + 2 * sent
        torch.testing.assert_close(amplitudes, expected[:, rank::4])


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("fused", [False, True])
def test_default_sweep_packs_local_control_with_rank_target(monkeypatch, world, fused):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    target = 6 - (world.bit_length() - 1)
    circuit = fq.Circuit(6).h(0).ry(1, 0.21)
    before = circuit.state()
    circuit.gate("cry", (0, target), theta=0.61)
    if fused:
        circuit.rzz(0, target, 0.82).cy(0, target)
    expected = circuit.state()
    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: world)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    monkeypatch.setattr(
        torch.distributed, "P2POp", lambda op, tensor, peer, group, tag: (tensor, peer)
    )

    def transfer(ops):
        peer = rank ^ (world // 2)
        assert ops[0][1] == ops[1][1] == peer
        torch.testing.assert_close(ops[0][0], before[:, 32 + rank :: world])
        ops[1][0].copy_(before[:, 32 + peer :: world])
        return _FakeCollective(), _FakeCollective()

    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", transfer)
    for rank in range(world):
        result = execute_torch_distributed_statevector(
            circuit, device="cpu", local_world_size=world
        )
        torch.testing.assert_close(
            result.shard_state.amplitudes, expected[:, rank::world]
        )
        assert result.communication_count == 1
        assert result.communication_bytes == result.plan.per_rank_state_bytes // 2
        assert result.fused_cross_shard_regions == int(fused)


@pytest.mark.parametrize("wire", [0, 1, 2])
@pytest.mark.parametrize("chunk", [1, 2, 7])
@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("rank_first", [False, True])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_strided_pair_exchange_bounds_workspace_and_preserves_order(
    monkeypatch, wire, chunk, pipeline, rank_first, dtype
):
    from flagquantum.runtime.executors.statevector.forward import (
        _vectorized_subgroup_exchange_gate,
    )
    from flagquantum.simulation.statevector.operations import _apply_matrix_layout

    plan = _pair_exchange_plan(2, 32)
    plan.n_qubits = 6
    plan.sharded_qubits = (5,)
    plan.distribution = "qubit_address_sharded"
    gen = torch.Generator().manual_seed(235)
    dense = torch.randn(2, 64, generator=gen, dtype=dtype)
    matrix = torch.randn(4, 4, generator=gen, dtype=dtype)
    wires = (5, wire) if rank_first else (wire, 5)
    expected = _apply_matrix_layout(dense, matrix, wires, 6)
    stride = 1 << (4 - wire)
    inactive = torch.arange(32)[torch.arange(32).bitwise_and(stride) == 0]
    batches = [
        torch.cat((index, index + stride))
        for group in inactive.split(stride)
        for index in group.split(max(1, chunk // 2))
    ]

    def transfer(ops):
        (send, peer, tag), (recv, src, index) = ops
        assert peer == src == 1 - rank and tag == index
        columns = batches[tag]
        assert send.is_contiguous() and recv.is_contiguous()
        assert send.shape[-1] <= max(2, chunk)

        def finish():
            torch.testing.assert_close(send, dense[:, rank::2][:, columns])
            recv.copy_(dense[:, peer::2][:, columns])

        return _FakeCollective(), SimpleNamespace(wait=finish)

    monkeypatch.setattr(
        torch.distributed,
        "P2POp",
        lambda op, tensor, peer, group, tag: (tensor, peer, tag),
    )
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", transfer)
    for rank in (0, 1):
        local = dense[:, rank::2].contiguous()
        workspace = StatevectorExchangeWorkspace(local_world_size=2, rank=rank)
        result, count, sent, peak = _vectorized_subgroup_exchange_gate(
            replace(_pair_exchange_state(plan, local), rank=rank),
            matrix,
            wires,
            plan=plan,
            chunk_amplitudes=chunk,
            output=local,
            workspace=workspace,
            pipeline=pipeline,
        )
        assert result.amplitudes is local
        torch.testing.assert_close(local, expected[:, rank::2])
        assert sent == local.nbytes == workspace.intra_node_bytes
        assert count == len(batches)
        overlap = pipeline and chunk >= 2
        assert workspace.pipeline_prefetch_count == (count - 1 if overlap else 0)
        assert workspace.allocation_count == (2 if overlap else 1)
        assert (
            workspace.reserved_bytes
            <= 4 * chunk * local.shape[0] * local.element_size()
        )
        assert peak == local.nbytes + workspace.reserved_bytes


@pytest.mark.parametrize("kind", ["literal", "fused", "phase", "trainable"])
def test_inactive_rank_skips_only_literal_identity_blocks(monkeypatch, kind):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    angle = torch.tensor(0.43, requires_grad=True) if kind == "trainable" else 0.43
    circuit = fq.Circuit(4).gate("cry", (3, 1), theta=angle)
    if kind == "fused":
        circuit.cy(3, 1)
    if kind == "phase":
        circuit.rzz(3, 1, 0.6)
    original = forward_fusion._vectorized_local_gate
    calls = []

    def record(*args, **kwargs):
        calls.append(args[2])
        return original(*args, **kwargs)

    monkeypatch.setattr(forward_fusion, "_vectorized_local_gate", record)
    result = execute_torch_distributed_statevector(
        circuit, device="cpu", local_world_size=2
    )
    assert len(calls) == int(kind in {"phase", "trainable"})
    assert result.local_gate_count == len(circuit.to_ir().instructions)
    assert result.communication_count == 0
    actual = result.shard_state.amplitudes
    torch.testing.assert_close(actual, circuit.state()[:, ::2])
    if kind == "trainable":
        (grad,) = torch.autograd.grad(actual.real.sum(), angle)
        assert grad.item() == 0


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("axes", [(), (1, 4, 7)])
def test_compact_phase_table_preserves_operand_order_and_rank(dtype, axes):
    from flagquantum.simulation.statevector.operations import _apply_sharded_phase_block

    rng = torch.Generator().manual_seed(15)
    wires = [(9,), (10, 9), (10,), (9, 10)]
    if axes:
        wires.extend([(4, 1), (10, 7), (4, 9)])
    gates = [
        (torch.randn(1 << len(pair), generator=rng, dtype=dtype).diag(), pair)
        for pair in wires
    ]
    for rank in range(4):
        shard = torch.randn((2, 512), generator=rng, dtype=dtype)
        expected = shard.clone()
        for matrix, pair in gates:
            indices = 4 * torch.arange(512) + rank
            column = sum(
                ((indices >> (10 - wire)) & 1) << i
                for i, wire in enumerate(reversed(pair))
            )
            expected *= matrix.diagonal()[column]
        peak = _apply_sharded_phase_block(
            shard, gates, axes, n_qubits=11, rank_bits=2, rank=rank
        )
        assert peak == shard.nbytes + shard.element_size() * (1 << len(axes))
        torch.testing.assert_close(shard, expected)


@pytest.mark.parametrize(
    "kind", ["eligible", "tensor", "reverse", "budget", "explicit", "graph"]
)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_product_layout_requires_default_literal_sweep(monkeypatch, kind, dtype):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 8)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    monkeypatch.setattr(sweep, "_collective_backend", lambda group: "nccl")
    monkeypatch.setattr(
        _ShardedForwardSweep, "_initialize_execution", lambda self, full: None
    )
    monkeypatch.delenv("FQ_STATEVECTOR_AUTO_LAYOUT", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT", raising=False)
    circuit = fq.Circuit(26, dtype=dtype)
    for q in range(26):
        circuit.ry(q, 0.3)
    circuit.cx(25, 22).rx(25, torch.tensor(0.1) if kind == "tensor" else 0.1)
    options = dict(
        device="cuda",
        dtype=dtype,
        local_world_size=4,
        infer_literals=kind != "reverse",
        persistent_wire_layout=False if kind == "explicit" else None,
        require_product_graph=kind == "graph",
        exchange_buffer_bytes=128 if kind == "budget" else 1 << 24,
    )
    executor = _ShardedForwardSweep(circuit, **options)
    assert (executor.product_order is not None) == (kind == "eligible")
    assert not executor._consider_suffix
    for wire in range(24):
        circuit.rx(wire, 0.27)
    partial = _ShardedForwardSweep(circuit, **options)
    assert partial.product_order is None
    assert partial._consider_suffix == (kind == "eligible")


@pytest.mark.parametrize(
    "local,dtype,disabled,expected",
    [
        (4, torch.complex64, None, True),
        (8, torch.complex64, None, False),
        (4, torch.complex128, None, False),
        (4, torch.complex64, "FQ_STATEVECTOR_TRITON_LOCAL_1Q", False),
        (4, torch.complex64, "FQ_STATEVECTOR_CROSS_SHARD_CX_PACK", False),
    ],
)
def test_repeated_rotation_control_placement(
    monkeypatch, local, dtype, disabled, expected
):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 8)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    monkeypatch.setattr(sweep, "_collective_backend", lambda group: "nccl")
    monkeypatch.setattr(
        _ShardedForwardSweep, "_initialize_execution", lambda self, full: None
    )
    for key in ("FQ_STATEVECTOR_TRITON_LOCAL_1Q", "FQ_STATEVECTOR_CROSS_SHARD_CX_PACK"):
        monkeypatch.delenv(key, raising=False)
    if disabled:
        monkeypatch.setenv(disabled, "0")
    circuit = fq.Circuit(26, dtype=dtype)
    for q in range(26):
        circuit.ry(q, 0.3).rx(q, 0.2)
    for q in range(3, 26):
        circuit.cx(q % 3, q).rx(q, 0.4)
    options = dict(
        device="cuda", dtype=dtype, local_world_size=local, infer_literals=True
    )
    executor = _ShardedForwardSweep(circuit, **options)
    assert (executor.product_order is not None) == expected
    circuit.rx(1, 0.123)
    assert _ShardedForwardSweep(circuit, **options).product_order is None


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("controls", [False, True])
@pytest.mark.parametrize(
    "routed,dtype",
    [(False, torch.complex64), (False, torch.complex128), (True, torch.complex128)],
)
@pytest.mark.parametrize("paired", [False, True])
def test_product_layout_runs_local_suffix_in_logical_order(
    monkeypatch, world, controls, routed, dtype, paired
):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep
    from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
        product_rank_order,
    )

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: world)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    bits = world.bit_length() - 1
    n = 13
    circuit = fq.Circuit(n, dtype=dtype)
    for q in reversed(range(n)):
        circuit.ry(q, 0.21 + q)
        if paired:
            circuit.rz(q, 0.37).rx(q, 0.15 + q)
    if paired:
        circuit.cz(bits, n - 1)
    # Exactly the lowest numbered wires are stationary after preparation.
    for q in range(bits, n):
        circuit.rx(q, 0.12 * q)
    circuit.rxx(n - 1, bits, 0.28).cz(n - 1, bits).swap(bits, bits + 1)
    circuit.cy(bits + 1, bits).cz(bits + 1, bits)
    if controls:
        for q in range(bits):
            circuit.gate("cry", (q, n - 1), theta=0.32).cz(q, n - 1)
            circuit.rzz(n - 2, q, 0.13).cx(q, bits)
    order = product_rank_order(circuit.to_ir(), bits)
    if paired and controls:
        assert order is None
        order = product_rank_order(circuit.to_ir(), bits, repeated_controls=True)
        assert (
            product_rank_order(
                circuit.to_ir(), bits, repeated_controls=True, idle_only=True
            )
            is None
        )
    assert order == tuple(range(n - bits, n)) + tuple(range(n - bits))
    if paired:
        assert product_rank_order(circuit.to_ir(), bits, allow_repeats=False) is None
    expected = circuit.state().reshape((2,) * n)
    physical = expected.permute(tuple(order.index(w) for w in range(n))).reshape(1, -1)
    initialize = _ShardedForwardSweep._initialize_execution
    if routed:
        from flagquantum.runtime.executors.statevector import sharded_fp64

        def launch(state, matrix, positions, routes, evidence):
            # Model a contiguous FP64 launch without requiring CUDA.
            axes = tuple(n - bits - 1 - position for position in positions)
            destinations = tuple(range(len(axes)))
            view = state.view((2,) * (n - bits)).movedim(axes, destinations)
            result = matrix @ view.reshape(matrix.shape[1], -1)
            return result.reshape_as(view).movedim(destinations, axes).reshape_as(state)

        monkeypatch.setattr(sharded_fp64, "apply_local", launch)

    def use_order(self, full):
        # Exercise the same placement and result accounting on small CPU shards.
        self.product_order = order
        if routed:
            self._fp64_routes = {1: object(), 2: object()}
        self.auto_layout = True
        initialize(self, full)

    monkeypatch.setattr(_ShardedForwardSweep, "_initialize_execution", use_order)

    def unexpected_exchange(*args, **kwargs):
        pytest.fail("a local CX block should reuse the prepared matrix")

    monkeypatch.setattr(sweep, "_vectorized_cross_shard_cx", unexpected_exchange)
    monkeypatch.setenv("FQ_STATEVECTOR_AUTO_CUT", "0")
    for rank in range(world):
        result = execute_torch_distributed_statevector(
            circuit, device="cpu", dtype=dtype, local_world_size=world
        )
        assert result.communication_count == result.communication_bytes == 0
        assert result.logical_to_physical_qubits == order
        assert result.local_gate_count == len(circuit.to_ir().instructions)
        assert result.local_diagonal_gate_count == 2 + (2 * bits if controls else 0) + (
            n + 1 if paired else 0
        )
        assert result.qubit_layout == "communication_aware"
        torch.testing.assert_close(
            result.shard_state.amplitudes,
            physical[:, rank::world],
            rtol=1e-5 if dtype == torch.complex64 else 1e-12,
            atol=1e-13,
        )


@pytest.mark.parametrize("kind", ["tensor", "repeat", "mixed", "matrix", "metadata"])
def test_product_layout_rejects_unsupported_or_mixing_programs(kind):
    from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
        product_rank_order,
    )

    circuit = fq.Circuit(6)
    for q in range(6):
        circuit.ry(0 if kind == "repeat" and q == 1 else q, 0.13)
    circuit.cx(0, 1).rx(2, torch.tensor(0.1) if kind == "tensor" else 0.1)
    circuit.ry(3, 0.2).swap(4, 5)
    if kind == "mixed":
        circuit.cx(1, 0)
    ir = circuit.to_ir()
    if kind in {"matrix", "metadata"}:
        change = (
            {"matrix": torch.eye(4)} if kind == "matrix" else {"metadata": {"x": 1}}
        )
        gates = list(ir.instructions)
        gates[6] = replace(gates[6], **change)
        ir = replace(ir, instructions=tuple(gates))
    assert product_rank_order(ir, 1) is None


@pytest.mark.parametrize("local_size", [4, 8])
@pytest.mark.parametrize(
    "kind",
    [
        "eligible",
        "tensor",
        "repeat",
        "mix",
        "reverse",
        "budget",
        "disabled",
        "explicit",
        "persistent",
        "graph",
    ],
)
def test_automatic_phase_placement_requires_literal_product_and_diagonal_tail(
    monkeypatch, local_size, kind
):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    # Inspect the placement decision before allocating device storage.
    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 8)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    monkeypatch.setattr(sweep, "_collective_backend", lambda group: "nccl")
    monkeypatch.setattr(
        _ShardedForwardSweep, "_initialize_execution", lambda self, full: None
    )
    monkeypatch.delenv("FQ_STATEVECTOR_AUTO_LAYOUT", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT", raising=False)
    circuit = fq.Circuit(26)
    for q in reversed(range(26)):
        circuit.ry(2 if q == 1 and kind == "repeat" else q, 0.1)
    angle = torch.tensor(0.15) if kind == "tensor" else 0.15
    circuit.rz(25, angle).rzz(1, 22, 0.2)
    if kind == "mix":
        circuit.rx(0, 0.3)
    circuit.rzz(22, 23, 0.4).rz(0, 0.1)
    with torch.enable_grad():
        executor = _ShardedForwardSweep(
            circuit,
            device="cuda",
            local_world_size=local_size,
            infer_literals=kind != "reverse",
            persistent_wire_layout={"explicit": False, "persistent": True}.get(kind),
            require_product_graph=kind == "graph",
            exchange_buffer_bytes=128 if kind == "budget" else 1 << 24,
            fuse_cross_shard_gates=kind != "disabled",
        )
        assert torch.is_grad_enabled()
    assert executor.local_phases == (kind == "eligible")
    if kind == "eligible":
        assert not executor.auto_layout
        assert executor._literal_inference


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_phase_program_evolves_each_rank_without_peer_exchange(monkeypatch, dtype):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 4)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    circuit = fq.Circuit(14, dtype=dtype)
    for q in reversed(range(14)):
        circuit.ry(q, 0.44 + q)
    for layer in range(3):
        for q in range(14):
            circuit.rz(q, 0.1 * layer).rzz(q, (q + 1) % 14, 0.2 + q)
    assert sweep._local_phase_program(circuit.to_ir())
    expected = circuit.state()
    for rank in range(4):
        result = execute_torch_distributed_statevector(
            circuit, device="cpu", dtype=dtype, local_world_size=4
        )
        assert result.communication_count == result.communication_bytes == 0
        assert result.local_gate_count == 98
        assert result.local_diagonal_gate_count == 84
        torch.testing.assert_close(
            result.shard_state.amplitudes,
            expected[:, rank::4],
            rtol=2e-5 if dtype == torch.complex64 else 1e-12,
            atol=1e-6 if dtype == torch.complex64 else 1e-13,
        )


@pytest.mark.parametrize("kind", ["literal", "tensor", "trainable", "disabled"])
def test_cpu_diagonal_run_stops_at_tensor_and_mixing_gates(monkeypatch, kind):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep
    from flagquantum.simulation.statevector import operations

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    sizes = []
    original = operations._apply_sharded_phase_block

    def record(state, gates, axes, **kwargs):
        sizes.append(len(gates))
        return original(state, gates, axes, **kwargs)

    monkeypatch.setattr(operations, "_apply_sharded_phase_block", record)
    angle = (
        torch.tensor(0.21, requires_grad=kind == "trainable")
        if kind in {"tensor", "trainable"}
        else 0.21
    )
    circuit = fq.Circuit(13).h(2).h(4)
    for _ in range(2):
        circuit.rz(2, 0.1).rzz(12, 4, 0.16).rz(4, angle).rzz(4, 2, 0.42).rx(2, 0.9)
    result = execute_torch_distributed_statevector(
        circuit,
        device="cpu",
        local_world_size=2,
        fuse_cross_shard_gates=kind != "disabled",
    )
    assert sizes == ([4, 4] if kind == "literal" else [])
    assert result.communication_count == 0
    assert result.local_gate_count == 12
    torch.testing.assert_close(result.shard_state.amplitudes, circuit.state()[:, ::2])


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_initial_product_layer_owns_rank_bits_without_exchange(
    monkeypatch, world, dtype
):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: world)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    circuit = fq.Circuit(13, dtype=dtype)
    for q in reversed(range(13)):
        if q == 2:
            circuit.rz(q, 0.23)
        elif q % 3 == 0:
            circuit.h(q)
        elif q % 3 == 1:
            circuit.rx(q, 0.51 + q)
        else:
            circuit.ry(q, 0.42 - q)
    circuit.cx(0, 8).rzz(12, 3, 0.43).rx(4, 0.12)
    expected = circuit.state()
    for rank in range(world):
        result = execute_torch_distributed_statevector(
            circuit, device="cpu", dtype=dtype, local_world_size=world
        )
        assert result.local_gate_count == 16
        assert result.local_diagonal_gate_count == 2
        assert result.distributed_gate_count == result.communication_count == 0
        assert result.communication_bytes == 0
        torch.testing.assert_close(
            result.shard_state.amplitudes,
            expected[:, rank::world],
            rtol=2e-5 if dtype == torch.complex64 else 1e-12,
            atol=1e-6 if dtype == torch.complex64 else 1e-13,
        )


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_product_prefix_absorbs_rank_rotations_before_entanglement(
    monkeypatch, world, dtype
):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: world)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    circuit = fq.Circuit(13, dtype=dtype)
    for q in reversed(range(13)):
        circuit.ry(q, 0.25 + q)
    circuit.rx(12, 0.32).rz(2, 0.17).ry(11, -0.91).ry(12, -0.44)
    circuit.cx(0, 2).rx(2, 0.6)
    expected = circuit.state()
    for rank in range(world):
        result = execute_torch_distributed_statevector(
            circuit, device="cpu", dtype=dtype, local_world_size=world
        )
        assert result.local_gate_count == 19
        assert result.local_diagonal_gate_count == 1
        assert result.distributed_gate_count == result.communication_count == 0
        assert result.communication_bytes == 0
        torch.testing.assert_close(
            result.shard_state.amplitudes,
            expected[:, rank::world],
            rtol=2e-5 if dtype == torch.complex64 else 1e-12,
            atol=1e-6 if dtype == torch.complex64 else 1e-13,
        )


def test_product_prefix_stops_at_tensor_parameter(monkeypatch):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    circuit = fq.Circuit(11)
    for q in range(11):
        circuit.h(q)
    circuit.rx(10, 0.42).ry(10, torch.tensor(0.2)).rz(1, 0.37)
    executor = _ShardedForwardSweep(
        circuit, device="cpu", local_world_size=2, infer_literals=True
    )
    executor._initialize_product_layer()
    assert executor.index == executor.local_count == 12


@pytest.mark.parametrize(
    "kind",
    [
        "repeat",
        "partial",
        "tensor",
        "trainable",
        "reverse",
        "disabled",
        "budget",
        "entangled",
    ],
)
def test_initial_product_layer_refuses_unsafe_prefix(monkeypatch, kind):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 1)
    circuit = fq.Circuit(11)
    for q in range(11):
        if q == 5 and kind == "partial":
            continue
        if q == 5 and kind == "entangled":
            circuit.cx(0, 5)
        elif q == 5 and kind in {"tensor", "trainable"}:
            circuit.rx(q, torch.tensor(0.34, requires_grad=kind == "trainable"))
        else:
            circuit.h(0 if kind == "repeat" and q == 5 else q)
    executor = _ShardedForwardSweep(
        circuit,
        device="cpu",
        local_world_size=2,
        infer_literals=kind != "reverse",
        fuse_cross_shard_gates=kind != "disabled",
        exchange_buffer_bytes=128 if kind == "budget" else 8192,
    )
    before = executor.shard_state.amplitudes.clone()
    executor._initialize_product_layer()
    assert executor.index == executor.local_count == 0
    torch.testing.assert_close(executor.shard_state.amplitudes, before)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("pair", [(0, 3), (3, 0)])
@pytest.mark.parametrize("fuse", [True, False])
def test_local_control_run_preserves_active_block_and_counts(
    monkeypatch, dtype, pair, fuse
):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep
    from flagquantum.simulation.statevector import operations

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    calls = []
    original = operations._apply_local_controlled_

    def record(state, wires, local_bits, **kwargs):
        calls.append(tuple(wires))
        return original(state, wires, local_bits, **kwargs)

    monkeypatch.setattr(operations, "_apply_local_controlled_", record)
    circuit = fq.Circuit(5, dtype=dtype).h(0).rx(3, 0.4)
    circuit.cx(*pair).gate("cry", pair, theta=0.51).cz(*pair).cy(*pair)
    circuit.gate("crx", pair[::-1], theta=-0.29).cz(*pair[::-1])
    result = execute_torch_distributed_statevector(
        circuit,
        device="cpu",
        dtype=dtype,
        local_world_size=2,
        fuse_cross_shard_gates=fuse,
    )
    assert calls == [pair] * (1 if fuse else 3) + [pair[::-1]]
    assert result.local_gate_count == 8
    assert result.local_diagonal_gate_count == 2
    assert result.communication_count == result.fused_cross_shard_regions == 0
    torch.testing.assert_close(result.shard_state.amplitudes, circuit.state()[:, ::2])


@pytest.mark.parametrize(
    "boundary", ["tensor", "metadata", "swap", "matrix", "phase", "reverse"]
)
def test_local_control_run_stops_before_unproven_gate(monkeypatch, boundary):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    circuit = fq.Circuit(5).cy(0, 1).cz(0, 1)
    if boundary == "phase":
        circuit.rzz(0, 1, 0.23)
    else:
        angle = torch.tensor(0.2) if boundary == "tensor" else 0.2
        circuit.gate("cry", (0, 1), theta=angle)
    executor = _ShardedForwardSweep(
        circuit, device="cpu", local_world_size=2, infer_literals=boundary != "reverse"
    )
    if boundary in {"metadata", "matrix"}:
        gates = executor.ir.instructions
        gate = (
            replace(gates[2], metadata={"tag": "external"})
            if boundary == "metadata"
            else replace(gates[2], matrix=torch.eye(4, dtype=torch.complex64))
        )
        executor.ir = replace(executor.ir, instructions=(*gates[:2], gate))
    if boundary == "swap":
        executor.swaps_before[2] = [object()]
    assert executor._local_control_end(0) == (1 if boundary == "reverse" else 2)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("wire", [0, 2, 4])
@pytest.mark.parametrize("chunk", [1, 3, 7, 19, 32])
@pytest.mark.parametrize("pipeline", [False, True])
def test_target_tail_arbitrary_chunks_cover_both_sectors(
    monkeypatch, dtype, wire, chunk, pipeline
):
    from flagquantum.simulation.statevector.operations import (
        _apply_matrix_layout,
        _compose_target_tail,
    )

    plan = _pair_exchange_plan(2, 32)
    plan.n_qubits = 6
    plan.sharded_qubits = (5,)
    gen = torch.Generator().manual_seed(808)
    dense = torch.randn(2, 64, generator=gen, dtype=dtype)
    pair = torch.eye(4, dtype=dtype)
    pair[2:, 2:] = torch.randn(2, 2, generator=gen, dtype=dtype)
    target = torch.randn(2, 2, generator=gen, dtype=dtype)
    expected = _apply_matrix_layout(dense, pair, (wire, 5), 6)
    expected = _apply_matrix_layout(expected, target, (5,), 6)
    matrix = _compose_target_tail((pair,), (target,))

    def transfer(ops):
        (send, peer, tag), (recv, src, index) = ops
        assert peer == src == 1 - rank and tag == index
        sl = slice(tag * chunk, (tag + 1) * chunk)

        def finish():
            torch.testing.assert_close(send, dense[:, rank::2][:, sl])
            recv.copy_(dense[:, peer::2][:, sl])

        return _FakeCollective(), SimpleNamespace(wait=finish)

    monkeypatch.setattr(
        torch.distributed,
        "P2POp",
        lambda op, tensor, peer, group, tag: (tensor, peer, tag),
    )
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", transfer)
    for rank in (0, 1):
        local = dense[:, rank::2].contiguous()
        workspace = StatevectorExchangeWorkspace(local_world_size=2, rank=rank)
        result, count, sent, peak = _vectorized_pair_exchange_gate(
            replace(_pair_exchange_state(plan, local), rank=rank),
            matrix,
            5,
            plan=plan,
            chunk_amplitudes=chunk,
            output=local,
            workspace=workspace,
            pipeline=pipeline,
            control_stride=1 << (4 - wire),
        )
        assert result.amplitudes is local
        torch.testing.assert_close(local, expected[:, rank::2])
        assert count == (32 + chunk - 1) // chunk
        assert sent == workspace.intra_node_bytes == local.nbytes
        assert (
            workspace.reserved_bytes
            <= 2 * chunk * local.shape[0] * local.element_size()
        )
        assert peak <= local.nbytes + 4 * chunk * local.shape[0] * local.element_size()


@pytest.mark.parametrize(
    "boundary",
    [
        "tensor",
        "gradient",
        "reverse",
        "diagonal",
        "control",
        "swap",
        "phase",
        "validation",
        "metadata",
    ],
)
def test_target_tail_falls_back_at_unsafe_boundaries(monkeypatch, boundary):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    circuit = fq.Circuit(5)
    if boundary == "phase":
        circuit.rzz(0, 4, 0.6)
    else:
        circuit.cy(0, 4)
    if boundary == "diagonal":
        circuit.rz(4, 0.3)
    else:
        angle = (
            torch.tensor(0.3, requires_grad=boundary == "gradient")
            if boundary in {"tensor", "gradient"}
            else 0.3
        )
        circuit.rx(0 if boundary == "control" else 4, angle)
    executor = _ShardedForwardSweep(
        circuit, device="cpu", local_world_size=2, infer_literals=boundary != "reverse"
    )
    if boundary == "swap":
        executor.swaps_before[1] = [object()]
    if boundary == "metadata":
        gates = executor.ir.instructions
        executor.ir = replace(
            executor.ir,
            instructions=(gates[0], replace(gates[1], metadata={"tag": "external"})),
        )
    if boundary == "validation":
        monkeypatch.setenv("FQ_STATEVECTOR_VALIDATE_INDICES", "1")
    assert forward_fusion._target_tail(executor, 0, 1, (0, 4)) is None


@pytest.mark.parametrize("wires", [(0, 5), (5, 2), (3, 4), (4, 5), (5, 4)])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("chunk", [1, 3, 7, 32])
@pytest.mark.parametrize("pipeline", [False, True])
def test_swap_sector_exchange_matches_dense_and_bounds_storage(
    monkeypatch, wires, dtype, chunk, pipeline
):
    from flagquantum.runtime.executors.statevector import forward
    from flagquantum.simulation.statevector.operations import _apply_matrix_layout

    plan = _pair_exchange_plan(4, 16)
    plan.n_qubits = 6
    plan.sharded_qubits = (4, 5)
    plan.rank_address_bits = 2
    dense = torch.randn(2, 64, dtype=dtype, generator=torch.Generator().manual_seed(61))
    matrix = torch.eye(4, dtype=dtype)[[0, 2, 1, 3]]
    expected = _apply_matrix_layout(dense, matrix, wires, 6)
    mask_a, mask_b = (1 << (5 - q) for q in wires)
    monkeypatch.setattr(
        torch.distributed,
        "P2POp",
        lambda op, tensor, peer, group, tag: (tensor, peer, tag),
    )

    def transfer(ops):
        nonlocal offset
        (send, peer, tag), (receive, src, index) = ops
        assert src == peer and tag == index
        assert send.is_contiguous() and receive.is_contiguous()
        width = send.numel() // 2
        assert 0 < width <= chunk
        columns = moved[offset : offset + width]
        offset += width
        incoming = columns ^ mask_a ^ mask_b
        assert all(int(i) % 4 == peer for i in incoming)

        def finish():
            torch.testing.assert_close(send.view(2, -1), dense[:, columns])
            receive.copy_(dense[:, incoming].view_as(receive))

        return _FakeCollective(), SimpleNamespace(wait=finish)

    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", transfer)
    for rank in range(4):
        local = dense[:, rank::4].contiguous()
        offset = 0
        moved = [i for i in range(rank, 64, 4) if bool(i & mask_a) != bool(i & mask_b)]
        moved = torch.tensor(moved, dtype=torch.long)
        workspace = StatevectorExchangeWorkspace(local_world_size=2, rank=rank)
        count, sent, peak = forward._exchange_swap_sectors(
            replace(_pair_exchange_state(plan, local), rank=rank),
            wires,
            plan=plan,
            workspace=workspace,
            chunk_amplitudes=chunk,
            process_group=None,
            pipeline=pipeline,
        )
        torch.testing.assert_close(local, expected[:, rank::4], rtol=0, atol=0)
        assert offset == len(moved)
        assert sent == 2 * len(moved) * local.element_size()
        assert workspace.inter_node_bytes == (sent if 4 in wires else 0)
        assert workspace.intra_node_bytes + workspace.inter_node_bytes == sent
        assert workspace.reserved_bytes <= 4 * chunk * 2 * local.element_size()
        assert peak == local.nbytes + workspace.reserved_bytes
        assert workspace.pipeline_prefetch_count == (
            max(0, count - 1) if pipeline else 0
        )


@pytest.mark.parametrize(
    "case", ["matrix", "metadata", "training", "validation", "rank_nccl", "reverse"]
)
def test_swap_fast_path_checks_gate_and_transport(monkeypatch, case):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 4)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    circuit = fq.Circuit(6).swap(4 if case == "rank_nccl" else 0, 5)
    if case == "training":
        circuit.ry(1, torch.tensor(0.3, requires_grad=True))
    executor = _ShardedForwardSweep(
        circuit, device="cpu", local_world_size=4, infer_literals=case != "reverse"
    )
    gate = executor.ir.instructions[0]
    if case == "matrix":
        gate = replace(gate, matrix=torch.eye(4, dtype=torch.complex64))
    if case == "metadata":
        gate = replace(gate, metadata={"tag": "external"})
    if case == "validation":
        monkeypatch.setenv("FQ_STATEVECTOR_VALIDATE_INDICES", "1")
    if case == "rank_nccl":
        executor.backend = "nccl"
    assert executor._swap_exchange(gate, executor.matrices[0]) is None


@pytest.mark.parametrize("control,target", [(2, 3), (3, 2)])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize(
    "direct,identity", [(False, True), (True, True), (True, False)]
)
def test_rank_pair_skips_only_proven_inactive_gloo_sector(
    monkeypatch, control, target, dtype, direct, identity
):
    from flagquantum.runtime.executors.statevector.forward import (
        _vectorized_subgroup_exchange_gate,
    )
    from flagquantum.simulation.statevector.operations import _apply_matrix_layout

    plan = _pair_exchange_plan(4, 4)
    plan.sharded_qubits = (2, 3)
    state = torch.randn(1, 16, generator=torch.Generator().manual_seed(42), dtype=dtype)
    matrix = torch.eye(4, dtype=dtype)
    if not identity:
        matrix[0, 0], matrix[1, 1] = 1j, -1j
    matrix[2:, 2:] = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype)
    expected = _apply_matrix_layout(state, matrix, (control, target), 4)
    posted = []

    def send(tensor, dst, group, tag):
        assert dst == peer and group is None
        posted.append(tag)
        torch.testing.assert_close(tensor, state[:, rank::4][:, tag * 3 : tag * 3 + 3])
        return _FakeCollective()

    def receive(tensor, src, group, tag):
        assert src == peer and group is None
        return SimpleNamespace(
            wait=lambda: tensor.copy_(state[:, peer::4][:, tag * 3 : tag * 3 + 3])
        )

    def batch(ops):
        assert not direct
        return [op(*args) for op, *args in ops]

    monkeypatch.setattr(torch.distributed, "P2POp", lambda *args: args)
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", batch)
    monkeypatch.setattr(torch.distributed, "isend", send)
    monkeypatch.setattr(torch.distributed, "irecv", receive)
    for rank in range(4):
        peer = rank ^ (1 << (3 - target))
        posted.clear()
        local = state[:, rank::4].contiguous()
        workspace = StatevectorExchangeWorkspace(
            direct_gloo=direct, rank=rank, local_world_size=4
        )
        result, count, sent, peak = _vectorized_subgroup_exchange_gate(
            replace(_pair_exchange_state(plan, local), rank=rank),
            matrix,
            (control, target),
            plan=plan,
            chunk_amplitudes=3,
            output=local,
            workspace=workspace,
            preserves_control=True,
            inactive_identity=identity,
        )
        skip = direct and identity and not rank & (1 << (3 - control))
        assert posted == ([] if skip else [0, 1])
        assert count == len(posted)
        assert sent == workspace.intra_node_bytes == (0 if skip else local.nbytes)
        assert peak == local.nbytes + workspace.reserved_bytes
        torch.testing.assert_close(result.amplitudes, expected[:, rank::4])


@pytest.mark.parametrize("pair", [(0, 3), (3, 0)])
@pytest.mark.parametrize("operand", [0, 1])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_local_cx_tail_dispatch_and_rollback(monkeypatch, pair, operand, dtype):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep
    from flagquantum.simulation.kernels.native_cpu import native_cpu_rotation_available

    if not native_cpu_rotation_available():
        pytest.skip("native CPU extension is not built in this source checkout")
    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    calls = []
    original = sweep.apply_cx_then_matrix_

    def record(*args, **kwargs):
        done = original(*args, **kwargs)
        if done:
            calls.append(kwargs)
        return done

    monkeypatch.setattr(sweep, "apply_cx_then_matrix_", record)
    circuit = (
        fq.Circuit(5, dtype=dtype).ry(0, 0.65).h(3).cx(*pair).ry(pair[operand], 0.27)
    )
    for enabled in (True, False):
        monkeypatch.setenv("FQ_NATIVE_CPU_ROTATION_FUSION", "1" if enabled else "0")
        calls.clear()
        result = execute_torch_distributed_statevector(
            circuit, device="cpu", local_world_size=2, dtype=dtype
        )
        assert calls == (
            [
                dict(
                    control_stride=1 << (3 - pair[0]),
                    target_stride=1 << (3 - pair[1]),
                    on_control=operand == 0,
                )
            ]
            if enabled
            else []
        )
        assert result.local_gate_count == 4
        assert result.communication_count == result.fused_cross_shard_regions == 0
        assert (
            result.peak_scratch_bytes
            == (1 if enabled else 2) * result.plan.per_rank_state_bytes
        )
        torch.testing.assert_close(
            result.shard_state.amplitudes, circuit.state()[:, ::2]
        )


@pytest.mark.parametrize(
    "boundary",
    ["tensor", "metadata", "swap", "matrix", "phase", "other", "longer", "validation"],
)
def test_local_cx_tail_guards(monkeypatch, boundary):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    circuit = fq.Circuit(5).cx(0, 1)
    if boundary == "phase":
        circuit.rz(0, 0.4)
    else:
        circuit.rx(
            2 if boundary == "other" else 0,
            torch.tensor(0.4) if boundary == "tensor" else 0.4,
        )
    if boundary == "longer":
        circuit.ry(0, 0.3)
    executor = _ShardedForwardSweep(
        circuit, device="cpu", local_world_size=2, infer_literals=True
    )
    if boundary in ("matrix", "metadata"):
        first, tail = executor.ir.instructions
        tail = (
            replace(tail, matrix=torch.eye(2))
            if boundary == "matrix"
            else replace(tail, metadata={"tag": "custom"})
        )
        executor.ir = replace(executor.ir, instructions=(first, tail))
    if boundary == "swap":
        executor.swaps_before[1] = [object()]
    if boundary == "validation":
        monkeypatch.setenv("FQ_STATEVECTOR_VALIDATE_INDICES", "1")
    monkeypatch.setattr(
        sweep,
        "apply_cx_then_matrix_",
        lambda *a, **kw: pytest.fail("unexpected fusion"),
    )
    assert not executor._try_local_cx_tail(0, (0, 1), executor.shard_state.amplitudes)


@pytest.mark.parametrize("operand", [0, 1, 2])
@pytest.mark.parametrize("boundary", ["none", "pair", "tail", "validation", "fallback"])
def test_fp64_local_pair_tracks_swaps_and_operand_order(monkeypatch, operand, boundary):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    circuit = fq.Circuit(5, dtype=torch.complex128)
    circuit.gate("cry", (0, 1), theta=0.43).cz(0, 1).rx(operand, 0.72)
    executor = _ShardedForwardSweep(
        circuit,
        device="cpu",
        local_world_size=2,
        dtype=torch.complex128,
        infer_literals=True,
    )
    executor.auto_layout = executor._literal_inference = True
    executor._fp64_routes = {2: object()}
    executor.persistent_mapping = [3, 0, 2, 1, 4]
    if boundary in {"pair", "tail"}:
        executor.swaps_before[1 if boundary == "pair" else 2] = [object()]
    if boundary == "validation":
        monkeypatch.setenv("FQ_STATEVECTOR_VALIDATE_INDICES", "1")
    launches = []

    def launch(owner, wires, matrix, count=1):
        assert wires == (3, 0)
        launches.append((matrix, count))
        return boundary != "fallback" or count == 1

    monkeypatch.setattr(sweep, "try_fp64", launch)
    first = executor.ir.instructions[0]
    consumed = executor._local(
        0, replace(first, wires=(3, 0)), executor.matrices[0], False
    )
    gate, phase, rotation = executor.matrices
    expected = phase @ gate
    if operand != 2 and boundary != "tail":
        identity = torch.eye(2, dtype=rotation.dtype)
        expected = (
            torch.kron(rotation, identity)
            if operand == 0
            else torch.kron(identity, rotation)
        ) @ expected
    if boundary in {"pair", "validation"}:
        assert len(launches) == 1
    else:
        torch.testing.assert_close(launches[0][0], expected)
        assert launches[0][1] == (2 if operand == 2 or boundary == "tail" else 3)
    if boundary in {"pair", "validation", "fallback"}:
        assert consumed == 1 and executor.local_diagonal_count == 0
        torch.testing.assert_close(launches[-1][0], gate)
    else:
        assert consumed == launches[0][1] and executor.local_diagonal_count == 1


@pytest.mark.parametrize("length", [31, 32, 33])
def test_fp64_local_pair_bounds_composition(monkeypatch, length):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    circuit = fq.Circuit(5, dtype=torch.complex128)
    for i in range(length):
        circuit.rxx(1, 0, i * 0.14)
    circuit.rz(1, 0.1)
    executor = _ShardedForwardSweep(
        circuit,
        device="cpu",
        dtype=torch.complex128,
        local_world_size=2,
        infer_literals=True,
    )
    expected = torch.eye(4, dtype=torch.complex128)
    for matrix in executor.matrices[:32]:
        if matrix.shape == (2, 2):
            matrix = torch.kron(matrix, torch.eye(2, dtype=matrix.dtype))
        expected = matrix @ expected

    def launch(owner, wires, matrix, count):
        assert count == 32 and wires == (1, 0)
        torch.testing.assert_close(matrix, expected, atol=1e-13, rtol=1e-13)
        return True

    monkeypatch.setattr(sweep, "try_fp64", launch)
    assert executor._local_pair_block(0, (1, 0)) == 32
    assert executor.local_diagonal_count == int(length == 31)


@pytest.mark.parametrize(
    "local_bits,world,local,dtype,idle,expected",
    [
        (25, 4, 4, torch.complex64, 0, True),
        (26, 4, 4, torch.complex64, 1, False),
        (26, 4, 4, torch.complex64, 2, True),
        (28, 4, 4, torch.complex64, 0, False),
        (26, 8, 4, torch.complex64, 0, True),
        (26, 8, 8, torch.complex64, 2, False),
        (26, 4, 4, torch.complex128, 0, True),
    ],
)
def test_product_layout_large_local_shards(
    monkeypatch, local_bits, world, local, dtype, idle, expected
):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: world)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    monkeypatch.setattr(sweep, "_collective_backend", lambda group: "nccl")
    monkeypatch.setattr(
        _ShardedForwardSweep, "_initialize_execution", lambda self, full: None
    )
    monkeypatch.delenv("FQ_STATEVECTOR_AUTO_LAYOUT", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT", raising=False)
    n = local_bits + world.bit_length() - 1
    circuit = fq.Circuit(n, dtype=dtype)
    for q in range(n):
        circuit.ry(q, 0.17)
    for q in range(1, n - idle):
        circuit.cx(q, 0)
    executor = _ShardedForwardSweep(
        circuit,
        device="cuda",
        dtype=dtype,
        local_world_size=local,
        infer_literals=True,
        exchange_buffer_bytes=1 << 24,
    )
    assert (executor.product_order is not None) == expected
    if expected and idle:
        assert executor.product_order[-idle:] == tuple(range(n - idle, n))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@torch.no_grad()
def test_host_stationary_suffix_preserves_every_amplitude(monkeypatch, dtype):
    from random import Random

    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    n, world = 13, 8
    rng = Random(618)
    circuit = fq.Circuit(n, dtype=dtype)
    for wire in range(n):
        circuit.ry(wire, rng.uniform(-2, 2))
    for _ in range(4):
        wires = list(range(n))
        rng.shuffle(wires)
        for target, control in zip(wires[:-1:2], wires[1::2], strict=True):
            circuit.gate("cry", (control, target), theta=rng.random())
            circuit.cz(control, target).rx(target, rng.random())
    expected = circuit.state().reshape((2,) * n)
    initialize = _ShardedForwardSweep._initialize_execution

    def enable_cpu(self, full):
        self.auto_layout = self._consider_suffix = self.merge_layout = True
        initialize(self, full)

    monkeypatch.setattr(_ShardedForwardSweep, "_initialize_execution", enable_cpu)
    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: world)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    monkeypatch.setenv("FQ_STATEVECTOR_AUTO_CUT", "0")
    shards = []
    for rank in range(world):
        executor = _ShardedForwardSweep(
            circuit, device="cpu", dtype=dtype, local_world_size=4, infer_literals=True
        )
        assert executor.product_prefix
        executor._initialize_product_layer()
        assert executor.index == n
        shards.append(executor)
    plan = shards[0].persistent_plan
    assert len(plan.swaps) == 2
    assert plan.segments[0].stop_instruction == n
    assert sweep.plan_product_suffix(circuit.to_ir(), plan, world, world) is None
    assert sweep.plan_product_suffix(circuit.to_ir(), plan, world, 4) is None

    # Emulate only the collective. Run the actual local dispatch on all ranks.
    for boundary, swaps in sorted(shards[0].swaps_before.items()):
        for s in shards:
            while s.index < boundary:
                s.index = s.step(s.index)
            assert s.index == boundary
        state = torch.stack([s.shard_state.amplitudes for s in shards], -1).reshape(
            (2,) * n
        )
        for swap in swaps:
            assert swap.sharded_physical_qubit > n - 3
            state = state.transpose(
                swap.local_physical_qubit, swap.sharded_physical_qubit
            )
            for s in shards:
                a, b = swap.local_logical_qubit, swap.sharded_logical_qubit
                m = s.persistent_mapping
                m[a], m[b] = m[b], m[a]
        for rank, s in enumerate(shards):
            s.shard_state.amplitudes.copy_(state.reshape(1, -1)[:, rank::world])
            s.index = s.after_swap(boundary)
    for rank, s in enumerate(shards):
        while s.index < len(s.ir.instructions):
            s.index = s.step(s.index)
        order = s._result().logical_to_physical_qubits
        physical = expected.permute(tuple(order.index(w) for w in range(n))).reshape(
            1, -1
        )
        torch.testing.assert_close(
            s.shard_state.amplitudes,
            physical[:, rank::world],
            atol=1e-6 if dtype == torch.complex64 else 1e-13,
            rtol=1e-5 if dtype == torch.complex64 else 1e-12,
        )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@torch.no_grad()
def test_compact_phase_cache_separates_ranks_and_reuses_only_tables(monkeypatch, dtype):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep
    from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
        LayerCache,
    )

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 4)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    circuit = fq.Circuit(14, dtype=dtype)
    for q in range(14):
        circuit.ry(q, 0.17 + q)
    for layer in range(3):
        for q in range(14):
            circuit.rz(q, 0.13 * layer).rzz(q, (q + 1) % 14, 0.31 + q)
    expected = circuit.state()
    layers = LayerCache()
    for rank in (0, 3, 1, 2, 0, 3):
        # Simulate a single prepared literal program shared across ranks.
        executor = _ShardedForwardSweep(
            circuit, device="cpu", dtype=dtype, local_world_size=4, infer_literals=True
        )
        executor.local_phases = True
        executor.layers = layers
        previous = dict(layers.phase_tables)
        result = executor.run()
        assert result.local_gate_count == 98
        assert result.local_diagonal_gate_count == 84
        assert result.communication_bytes == 0
        assert any(key[0] == rank for key in layers.phase_tables)
        if any(key[0] == rank for key in previous):
            assert layers.phase_tables.keys() == previous.keys()
            assert all(layers.phase_tables[k] is v for k, v in previous.items())
        torch.testing.assert_close(
            result.shard_state.amplitudes,
            expected[:, rank::4],
            atol=1e-6 if dtype == torch.complex64 else 1e-13,
            rtol=2e-5 if dtype == torch.complex64 else 1e-12,
        )
        result.shard_state.amplitudes.zero_()


@torch.no_grad()
def test_phase_table_limit_falls_back_without_skipping_gates(monkeypatch):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 1)
    circuit = fq.Circuit(13, dtype=torch.complex128)
    for q in range(13):
        circuit.h(q)
    for layer in range(40):
        for q in range(13):
            circuit.rz(q, 0.01 * layer).rzz(q, (q + 1) % 13, 0.07 + q)
    executor = _ShardedForwardSweep(
        circuit,
        device="cpu",
        dtype=torch.complex128,
        local_world_size=2,
        infer_literals=True,
    )
    executor.local_phases = True
    result = executor.run()
    assert len(executor.layers.phase_tables) == 64
    assert result.local_diagonal_gate_count == 40 * 26
    assert result.local_gate_count == 13 + 40 * 26
    torch.testing.assert_close(
        result.shard_state.amplitudes, circuit.state()[:, 1::2], rtol=1e-11, atol=1e-13
    )


@pytest.mark.parametrize(
    "kind",
    [
        "literal",
        "no_grad",
        "tensor",
        "reverse",
        "unfused",
        "explicit",
        "persistent",
        "metadata",
        "matrix",
        "small",
        "large",
        "double",
        "opt_out",
    ],
)
def test_single_rank_local_tiles_require_automatic_literal_inference(monkeypatch, kind):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 1)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    monkeypatch.setattr(sweep, "_collective_backend", lambda group: "nccl")
    monkeypatch.setenv("FQ_STATEVECTOR_AUTO_LAYOUT", "0" if kind == "opt_out" else "1")
    monkeypatch.delenv("FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT", raising=False)
    initialized = []
    monkeypatch.setattr(
        _ShardedForwardSweep,
        "_initialize_execution",
        lambda self, full: initialized.append(torch.is_grad_enabled()),
    )
    n = {"small": 19, "large": 31}.get(kind, 26)
    dtype = torch.complex128 if kind == "double" else torch.complex64
    angle = torch.tensor(0.2) if kind == "tensor" else 0.2
    ir = fq.Circuit(n, dtype=dtype).ry(0, angle).cx(0, n - 1).to_ir()
    if kind in ("matrix", "metadata"):
        first, last = ir.instructions
        last = (
            replace(last, matrix=torch.eye(4))
            if kind == "matrix"
            else replace(last, metadata={"custom": True})
        )
        ir = replace(ir, instructions=(first, last))
    with torch.set_grad_enabled(kind != "no_grad"):
        executor = _ShardedForwardSweep(
            ir,
            device="cuda",
            dtype=dtype,
            local_world_size=1,
            infer_literals=kind != "reverse",
            persistent_wire_layout={"explicit": False, "persistent": True}.get(kind),
            fuse_cross_shard_gates=kind != "unfused",
        )
        assert torch.is_grad_enabled() == (kind != "no_grad")
    eligible = kind in ("literal", "no_grad")
    assert executor._single_rank_tiles == eligible
    assert initialized == [not eligible]
    assert not executor.auto_layout and executor.product_order is None


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@torch.no_grad()
def test_product_factors_follow_preparation_and_rank(monkeypatch, dtype):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        cache,
        product,
    )

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 4)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: rank)
    monkeypatch.setattr(cache.recent, "entry", None)
    monkeypatch.setenv("FQ_STATEVECTOR_AUTO_CUT", "0")
    # Exercise the literal preparation cache on small CPU shards.
    monkeypatch.setattr(
        product,
        "preparation_key",
        lambda ir, *args, **kwargs: (cache.static_program_key(ir),),
    )
    original = _ShardedForwardSweep._initialize_execution

    def use_order(self, full):
        self.auto_layout = True
        self.product_order = tuple(range(13))
        original(self, full)

    monkeypatch.setattr(_ShardedForwardSweep, "_initialize_execution", use_order)
    previous = None
    held = []
    for rank, angle, reuse in [
        (0, 0.1, False),
        (0, 0.1, True),
        (3, 0.1, False),
        (3, 0.2, False),
        (3, 0.2, True),
    ]:
        circuit = fq.Circuit(13, dtype=dtype)
        for q in range(13):
            circuit.ry(q, angle + q).rz(q, 0.14)
        circuit.cx(1, 5)
        expected = circuit.state()[:, rank::4]
        executor = _ShardedForwardSweep(
            circuit, device="cpu", dtype=dtype, local_world_size=4, infer_literals=True
        )
        result = executor.run()
        saved = executor.layers.initial_product
        assert saved is not None and saved[0] == rank
        assert (saved is previous) == reuse
        assert (saved[-2].numel(), saved[-1].numel()) == (32, 64)
        assert result.local_gate_count == 27 and result.local_diagonal_gate_count == 13
        torch.testing.assert_close(result.shard_state.amplitudes, expected)
        assert all(torch.count_nonzero(other) == 0 for other in held)
        held.append(result.shard_state.amplitudes.zero_())
        previous = saved
