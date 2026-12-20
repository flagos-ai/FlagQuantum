"""Tests for native FlagQuantum MPS execution."""

import math
from collections import OrderedDict
from unittest.mock import PropertyMock, patch

import pytest
import torch

import flagquantum as fq
import flagquantum.core.noise as fqn_noise
import flagquantum.runtime as fqr
import flagquantum.runtime.noise_registry as fqn_noise_registry
import flagquantum.simulation.mps as fqmps
import flagquantum.simulation.mps.models as mps_models
from flagquantum.core.ir import Instruction, MeasurementNode
from flagquantum.core.noise import ReadoutError
from flagquantum.core.operators.channels import (
    amplitude_damping_channel,
    bit_flip_channel,
    depolarizing_channel,
)
from flagquantum.runtime.execution import run_advanced
from flagquantum.runtime.executors.mps.compiled_training import (
    MPSTrainingStep,
    compile_mps_training_step,
)
from flagquantum.runtime.executors.mps.noisy import run_noisy_mps_trajectory
from flagquantum.runtime.planner import estimate_mps_bytes
from flagquantum.simulation.density_matrix import expectation_z_density
from flagquantum.simulation.mps.entrypoints import run_mps_adaptive
from flagquantum.simulation.mps.models import (
    MPSAdaptiveBondPlan,
    MPSAdaptiveRunResult,
    MPSBondProfile,
    MPSLocalRefinementPlan,
    MPSTruncationRecord,
)
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def test_run_mps_wrapper_delegates_local_numerics(monkeypatch):
    import flagquantum.simulation.mps.entrypoints as mps_entrypoints

    expected = object()
    calls = []

    def replacement(ir, state, **options):
        calls.append((ir, state, options))
        return expected

    monkeypatch.delenv("FQ_MPS_SPATIAL_BUCKET", raising=False)
    monkeypatch.setattr(mps_entrypoints, "run_local_mps", replacement)

    assert fqmps.run_mps(fq.Circuit(2).h(0)) is expected
    assert len(calls) == 1
    assert isinstance(calls[0][0], fq.CircuitIR)
    assert calls[0][1].n_qubits == 2
    assert calls[0][2]["fuse_single_qubit"] is True
    assert calls[0][2]["spatial_bucket"] is True


def test_mps_bell_state_matches_statevector():
    circuit = fq.Circuit(2)
    circuit.h(0).cx(0, 1)

    mps, plan = fqr.run_native(circuit, mode="mps", return_plan=True)

    assert plan.state_mode == "mps"
    assert plan.recommended_mode == "mps"
    assert torch.allclose(mps.to_statevector(), circuit.state(), atol=1e-6)
    assert torch.allclose(mps.expectation_z(), circuit.expectation_z(), atol=1e-6)
    assert plan.state_bytes == estimate_mps_bytes(2, max_bond=2)
    assert mps.summary()["state_mode"] == "mps"
    assert mps.max_bond == 2
    assert mps.left_canonical_residual() < 1e-6
    assert isinstance(mps.bond_profile(), MPSBondProfile)
    assert mps.summary()["parameter_count"] == mps.parameter_count
    assert abs(mps.summary()["state_norm_min"] - 1.0) < 1e-6


def test_mps_instruction_schedule_is_reused_for_dynamic_parameters():
    mps_models._MPS_INSTRUCTION_SCHEDULE_CACHE.clear()
    theta = torch.tensor(0.2, requires_grad=True)
    first = fqmps.run_mps(fq.Circuit(2).ry(0, theta).rz(0, theta).cx(0, 1))
    first.expectation_z(0).sum().backward()
    cache_size = len(mps_models._MPS_INSTRUCTION_SCHEDULE_CACHE)

    phi = torch.tensor(-0.3, requires_grad=True)
    second = fqmps.run_mps(fq.Circuit(2).ry(0, phi).rz(0, phi).cx(0, 1))
    second.expectation_z(0).sum().backward()

    assert cache_size == 1
    assert len(mps_models._MPS_INSTRUCTION_SCHEDULE_CACHE) == cache_size
    assert theta.grad is not None and phi.grad is not None


def test_mps_schedule_cache_evicts_least_recently_used_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mps_models, "_MPS_INSTRUCTION_SCHEDULE_CACHE", OrderedDict())

    def schedule(wire: int) -> tuple[tuple[int, ...], ...]:
        instructions = (Instruction("x", (wire,)),)
        return mps_models._mps_instruction_schedule(instructions, True)

    first = schedule(0)
    second = schedule(1)
    for wire in range(2, 256):
        assert schedule(wire) == ((0,),)
    assert schedule(0) is first
    schedule(256)

    assert len(mps_models._MPS_INSTRUCTION_SCHEDULE_CACHE) == 256
    assert schedule(0) is first
    assert schedule(1) == second
    assert schedule(1) is not second
    assert len(mps_models._MPS_INSTRUCTION_SCHEDULE_CACHE) == 256


def test_mps_program_is_shape_and_truncation_specialized(monkeypatch):
    monkeypatch.setenv("FQ_MPS_ONE_SITE_ABSORB", "0")
    circuit = fq.Circuit(3).ry(0, 0.2).cx(0, 1).cx(0, 2)

    fqmps.run_mps(circuit, max_bond=2, cutoff=0.0)
    first_program = next(
        value for key, value in circuit._backend_programs.items() if key[0] == "mps"
    )
    fqmps.run_mps(circuit, max_bond=4, cutoff=1e-6)
    programs = [
        value for key, value in circuit._backend_programs.items() if key[0] == "mps"
    ]

    assert isinstance(first_program, mps_models.CompiledMPSProgram)
    assert len(programs) == 2
    assert programs[0].signature != programs[1].signature
    assert {operation.kind for operation in first_program.operations} >= {
        "one",
        "adjacent_two",
        "remote_two",
    }


def test_mps_static_matrix_cache_reuses_repeated_forward():
    circuit = fq.Circuit(2).h(0).cx(0, 1)

    first = fqmps.run_mps(circuit)
    cache = next(
        value
        for key, value in circuit._backend_programs.items()
        if key[0] == "mps_static_matrices"
    )
    assert cache.hits == 0
    assert cache.misses == 1
    assert cache.size_bytes > 0

    second = fqmps.run_mps(circuit)

    assert cache.hits == 1
    assert cache.misses == 1
    torch.testing.assert_close(
        first.to_statevector(), second.to_statevector(), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        second.to_statevector(), circuit.state(), atol=1e-6, rtol=1e-6
    )


def test_mps_static_matrix_cache_reuses_python_scalar_rotations():
    circuit = fq.Circuit(2).ry(0, theta=0.17).rz(0, theta=-0.23).cx(0, 1)

    first = fqmps.run_mps(circuit)
    cache = next(
        value
        for key, value in circuit._backend_programs.items()
        if key[0] == "mps_static_matrices"
    )
    second = fqmps.run_mps(circuit)

    assert cache.hits > 0
    assert cache.misses > 0
    torch.testing.assert_close(
        first.to_statevector(), second.to_statevector(), atol=1e-6, rtol=1e-6
    )


def test_mps_static_matrix_cache_reuses_single_scalar_rotation():
    circuit = fq.Circuit(1).ry(0, theta=0.17)

    first = fqmps.run_mps(circuit)
    cache = next(
        value
        for key, value in circuit._backend_programs.items()
        if key[0] == "mps_static_matrices"
    )
    second = fqmps.run_mps(circuit)

    assert cache.misses == 1
    assert cache.hits == 1
    torch.testing.assert_close(
        first.to_statevector(), second.to_statevector(), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        second.to_statevector(), circuit.state(), atol=1e-6, rtol=1e-6
    )


def test_mps_static_matrix_cache_tracks_in_place_tensor_updates():
    theta = torch.tensor(0.31)
    circuit = fq.Circuit(2).rxx(0, 1, theta)

    first = fqmps.run_mps(circuit)
    theta.add_(0.52)
    second = fqmps.run_mps(circuit)
    reference = fq.Circuit(2).rxx(0, 1, theta.detach()).state()
    cache = next(
        value
        for key, value in circuit._backend_programs.items()
        if key[0] == "mps_static_matrices"
    )
    third = fqmps.run_mps(circuit)

    assert not torch.allclose(first.to_statevector(), second.to_statevector())
    torch.testing.assert_close(
        second.to_statevector(), reference, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        third.to_statevector(), reference, atol=1e-6, rtol=1e-6
    )
    assert cache.misses == 2
    assert cache.hits == 1


def test_mps_static_matrix_cache_bypasses_grad_parameters():
    theta = torch.tensor(0.31, requires_grad=True)
    reference_theta = theta.detach().clone().requires_grad_(True)
    circuit = fq.Circuit(2).rxx(0, 1, theta)
    reference = fq.Circuit(2).rxx(0, 1, reference_theta)

    loss = fqmps.run_mps(circuit).expectation_z().sum()
    reference_loss = reference.expectation_z().sum()
    loss.backward()
    reference_loss.backward()
    cache = next(
        value
        for key, value in circuit._backend_programs.items()
        if key[0] == "mps_static_matrices"
    )

    assert cache.hits == 0
    assert cache.misses == 0
    assert cache.size_bytes == 0
    torch.testing.assert_close(loss, reference_loss, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        theta.grad, reference_theta.grad, atol=2e-6, rtol=2e-6
    )


def test_mps_static_matrix_cache_tracks_prebuilt_matrix_updates():
    matrix = torch.tensor(
        [[0.0, 1.0], [1.0, 0.0]],
        dtype=torch.complex64,
    )
    circuit = fq.Circuit(1, dtype=torch.complex64).any(
        0,
        matrix=matrix,
        name="prebuilt_x",
    )

    first = fqmps.run_mps(circuit)
    matrix.copy_(
        torch.tensor(
            [[1.0, 0.0], [0.0, -1.0]],
            dtype=torch.complex64,
        )
    )
    second = fqmps.run_mps(circuit)
    third = fqmps.run_mps(circuit)
    cache = next(
        value
        for key, value in circuit._backend_programs.items()
        if key[0] == "mps_static_matrices"
    )

    torch.testing.assert_close(
        first.to_statevector(),
        torch.tensor([[0.0, 1.0]], dtype=torch.complex64),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        second.to_statevector(),
        torch.tensor([[1.0, 0.0]], dtype=torch.complex64),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        third.to_statevector(), second.to_statevector(), atol=1e-6, rtol=1e-6
    )
    assert cache.misses == 2
    assert cache.hits == 1


def test_mps_static_matrix_key_rejects_dynamic_and_channel_instructions():
    from flagquantum.simulation.mps.local import _static_instruction_key

    keyed = dict(device=torch.device("cpu"), dtype=torch.complex64)
    static = Instruction("x", (0,))
    assert _static_instruction_key(static, parameter_bindings=None, **keyed) is not None

    rejected = (
        Instruction("x", (0,), metadata={"is_dynamic": True}),
        Instruction("x", (0,), metadata={"conditions": ((0, 1),)}),
        Instruction("x", (0,), metadata={"condition_clauses": (((0, 1),),)}),
        Instruction(
            "depolarizing",
            (0,),
            params={"probability": 0.1},
            metadata={"is_channel": True},
        ),
        Instruction("measure", (0,), metadata={"is_dynamic": True}),
        Instruction("reset", (0,), metadata={"is_dynamic": True}),
        Instruction("barrier", (0,), metadata={"is_dynamic": True}),
    )
    for instruction in rejected:
        assert (
            _static_instruction_key(
                instruction,
                parameter_bindings=None,
                **keyed,
            )
            is None
        )
    assert (
        _static_instruction_key(
            static,
            parameter_bindings=(),
            **keyed,
        )
        is None
    )


def test_mps_static_matrix_cache_is_bounded_lru():
    from flagquantum.simulation.mps.local import _StaticMatrixCache

    cache = _StaticMatrixCache(max_entries=2, max_bytes=4096)
    first_key = ("first",)
    second_key = ("second",)
    third_key = ("third",)
    first = torch.eye(2, dtype=torch.complex64)
    second = torch.eye(2, dtype=torch.complex64)
    third = torch.eye(2, dtype=torch.complex64)
    cache.put(first_key, first, ())
    cache.put(second_key, second, ())
    assert cache.get(first_key) is first

    cache.put(third_key, third, ())

    assert cache.get(second_key) is None
    assert cache.get(first_key) is first
    assert cache.get(third_key) is third
    assert cache.evictions == 1
    assert cache.hits == 3
    assert cache.misses == 1
    assert cache.size_bytes > 0


def test_mps_static_matrix_cache_does_not_store_inference_tensors():
    from flagquantum.simulation.mps.local import _StaticMatrixCache

    cache = _StaticMatrixCache(max_entries=2, max_bytes=4096)
    with torch.inference_mode():
        inference_matrix = torch.eye(2, dtype=torch.complex64)
        cache.put(("inference",), inference_matrix, ())
    assert cache.size_bytes == 0

    normal = torch.eye(2, dtype=torch.complex64)
    with torch.inference_mode():
        cache.put(("mode",), normal, ())
    assert cache.size_bytes == 0


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "1", None])
def test_distributed_forward_rejects_invalid_rebalance_interval(value):
    from flagquantum.runtime.executors.mps import forward as mps_forward

    circuit = fq.Circuit(2)
    with patch.object(torch.distributed, "is_initialized", return_value=True):
        with pytest.raises(
            ValueError, match="rebalance_interval must be a positive integer"
        ):
            mps_forward.execute_torch_distributed_mps_forward(
                circuit,
                rebalance_interval=value,
            )


def test_distributed_correctness_case_matrix_filters_only_too_small_bases():
    from dataclasses import replace

    from benchmarks.mps_forward_distributed_correctness import _build_case_matrix

    two_rank = _build_case_matrix(2)
    four_rank = _build_case_matrix(4)
    two_by_name = {spec.name: spec for spec in two_rank}
    four_by_name = {spec.name: spec for spec in four_rank}

    assert len(two_rank) == 42
    assert len(four_rank) == 33
    assert all(spec.n_qubits >= 4 for spec in four_rank)
    assert set(four_by_name) < set(two_by_name)
    assert len(set(two_by_name) - set(four_by_name)) == 9
    assert all("_n2_" in name for name in set(two_by_name) - set(four_by_name))
    for name, four_spec in four_by_name.items():
        two_spec = two_by_name[name]
        if name == "rebalance_migration_n8_exact":
            assert two_spec.require_rebalance_migration is True
            assert four_spec.require_rebalance_migration is True
            assert two_spec.custom_gates != four_spec.custom_gates
            assert (
                replace(two_spec, custom_gates=four_spec.custom_gates)
                == four_spec
            )
        else:
            assert four_spec == two_spec


def test_distributed_boundary_participation_excludes_non_boundary_ranks():
    from benchmarks.mps_forward_distributed_correctness import (
        _boundary_gate_participation_by_rank,
    )

    circuit = fq.Circuit(8)
    circuit.cx(1, 2)
    circuit.cx(4, 3)
    circuit.cx(6, 7)

    participation = _boundary_gate_participation_by_rank(
        circuit,
        ((0, 1), (2, 3), (4, 5), (6, 7)),
    )

    assert participation == {0: 1, 1: 2, 2: 1, 3: 0}


def test_mps_rebalance_rejects_small_and_non_improving_candidates():
    from flagquantum.runtime.executors.mps.distribution import (
        MPSRebalancePolicy,
        evaluate_mps_rebalance_candidate,
    )

    policy = MPSRebalancePolicy(threshold=1.5)
    ownership = ((0, 1, 2, 3), (4, 5, 6, 7))

    assert (
        evaluate_mps_rebalance_candidate(
            (130, 0, 0, 0, 100, 0, 0, 0),
            ownership,
            2,
            policy,
        )
        is None
    )
    non_improving_sizes = (
        32,
        128,
        512,
        2048,
        8192,
        8192,
        2048,
        2048,
        2048,
        2048,
        2048,
        2048,
        2048,
        512,
        128,
        32,
    )
    assert (
        evaluate_mps_rebalance_candidate(
            non_improving_sizes,
            ((0, 1, 2, 3, 4, 5, 6, 7), (8, 9, 10, 11, 12, 13, 14, 15)),
            2,
            policy,
        )
        is None
    )


def test_mps_rebalance_accepts_materially_better_candidate():
    from flagquantum.runtime.executors.mps.distribution import (
        MPSRebalancePolicy,
        evaluate_mps_rebalance_candidate,
        mps_rank_load_ratio,
    )

    sizes = (32, 32, 16, 16, 16, 16, 16, 16)
    ownership = ((0, 1, 2, 3), (4, 5, 6, 7))
    candidate = evaluate_mps_rebalance_candidate(
        sizes,
        ownership,
        2,
        MPSRebalancePolicy(threshold=1.5),
    )

    assert candidate is not None
    assert candidate.current_ratio == 1.5
    assert candidate.candidate_ratio == 1.0
    assert candidate.ownership == ((0, 1, 2), (3, 4, 5, 6, 7))
    assert (
        mps_rank_load_ratio(sizes, candidate.ownership)
        == candidate.candidate_ratio
    )


def test_mps_initial_and_weighted_ownership_support_four_ranks():
    from flagquantum.runtime.executors.mps.state import (
        _weighted_ownership,
        initial_mps_ownership,
        validate_mps_ownership,
    )

    initial = initial_mps_ownership(8, 4)
    assert initial == ((0, 1), (2, 3), (4, 5), (6, 7))
    assert all(initial)
    assert validate_mps_ownership(initial, 8, 4) == initial

    weighted = _weighted_ownership(
        (30, 30, 30, 30, 10, 10, 10, 10),
        4,
    )
    assert weighted == ((0,), (1,), (2, 3), (4, 5, 6, 7))
    assert validate_mps_ownership(weighted, 8, 4) == weighted


def test_mps_rebalance_improves_four_rank_load_partition():
    from flagquantum.runtime.executors.mps.distribution import (
        MPSRebalancePolicy,
        evaluate_mps_rebalance_candidate,
    )

    ownership = ((0, 1), (2, 3), (4, 5), (6, 7))
    sizes = (30, 30, 30, 30, 10, 10, 10, 10)
    candidate = evaluate_mps_rebalance_candidate(
        sizes,
        ownership,
        4,
        MPSRebalancePolicy(threshold=1.5),
    )

    assert candidate is not None
    assert candidate.current_rank_bytes == (60, 60, 20, 20)
    assert candidate.current_ratio == 3.0
    assert candidate.ownership == ((0,), (1,), (2, 3), (4, 5, 6, 7))
    assert candidate.candidate_rank_bytes == (30, 30, 60, 40)
    assert candidate.candidate_ratio == 2.0


def test_mps_rebalance_confirms_three_matching_candidates_and_cools_down():
    from flagquantum.runtime.executors.mps.distribution import (
        MPSRebalanceController,
        MPSRebalancePolicy,
    )

    controller = MPSRebalanceController(
        MPSRebalancePolicy(
            threshold=1.5,
            minimum_interval=1,
            confirmation_observations=3,
            cooldown_two_site_gates=8,
        )
    )
    ownership = ((0, 1, 2, 3), (4, 5, 6, 7))
    sizes = (
        (32, 32, 16, 16, 16, 16, 16, 16),
        (32, 64, 32, 16, 16, 16, 16, 16),
        (32, 64, 64, 32, 16, 16, 16, 16),
        (32, 64, 64, 32, 16, 16, 16, 16),
    )

    first = controller.observe_check(1, sizes[0], ownership, 2)
    second = controller.observe_check(2, sizes[1], ownership, 2)
    third = controller.observe_check(3, sizes[2], ownership, 2)
    fourth = controller.observe_check(4, sizes[3], ownership, 2)

    assert first.migration_ownership is None
    assert first.confirmation_count == 1
    assert second.confirmation_count == 1
    assert third.confirmation_count == 2
    assert fourth.confirmation_count == 3
    assert fourth.migration_ownership == (
        (0, 1),
        (2, 3, 4, 5, 6, 7),
    )
    assert controller.check_count == 4
    assert controller.pending_ownership is None
    assert not controller.should_check(12)
    assert controller.should_check(13)


def test_mps_rebalance_candidate_change_resets_confirmation():
    from flagquantum.runtime.executors.mps.distribution import (
        MPSRebalanceController,
        MPSRebalancePolicy,
    )

    controller = MPSRebalanceController(MPSRebalancePolicy(threshold=1.5))
    ownership = ((0, 1, 2, 3), (4, 5, 6, 7))

    first = controller.observe_check(
        1,
        (32, 32, 16, 16, 16, 16, 16, 16),
        ownership,
        2,
    )
    changed = controller.observe_check(
        2,
        (32, 64, 32, 16, 16, 16, 16, 16),
        ownership,
        2,
    )
    repeated = controller.observe_check(
        3,
        (32, 64, 32, 16, 16, 16, 16, 16),
        ownership,
        2,
    )

    assert first.candidate is not None
    assert changed.candidate is not None
    assert first.candidate.ownership != changed.candidate.ownership
    assert changed.confirmation_count == 1
    assert repeated.confirmation_count == 2
    assert repeated.migration_ownership is None


def test_mps_rebalance_backoff_caps_at_32_two_site_gates():
    from flagquantum.runtime.executors.mps.distribution import (
        MPSRebalanceController,
        MPSRebalancePolicy,
    )

    controller = MPSRebalanceController(MPSRebalancePolicy(threshold=1.5))
    ownership = ((0, 1), (2, 3))
    gate = 1
    checked_gates = []
    while controller.should_check(gate):
        checked_gates.append(gate)
        outcome = controller.observe_check(
            gate,
            (1, 1, 1, 1),
            ownership,
            2,
        )
        assert outcome.migration_ownership is None
        gate = controller.next_check_gate
        if len(checked_gates) == 7:
            break

    assert checked_gates == [1, 3, 7, 15, 31, 63, 95]
    assert controller.current_interval == 32
    assert controller.next_check_gate == 127


def test_distributed_gate_matrix_for_forward_reuses_static_cache():
    from flagquantum.runtime.executors.mps.forward import _gate_matrix_for_forward
    from flagquantum.simulation.mps.local import _StaticMatrixCache

    instruction = Instruction("ry", (0,), params={"theta": 0.37})
    cache = _StaticMatrixCache()
    options = dict(
        bsz=1,
        device=torch.device("cpu"),
        dtype=torch.complex64,
        parameter_bindings=None,
        matrix_cache=cache,
    )

    first = _gate_matrix_for_forward(instruction, **options)
    second = _gate_matrix_for_forward(instruction, **options)

    assert cache.misses == 1
    assert cache.hits == 1
    assert first.data_ptr() == second.data_ptr()
    torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)


def test_distributed_gate_matrix_for_forward_bypasses_parameter_bound_cache():
    from flagquantum.runtime.executors.mps.forward import _gate_matrix_for_forward
    from flagquantum.simulation.mps.local import _StaticMatrixCache

    instruction = Instruction("ry", (0,), params={"theta": 0.37})
    cache = _StaticMatrixCache()
    options = dict(
        bsz=1,
        device=torch.device("cpu"),
        dtype=torch.complex64,
        parameter_bindings=(),
        matrix_cache=cache,
    )

    first = _gate_matrix_for_forward(instruction, **options)
    second = _gate_matrix_for_forward(instruction, **options)

    assert cache.hits == 0
    assert cache.misses == 0
    assert cache.size_bytes == 0
    torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)


def test_distributed_matrix_cache_is_scoped_to_program_signature():
    from flagquantum.simulation.mps.local import (
        _StaticMatrixCache,
        _matrix_cache_for_program,
    )

    programs = {}
    first = _matrix_cache_for_program(programs, ("distributed_forward", 1, 2))
    second = _matrix_cache_for_program(programs, ("distributed_forward", 1, 2))
    other = _matrix_cache_for_program(programs, ("distributed_forward", 1, 4))

    assert isinstance(first, _StaticMatrixCache)
    assert first is second
    assert other is not first
    assert len(programs) == 2


def _transport_plan_entry_metadata(**overrides):
    metadata = {
        "instruction_index": 3,
        "left_rank": 0,
        "right_rank": 1,
        "left_wire": 1,
        "right_wire": 2,
        "request_shape": [1, 1, 2, 1],
        "response_shape": [1, 2, 2, 1],
    }
    metadata.update(overrides)
    return metadata


def test_forward_transport_plan_merges_matching_rank_observations():
    from flagquantum.runtime.executors.mps.transport import (
        _merge_forward_transport_observations,
    )

    observation = _transport_plan_entry_metadata()
    plan, reason = _merge_forward_transport_observations(
        ((observation,), (dict(observation),)),
        signature=("transport", 4),
        world_size=2,
        n_qubits=4,
    )

    assert reason is None
    assert plan is not None
    assert plan.signature == ("transport", 4)
    entry = plan.entry_for(3)
    assert entry is not None
    assert entry.request_shape == (1, 1, 2, 1)
    assert entry.response_shape == (1, 2, 2, 1)
    assert plan.entry_for(4) is None
    with pytest.raises(TypeError):
        plan._entries_by_index[4] = entry


def test_forward_transport_plan_merges_four_rank_boundary_observations():
    from flagquantum.runtime.executors.mps.transport import (
        _merge_forward_transport_observations,
    )

    observation = _transport_plan_entry_metadata()
    plan, reason = _merge_forward_transport_observations(
        (
            [observation],
            [dict(observation)],
            [],
            [],
        ),
        signature=("transport", 8),
        world_size=4,
        n_qubits=8,
    )

    assert reason is None
    assert plan is not None
    assert plan.entry_for(3) is not None

    rejected_plan, rejected_reason = _merge_forward_transport_observations(
        (
            [observation],
            [dict(observation)],
            [dict(observation)],
            [],
        ),
        signature=("transport", 8),
        world_size=4,
        n_qubits=8,
    )
    assert rejected_plan is None
    assert rejected_reason is not None
    assert "rank 2 reported instruction 3" in rejected_reason


def test_forward_transport_plan_rejects_duplicate_instruction_entries():
    from flagquantum.runtime.executors.mps.transport import (
        ForwardTransportPlan,
        ForwardTransportPlanEntry,
    )

    entry = ForwardTransportPlanEntry(**{
        **_transport_plan_entry_metadata(),
        "request_shape": (1, 1, 2, 1),
        "response_shape": (1, 2, 2, 1),
    })

    with pytest.raises(ValueError, match="duplicate instruction index 3"):
        ForwardTransportPlan(("transport", 4), (entry, entry))


@pytest.mark.parametrize(
    "left_observation,right_observation",
    [
        (
            _transport_plan_entry_metadata(),
            _transport_plan_entry_metadata(response_shape=[1, 3, 2, 1]),
        ),
        (
            _transport_plan_entry_metadata(),
            _transport_plan_entry_metadata(right_wire=3),
        ),
        (
            _transport_plan_entry_metadata(),
            (),
        ),
        (
            _transport_plan_entry_metadata(left_rank=2, right_rank=1),
            _transport_plan_entry_metadata(left_rank=2, right_rank=1),
        ),
        (
            _transport_plan_entry_metadata(left_wire=0, right_wire=2),
            _transport_plan_entry_metadata(left_wire=0, right_wire=2),
        ),
        (
            _transport_plan_entry_metadata(unexpected=True),
            _transport_plan_entry_metadata(unexpected=True),
        ),
    ],
)
def test_forward_transport_plan_rejects_inconsistent_observations(
    left_observation,
    right_observation,
):
    from flagquantum.runtime.executors.mps.transport import (
        _merge_forward_transport_observations,
    )

    plan, reason = _merge_forward_transport_observations(
        ((left_observation,), (right_observation,)),
        signature=("transport", 4),
        world_size=2,
        n_qubits=4,
    )

    assert plan is None
    assert reason is not None


def test_send_tensor_payload_p2p_rejects_shape_mismatch_before_transport():
    from flagquantum.runtime.executors.mps import transport as mps_transport

    tensor = torch.ones((1, 1, 2, 1), dtype=torch.complex64)
    with patch.object(mps_transport, "_run_batched_p2p") as run_p2p:
        with pytest.raises(RuntimeError, match="shape mismatch before send"):
            mps_transport._send_tensor_payload_p2p(
                tensor,
                dst=1,
                expected_shape=(1, 2, 2, 1),
                diagnostic="test_shape_mismatch",
            )

    run_p2p.assert_not_called()
    assert mps_transport.mps_p2p_stats()["payload_only_message_count"] == 0


def test_send_tensor_payload_p2p_counts_payload_without_descriptor():
    from flagquantum.runtime.executors.mps import transport as mps_transport

    mps_transport.reset_mps_p2p_stats()
    tensor = torch.ones((1, 1, 2, 1), dtype=torch.complex64)
    with (
        patch.object(
            mps_transport.dist,
            "P2POp",
            side_effect=lambda *args, **kwargs: object(),
        ),
        patch.object(mps_transport, "_run_batched_p2p") as run_p2p,
    ):
        mps_transport._send_tensor_payload_p2p(
            tensor,
            dst=1,
            expected_shape=(1, 1, 2, 1),
            diagnostic="test_payload",
        )

    assert run_p2p.call_count == 1
    stats = mps_transport.mps_p2p_stats()
    assert stats["payload_only_message_count"] == 1
    assert stats["descriptor_message_count"] == 0
    assert stats["logical_tensor_count"] == 1
    assert stats["logical_payload_bytes"] == tensor.numel() * tensor.element_size()


def test_hot_rank_boundary_gate_uses_payload_only_without_descriptor(monkeypatch):
    from flagquantum.runtime.executors.mps import distribution as mps_distribution
    from flagquantum.runtime.executors.mps.state import (
        RankOwnedMPSState,
        initial_mps_ownership,
    )
    from flagquantum.runtime.executors.mps.transport import (
        ForwardTransportPlanEntry,
    )
    from flagquantum.simulation.mps.models import MPSConfig

    payload_calls = []

    def fake_send_payload(
        tensor, *, dst, expected_shape, diagnostic
    ):
        payload_calls.append(
            ("send", tuple(tensor.shape), dst, tuple(expected_shape), diagnostic)
        )

    def fake_recv_payload(*, src, reference, expected_shape, diagnostic):
        payload_calls.append(
            ("recv", src, tuple(expected_shape), diagnostic)
        )
        return torch.full(
            tuple(expected_shape),
            2.0,
            dtype=reference.dtype,
            device=reference.device,
        )

    def forbidden_descriptor(*args, **kwargs):
        raise AssertionError("hot path used a descriptor exchange")

    monkeypatch.setattr(
        mps_distribution, "_send_tensor_payload_p2p", fake_send_payload
    )
    monkeypatch.setattr(
        mps_distribution, "_recv_tensor_payload_p2p", fake_recv_payload
    )
    monkeypatch.setattr(
        mps_distribution, "_send_tensor_p2p", forbidden_descriptor
    )
    monkeypatch.setattr(
        mps_distribution, "_recv_tensor_p2p", forbidden_descriptor
    )

    ownership = initial_mps_ownership(4, 2)
    state = RankOwnedMPSState(
        n_qubits=4,
        bsz=1,
        rank=1,
        world_size=2,
        config=MPSConfig(),
        local_tensors={
            2: torch.ones((1, 1, 2, 1), dtype=torch.complex64),
            3: torch.ones((1, 1, 2, 1), dtype=torch.complex64),
        },
        ownership=ownership,
    )
    entry = ForwardTransportPlanEntry(
        instruction_index=7,
        left_rank=0,
        right_rank=1,
        left_wire=1,
        right_wire=2,
        request_shape=(1, 1, 2, 1),
        response_shape=(1, 2, 2, 1),
    )

    messages, sent_bytes, record = mps_distribution.apply_rank_boundary_gate(
        state,
        Instruction("cx", (1, 2)),
        torch.eye(2, dtype=torch.complex64).reshape(1, 2, 2),
        instruction_index=7,
        transport_plan_entry=entry,
    )

    assert messages == 2
    assert sent_bytes > 0
    assert record is None
    assert [call[0] for call in payload_calls] == ["send", "recv"]
    assert payload_calls[0][2:] == (
        0,
        (1, 1, 2, 1),
        payload_calls[0][4],
    )
    assert payload_calls[1][1:] == (
        0,
        (1, 2, 2, 1),
        payload_calls[1][3],
    )
    assert tuple(state.local_tensors[2].shape) == (1, 2, 2, 1)


def test_cold_rank_boundary_gate_records_one_shared_observation(monkeypatch):
    from flagquantum.runtime.executors.mps import distribution as mps_distribution
    from flagquantum.runtime.executors.mps.state import (
        RankOwnedMPSState,
        initial_mps_ownership,
    )
    from flagquantum.simulation.mps.models import MPSConfig

    calls = []

    def fake_recv(*, src, reference, sequence=None):
        calls.append(("recv", src, sequence))
        return torch.ones((1, 1, 2, 1), dtype=reference.dtype)

    def fake_send(tensor, *, dst, sequence=None):
        calls.append(("send", dst, tuple(tensor.shape), sequence))

    def fake_apply(left, right, matrix, config, *, reverse):
        assert reverse is False
        return (
            left.clone(),
            torch.ones((1, 2, 2, 1), dtype=left.dtype),
            {"discarded_weight": 0.0, "method": "patched"},
        )

    def forbidden_payload(*args, **kwargs):
        raise AssertionError("cold path used payload-only transport")

    monkeypatch.setattr(mps_distribution, "_recv_tensor_p2p", fake_recv)
    monkeypatch.setattr(mps_distribution, "_send_tensor_p2p", fake_send)
    monkeypatch.setattr(
        mps_distribution, "_apply_two_mps_tensors_with_info", fake_apply
    )
    monkeypatch.setattr(
        mps_distribution, "_send_tensor_payload_p2p", forbidden_payload
    )
    monkeypatch.setattr(
        mps_distribution, "_recv_tensor_payload_p2p", forbidden_payload
    )

    state = RankOwnedMPSState(
        n_qubits=4,
        bsz=1,
        rank=0,
        world_size=2,
        config=MPSConfig(),
        local_tensors={
            0: torch.ones((1, 1, 2, 1), dtype=torch.complex64),
            1: torch.ones((1, 1, 2, 1), dtype=torch.complex64),
        },
        ownership=initial_mps_ownership(4, 2),
    )
    observations = []

    messages, sent_bytes, record = mps_distribution.apply_rank_boundary_gate(
        state,
        Instruction("cx", (1, 2)),
        torch.eye(2, dtype=torch.complex64).reshape(1, 2, 2),
        instruction_index=5,
        transport_observations=observations,
    )

    assert messages == 2
    assert sent_bytes > 0
    assert record is not None
    assert [call[0] for call in calls] == ["recv", "send"]
    assert observations == [
        _transport_plan_entry_metadata(
            instruction_index=5,
            request_shape=[1, 1, 2, 1],
            response_shape=[1, 2, 2, 1],
        )
    ]


def test_rank_boundary_gate_rejects_plan_mismatch_before_p2p(monkeypatch):
    from flagquantum.runtime.executors.mps import distribution as mps_distribution
    from flagquantum.runtime.executors.mps.state import (
        RankOwnedMPSState,
        initial_mps_ownership,
    )
    from flagquantum.runtime.executors.mps.transport import (
        ForwardTransportPlanEntry,
    )
    from flagquantum.simulation.mps.models import MPSConfig

    def forbidden_p2p(*args, **kwargs):
        raise AssertionError("mismatched plan reached P2P")

    for name in (
        "_send_tensor_payload_p2p",
        "_recv_tensor_payload_p2p",
        "_send_tensor_p2p",
        "_recv_tensor_p2p",
    ):
        monkeypatch.setattr(mps_distribution, name, forbidden_p2p)

    state = RankOwnedMPSState(
        n_qubits=4,
        bsz=1,
        rank=1,
        world_size=2,
        config=MPSConfig(),
        local_tensors={
            2: torch.ones((1, 1, 2, 1), dtype=torch.complex64),
            3: torch.ones((1, 1, 2, 1), dtype=torch.complex64),
        },
        ownership=initial_mps_ownership(4, 2),
    )
    entry = ForwardTransportPlanEntry(
        instruction_index=0,
        left_rank=0,
        right_rank=1,
        left_wire=0,
        right_wire=1,
        request_shape=(1, 1, 2, 1),
        response_shape=(1, 2, 2, 1),
    )
    matrix = torch.eye(2, dtype=torch.complex64).reshape(1, 2, 2)

    with pytest.raises(RuntimeError, match="plan mismatch before P2P"):
        mps_distribution.apply_rank_boundary_gate(
            state,
            Instruction("cx", (1, 2)),
            matrix,
            instruction_index=0,
            transport_plan_entry=entry,
        )
    with pytest.raises(ValueError, match="cannot use a hot transport plan"):
        mps_distribution.apply_rank_boundary_gate(
            state,
            Instruction("cx", (1, 2)),
            matrix,
            instruction_index=0,
            transport_plan_entry=ForwardTransportPlanEntry(
                instruction_index=0,
                left_rank=0,
                right_rank=1,
                left_wire=1,
                right_wire=2,
                request_shape=(1, 1, 2, 1),
                response_shape=(1, 2, 2, 1),
            ),
            transport_observations=[],
        )


def test_forward_transport_plan_commit_and_rebalance_rejection():
    from flagquantum.runtime.executors.mps import transport as mps_transport

    mps_transport.reset_mps_p2p_stats()
    cache = {}
    key = ("mps_forward_transport_plans", ("transport", 4))
    observation = _transport_plan_entry_metadata()
    cache[key] = object()

    rejected = mps_transport._commit_forward_transport_plan(
        cache,
        key,
        signature=("transport", 4),
        rank_observations=([observation], [dict(observation)]),
        world_size=2,
        n_qubits=4,
        rebalanced=True,
    )

    assert rejected is None
    assert key not in cache
    stats = mps_transport.mps_p2p_stats()
    assert stats["transport_plan_rejections"] == 1
    assert stats["transport_plan_commits"] == 0

    committed = mps_transport._commit_forward_transport_plan(
        cache,
        key,
        signature=("transport", 4),
        rank_observations=([observation], [dict(observation)]),
        world_size=2,
        n_qubits=4,
        rebalanced=False,
    )

    assert committed is not None
    assert cache[key] is committed
    assert mps_transport.mps_p2p_stats()["transport_plan_commits"] == 1


def test_forward_transport_plan_cache_stats_ignore_other_caches():
    from flagquantum.runtime.executors.mps.transport import (
        ForwardTransportPlan,
        ForwardTransportPlanEntry,
        mps_forward_transport_plan_cache_stats,
    )

    entry = ForwardTransportPlanEntry(
        instruction_index=3,
        left_rank=0,
        right_rank=1,
        left_wire=1,
        right_wire=2,
        request_shape=(1, 1, 2, 1),
        response_shape=(1, 2, 2, 1),
    )
    plan = ForwardTransportPlan(("transport", 4), (entry,))
    programs = {
        ("mps_forward_transport_plans", ("transport", 4)): plan,
        ("mps_forward_transport_plans", ("invalid",)): object(),
        ("mps_reverse_transport_plans", ("transport", 4)): plan,
        ("mps_static_descriptors", 1): object(),
    }

    assert mps_forward_transport_plan_cache_stats(programs) == {
        "plan_count": 1,
        "entry_count": 1,
    }
    assert mps_forward_transport_plan_cache_stats(None) == {
        "plan_count": 0,
        "entry_count": 0,
    }


def _run_fake_distributed_forward(
    monkeypatch,
    circuit,
    *,
    world_size=2,
    **kwargs,
):
    from flagquantum.runtime.executors.mps import forward as mps_forward
    from flagquantum.runtime.executors.mps.canonicalization import (
        MPSCanonicalizationMetrics,
    )

    metrics = MPSCanonicalizationMetrics(
        center=1,
        residual=0.0,
        state_norms=(1.0,),
        messages_by_rank=(0,) * world_size,
        bytes_by_rank=(0,) * world_size,
        temporary_bytes_by_rank=(0,) * world_size,
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "get_world_size",
        lambda: world_size,
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "gloo")
    monkeypatch.setattr(
        mps_forward._placement, "resolve_local_world_size", lambda world: 1
    )
    monkeypatch.setattr(
        mps_forward, "canonicalize_rank_owned_mps", lambda *a, **k: metrics
    )
    monkeypatch.setattr(
        mps_forward, "global_mps_bond_dimensions", lambda state: (1, 1, 1)
    )

    def fake_all_gather_json(value):
        if value and all(
            isinstance(entry, dict)
            and {"left_rank", "right_rank"} <= set(entry)
            for entry in value
        ):
            rank_observations = [[] for _ in range(world_size)]
            for entry in value:
                for observer_rank in (
                    int(entry["left_rank"]),
                    int(entry["right_rank"]),
                ):
                    rank_observations[observer_rank].append(dict(entry))
            return tuple(rank_observations)
        return tuple(value for _ in range(world_size))

    monkeypatch.setattr(
        mps_forward,
        "all_gather_json",
        fake_all_gather_json,
    )

    def fake_all_gather(outputs, value):
        for output in outputs:
            output.copy_(value)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    return mps_forward.execute_torch_distributed_mps_forward(
        circuit,
        device=torch.device("cpu"),
        dtype=torch.complex64,
        **kwargs,
    )


def _run_fake_two_rank_forward(monkeypatch, circuit, **kwargs):
    return _run_fake_distributed_forward(
        monkeypatch,
        circuit,
        world_size=2,
        **kwargs,
    )


def test_distributed_forward_transport_signature_includes_rebalance_policy():
    from flagquantum.runtime.executors.mps.forward import (
        _forward_transport_signature,
    )

    signature = _forward_transport_signature(
        n_qubits=4,
        bsz=1,
        device=torch.device("cpu"),
        dtype=torch.complex64,
        max_bond=4,
        cutoff=0.0,
        world_size=2,
        backend="gloo",
        rebalance_threshold=1.5,
        rebalance_interval=1,
        rebalance_policy_version="mps_rebalance_policy_v2",
        compile_site_kernels=False,
        instruction_count=3,
    )

    assert signature[-3] == "mps_rebalance_policy_v2"


def test_distributed_forward_commits_stable_plan_and_hits_it_hot(monkeypatch):
    from flagquantum.runtime.executors.mps import distribution as mps_distribution
    from flagquantum.runtime.executors.mps import forward as mps_forward
    from flagquantum.runtime.executors.mps.transport import (
        mps_forward_transport_plan_cache_stats,
        mps_p2p_stats,
        reset_mps_p2p_stats,
    )

    circuit = fq.Circuit(4, dtype=torch.complex64).rxx(
        1, 2, theta=0.37
    )

    def fake_boundary_gate(
        state,
        instruction,
        matrix,
        *,
        instruction_index=None,
        transport_plan_entry=None,
        transport_observations=None,
    ):
        del state, instruction, matrix, transport_plan_entry
        if transport_observations is not None:
            transport_observations.append(
                {
                    "instruction_index": int(instruction_index),
                    "left_rank": 0,
                    "right_rank": 1,
                    "left_wire": 1,
                    "right_wire": 2,
                    "request_shape": [1, 1, 2, 1],
                    "response_shape": [1, 1, 2, 1],
                }
            )
        return 2, 0, None

    monkeypatch.setattr(
        mps_forward,
        "apply_rank_boundary_gate",
        fake_boundary_gate,
    )
    monkeypatch.setattr(
        mps_distribution,
        "global_mps_tensor_bytes",
        lambda state: (1,) * state.n_qubits,
    )

    reset_mps_p2p_stats()
    cold = _run_fake_two_rank_forward(monkeypatch, circuit)
    cold_p2p = mps_p2p_stats()
    assert cold.rebalance_count == 0
    assert cold.rebalance_check_count == 1
    assert cold.rebalance_policy is not None
    assert cold.rebalance_policy.version == "mps_rebalance_policy_v2"
    assert cold_p2p["transport_plan_misses"] == 1
    assert cold_p2p["transport_plan_commits"] == 1
    assert mps_forward_transport_plan_cache_stats(
        circuit._backend_programs
    ) == {"plan_count": 1, "entry_count": 1}

    reset_mps_p2p_stats()
    hot = _run_fake_two_rank_forward(monkeypatch, circuit)
    hot_p2p = mps_p2p_stats()
    assert hot.rebalance_count == 0
    assert hot.rebalance_check_count == 1
    assert hot_p2p["transport_plan_hits"] == 1
    assert hot_p2p["transport_plan_misses"] == 0
    assert hot_p2p["transport_plan_commits"] == 0
    assert hot_p2p["transport_plan_rejections"] == 0


def test_distributed_forward_four_rank_commits_plan_and_hits_it_hot(monkeypatch):
    from flagquantum.runtime.executors.mps import distribution as mps_distribution
    from flagquantum.runtime.executors.mps import forward as mps_forward
    from flagquantum.runtime.executors.mps.transport import (
        mps_forward_transport_plan_cache_stats,
        mps_p2p_stats,
        reset_mps_p2p_stats,
    )

    circuit = fq.Circuit(8, dtype=torch.complex64).rxx(
        1, 2, theta=0.37
    )

    def fake_boundary_gate(
        state,
        instruction,
        matrix,
        *,
        instruction_index=None,
        transport_plan_entry=None,
        transport_observations=None,
    ):
        del state, instruction, matrix, transport_plan_entry
        if transport_observations is not None:
            transport_observations.append(
                {
                    "instruction_index": int(instruction_index),
                    "left_rank": 0,
                    "right_rank": 1,
                    "left_wire": 1,
                    "right_wire": 2,
                    "request_shape": [1, 1, 2, 1],
                    "response_shape": [1, 1, 2, 1],
                }
            )
        return 2, 0, None

    monkeypatch.setattr(
        mps_forward,
        "apply_rank_boundary_gate",
        fake_boundary_gate,
    )
    monkeypatch.setattr(
        mps_distribution,
        "global_mps_tensor_bytes",
        lambda state: (1,) * state.n_qubits,
    )

    reset_mps_p2p_stats()
    cold = _run_fake_distributed_forward(
        monkeypatch,
        circuit,
        world_size=4,
    )
    cold_p2p = mps_p2p_stats()
    assert cold.shard_state.ownership == (
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
    )
    assert cold.rebalance_count == 0
    assert cold.rebalance_check_count == 1
    assert cold_p2p["transport_plan_misses"] == 1
    assert cold_p2p["transport_plan_commits"] == 1
    assert mps_forward_transport_plan_cache_stats(
        circuit._backend_programs
    ) == {"plan_count": 1, "entry_count": 1}

    reset_mps_p2p_stats()
    hot = _run_fake_distributed_forward(
        monkeypatch,
        circuit,
        world_size=4,
    )
    hot_p2p = mps_p2p_stats()
    assert hot.rebalance_count == 0
    assert hot.rebalance_check_count == 1
    assert hot_p2p["transport_plan_hits"] == 1
    assert hot_p2p["transport_plan_misses"] == 0
    assert hot_p2p["transport_plan_commits"] == 0
    assert hot_p2p["transport_plan_rejections"] == 0


def test_distributed_forward_migration_invalidates_cached_transport_plan(
    monkeypatch,
):
    from flagquantum.runtime.executors.mps import distribution as mps_distribution
    from flagquantum.runtime.executors.mps import forward as mps_forward
    from flagquantum.runtime.executors.mps.transport import (
        mps_forward_transport_plan_cache_stats,
        mps_p2p_stats,
        reset_mps_p2p_stats,
    )

    circuit = (
        fq.Circuit(4, dtype=torch.complex64)
        .rxx(1, 2, theta=0.11)
        .rxx(1, 2, theta=0.13)
        .rxx(1, 2, theta=0.17)
    )

    def fake_boundary_gate(
        state,
        instruction,
        matrix,
        *,
        instruction_index=None,
        transport_plan_entry=None,
        transport_observations=None,
    ):
        del state, instruction, matrix, transport_plan_entry
        if transport_observations is not None:
            transport_observations.append(
                {
                    "instruction_index": int(instruction_index),
                    "left_rank": 0,
                    "right_rank": 1,
                    "left_wire": 1,
                    "right_wire": 2,
                    "request_shape": [1, 1, 2, 1],
                    "response_shape": [1, 1, 2, 1],
                }
            )
        return 2, 0, None

    migrations = []

    def fake_migrate(state, ownership):
        migrations.append(ownership)
        state.ownership = ownership
        return 1, 0

    monkeypatch.setattr(
        mps_forward,
        "apply_rank_boundary_gate",
        fake_boundary_gate,
    )
    monkeypatch.setattr(
        mps_distribution,
        "migrate_mps_partitions",
        fake_migrate,
    )
    monkeypatch.setattr(
        mps_distribution,
        "global_mps_tensor_bytes",
        lambda state: (1,) * state.n_qubits,
    )

    reset_mps_p2p_stats()
    _run_fake_two_rank_forward(monkeypatch, circuit)
    assert mps_forward_transport_plan_cache_stats(
        circuit._backend_programs
    ) == {"plan_count": 1, "entry_count": 3}

    monkeypatch.setattr(
        mps_distribution,
        "global_mps_tensor_bytes",
        lambda state: (100, 100, 1, 1),
    )
    reset_mps_p2p_stats()
    migrated = _run_fake_two_rank_forward(monkeypatch, circuit)
    p2p = mps_p2p_stats()

    assert migrations == [((0,), (1, 2, 3))]
    assert migrated.rebalance_count == 1
    assert migrated.rebalance_check_count == 3
    assert p2p["transport_plan_hits"] == 3
    assert p2p["transport_plan_rejections"] == 1
    assert mps_forward_transport_plan_cache_stats(
        circuit._backend_programs
    ) == {"plan_count": 0, "entry_count": 0}


def test_distributed_forward_continues_cold_after_mid_circuit_migration(
    monkeypatch,
):
    from flagquantum.runtime.executors.mps import distribution as mps_distribution
    from flagquantum.runtime.executors.mps import forward as mps_forward
    from flagquantum.runtime.executors.mps.transport import (
        mps_forward_transport_plan_cache_stats,
        mps_p2p_stats,
        reset_mps_p2p_stats,
    )

    circuit = (
        fq.Circuit(4, dtype=torch.complex64)
        .rxx(1, 2, theta=0.11)
        .rxx(1, 2, theta=0.13)
        .rxx(1, 2, theta=0.17)
        .rxx(0, 1, theta=0.19)
    )

    def fake_boundary_gate(
        state,
        instruction,
        matrix,
        *,
        instruction_index=None,
        transport_plan_entry=None,
        transport_observations=None,
    ):
        del state, instruction, matrix, transport_plan_entry
        if transport_observations is not None:
            transport_observations.append(
                {
                    "instruction_index": int(instruction_index),
                    "left_rank": 0,
                    "right_rank": 1,
                    "left_wire": 1,
                    "right_wire": 2,
                    "request_shape": [1, 1, 2, 1],
                    "response_shape": [1, 1, 2, 1],
                }
            )
        return 2, 0, None

    def fake_migrate(state, ownership):
        state.ownership = ownership
        return 1, 0

    monkeypatch.setattr(
        mps_forward,
        "apply_rank_boundary_gate",
        fake_boundary_gate,
    )
    monkeypatch.setattr(
        mps_distribution,
        "migrate_mps_partitions",
        fake_migrate,
    )
    monkeypatch.setattr(
        mps_distribution,
        "global_mps_tensor_bytes",
        lambda state: (1,) * state.n_qubits,
    )

    reset_mps_p2p_stats()
    _run_fake_two_rank_forward(monkeypatch, circuit)
    assert mps_forward_transport_plan_cache_stats(
        circuit._backend_programs
    ) == {"plan_count": 1, "entry_count": 3}

    monkeypatch.setattr(
        mps_distribution,
        "global_mps_tensor_bytes",
        lambda state: (100, 100, 1, 1),
    )
    reset_mps_p2p_stats()
    migrated = _run_fake_two_rank_forward(monkeypatch, circuit)
    p2p = mps_p2p_stats()

    assert migrated.partition_history[-1] == ((0,), (1, 2, 3))
    assert migrated.boundary_gate_count == 4
    assert migrated.rebalance_count == 1
    assert migrated.rebalance_check_count == 3
    assert p2p["transport_plan_hits"] == 3
    assert p2p["transport_plan_misses"] == 1
    assert p2p["transport_plan_rejections"] == 1
    assert mps_forward_transport_plan_cache_stats(
        circuit._backend_programs
    ) == {"plan_count": 0, "entry_count": 0}


def test_distributed_forward_infinite_threshold_skips_footprint_collective(
    monkeypatch,
):
    from flagquantum.runtime.executors.mps import distribution as mps_distribution
    from flagquantum.runtime.executors.mps import forward as mps_forward

    circuit = fq.Circuit(4, dtype=torch.complex64).rxx(
        1, 2, theta=0.37
    )

    def fake_boundary_gate(
        state,
        instruction,
        matrix,
        *,
        instruction_index=None,
        transport_plan_entry=None,
        transport_observations=None,
    ):
        del state, instruction, matrix, instruction_index
        del transport_plan_entry, transport_observations
        return 2, 0, None

    def unexpected_footprint_collective(state):
        raise AssertionError(
            f"unexpected footprint collective for rank {state.rank}"
        )

    monkeypatch.setattr(
        mps_forward,
        "apply_rank_boundary_gate",
        fake_boundary_gate,
    )
    monkeypatch.setattr(
        mps_distribution,
        "global_mps_tensor_bytes",
        unexpected_footprint_collective,
    )

    result = _run_fake_two_rank_forward(
        monkeypatch,
        circuit,
        rebalance_threshold=float("inf"),
    )

    assert result.rebalance_count == 0
    assert result.rebalance_check_count == 0
    assert result.rebalance_policy is not None
    assert result.rebalance_policy.metadata()["threshold"] == "inf"


def test_distributed_forward_persists_plan_only_for_static_circuit(
    monkeypatch,
):
    from flagquantum.runtime.builder_compilation import BuilderBindings
    from flagquantum.runtime.executors.mps.transport import (
        mps_forward_transport_plan_cache_stats,
    )

    circuit = fq.Circuit(2, dtype=torch.complex64).h(0)
    _run_fake_two_rank_forward(monkeypatch, circuit)
    assert mps_forward_transport_plan_cache_stats(
        circuit._backend_programs
    ) == {"plan_count": 1, "entry_count": 0}

    bound = fq.Circuit(2, dtype=torch.complex64).h(0)
    bindings = BuilderBindings()
    bindings.bind(())
    bound._parameter_bindings = bindings
    _run_fake_two_rank_forward(monkeypatch, bound)
    assert mps_forward_transport_plan_cache_stats(
        bound._backend_programs
    ) == {"plan_count": 0, "entry_count": 0}

    raw = fq.Circuit(2, dtype=torch.complex64).h(0).to_ir()
    _run_fake_two_rank_forward(monkeypatch, raw)

    non_dict = fq.Circuit(2, dtype=torch.complex64).h(0)
    non_dict._backend_programs = []
    _run_fake_two_rank_forward(monkeypatch, non_dict)
    assert non_dict._backend_programs == []


def test_distributed_forward_applies_bound_parameter_slots(monkeypatch):
    from flagquantum.runtime.builder_compilation import (
        BuilderBindings,
        CompiledInstruction,
        SlotParameterMapping,
    )
    from flagquantum.runtime.executors.mps.transport import (
        mps_forward_transport_plan_cache_stats,
    )
    from flagquantum.simulation.gate_matrix import gate_matrix

    theta = torch.tensor(0.83, dtype=torch.float32)
    bindings = BuilderBindings()
    bindings.bind((theta,))
    instructions = (
        CompiledInstruction(
            name="ry",
            wires=(0,),
            params=SlotParameterMapping({}, {"theta": 0}, bindings),
            matrix=None,
            metadata={},
            parameter_slots=(0,),
            parameter_constants=(None,),
        ),
    )
    circuit = fq.Circuit(2, dtype=torch.complex64)
    circuit._instructions.extend(instructions)
    circuit._parameter_bindings = bindings

    result = _run_fake_two_rank_forward(monkeypatch, circuit)

    matrix = gate_matrix(
        instructions[0],
        bsz=1,
        device=torch.device("cpu"),
        dtype=torch.complex64,
        parameter_bindings=(theta,),
    )
    initial = torch.tensor([1.0, 0.0], dtype=torch.complex64).reshape(1, 1, 2, 1)
    expected = torch.einsum("bpq,blqr->blpr", matrix, initial)
    torch.testing.assert_close(
        result.shard_state.local_tensors[0],
        expected,
        atol=1e-6,
        rtol=1e-6,
    )
    assert mps_forward_transport_plan_cache_stats(
        circuit._backend_programs
    ) == {"plan_count": 0, "entry_count": 0}


def test_gate_matrix_reuses_matching_prebuilt_tensor_without_conversion():
    from flagquantum.simulation.gate_matrix import gate_matrix

    matrix = torch.tensor(
        [[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex64
    ).reshape(1, 2, 2)
    instruction = Instruction("prebuilt_z", (0,), matrix=matrix)

    with patch.object(
        torch,
        "as_tensor",
        side_effect=AssertionError("matching tensor was reconverted"),
    ):
        operator = gate_matrix(
            instruction,
            bsz=1,
            device=matrix.device,
            dtype=matrix.dtype,
        )

    assert operator.shape == (2, 2)
    assert operator.data_ptr() == matrix.data_ptr()
    torch.testing.assert_close(operator, matrix.reshape(2, 2))


def test_mps_parameterized_adjacent_two_qubit_gate():
    circuit = fq.Circuit(2)
    circuit.ry(0, theta=0.31).rxx(0, 1, theta=0.42).rz(1, theta=-0.2)

    mps = fqmps.run_mps(circuit)

    assert torch.allclose(mps.to_statevector(), circuit.state(), atol=1e-6)


def test_mps_spatial_two_site_bucket_is_default_and_matches_sequential(monkeypatch):
    circuit = fq.Circuit(4).h(0).h(2).rxx(0, 1, theta=0.31).rzz(2, 3, theta=-0.27)

    monkeypatch.delenv("FQ_MPS_SPATIAL_BUCKET", raising=False)
    bucketed = fqmps.run_mps(circuit)
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "0")
    sequential = fqmps.run_mps(circuit)

    torch.testing.assert_close(
        bucketed.to_statevector(), sequential.to_statevector(), atol=1e-6, rtol=1e-6
    )
    assert bucketed.summary()["spatial_two_site_bucket_count"] == 1
    assert bucketed.summary()["spatial_two_site_bucketed_gate_count"] == 2
    assert bucketed.summary()["triton_mps_two_site_enabled"] is False
    assert sequential.summary()["spatial_two_site_bucket_count"] == 0


def test_mps_one_site_absorption_is_default_and_matches_sequential(monkeypatch):
    def build():
        return (
            fq.Circuit(4)
            .ry(0, theta=0.17)
            .rz(1, theta=-0.23)
            .rx(2, theta=0.31)
            .ry(3, theta=-0.29)
            .rxx(0, 1, theta=0.41)
            .rzz(2, 3, theta=-0.37)
        )

    monkeypatch.delenv("FQ_MPS_ONE_SITE_ABSORB", raising=False)
    absorbed_circuit = build()
    absorbed = fqmps.run_mps(absorbed_circuit)
    absorbed_program = next(
        value
        for key, value in absorbed_circuit._backend_programs.items()
        if key[0] == "mps"
    )

    monkeypatch.setenv("FQ_MPS_ONE_SITE_ABSORB", "0")
    sequential_circuit = build()
    sequential = fqmps.run_mps(sequential_circuit)
    sequential_program = next(
        value
        for key, value in sequential_circuit._backend_programs.items()
        if key[0] == "mps"
    )

    torch.testing.assert_close(
        absorbed.to_statevector(),
        sequential.to_statevector(),
        atol=1e-6,
        rtol=1e-6,
    )
    assert any(
        operation.kind == "adjacent_two_bucket"
        and operation.absorbed_one_site_indices == ((0, 1), (2, 3))
        for operation in absorbed_program.operations
    )
    assert all(
        not operation.absorbed_one_site_indices
        for operation in sequential_program.operations
    )


def test_mps_spatial_two_site_bucket_preserves_parameter_gradients(monkeypatch):
    theta = torch.tensor(0.31, requires_grad=True)
    phi = torch.tensor(-0.27, requires_grad=True)
    reference_theta = theta.detach().clone().requires_grad_(True)
    reference_phi = phi.detach().clone().requires_grad_(True)
    circuit = fq.Circuit(4).rxx(0, 1, theta).rzz(2, 3, phi)
    reference = fq.Circuit(4).rxx(0, 1, reference_theta).rzz(2, 3, reference_phi)

    monkeypatch.delenv("FQ_MPS_SPATIAL_BUCKET", raising=False)
    loss = fqmps.run_mps(circuit).expectation_z_sum().sum()
    reference_loss = reference.expectation_z().sum()
    loss.backward()
    reference_loss.backward()

    torch.testing.assert_close(loss, reference_loss, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(theta.grad, reference_theta.grad, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(phi.grad, reference_phi.grad, atol=2e-6, rtol=2e-6)


def test_mps_complex128_two_site_gate_preserves_dtype_and_gradient():
    theta = torch.tensor(0.31, dtype=torch.float64, requires_grad=True)
    reference_theta = theta.detach().clone().requires_grad_(True)
    circuit = fq.Circuit(3, dtype=torch.complex128)
    circuit.ry(0, theta).rxx(0, 1, theta).rzz(1, 2, theta)
    reference = fq.Circuit(3, dtype=torch.complex128)
    reference.ry(0, reference_theta).rxx(0, 1, reference_theta).rzz(
        1, 2, reference_theta
    )

    mps_loss = fqmps.run_mps(circuit).expectation_ps(z=(0, 2)).mean()
    dense_loss = reference.expectation_ps(z=(0, 2)).mean()
    mps_loss.backward()
    dense_loss.backward()

    assert fqmps.run_mps(circuit).dtype == torch.complex128
    torch.testing.assert_close(mps_loss, dense_loss, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(theta.grad, reference_theta.grad, atol=1e-11, rtol=1e-11)


def test_mps_complex_two_site_autograd_matches_statevector():
    params = torch.tensor([0.17, -0.31, 0.23, -0.19], requires_grad=True)
    ref_params = params.detach().clone().requires_grad_(True)

    def build(values):
        circuit = fq.Circuit(4)
        circuit.h(0)
        circuit.rx(1, theta=values[0])
        circuit.ry(2, theta=values[1])
        circuit.rz(3, theta=values[2])
        circuit.cx(0, 3)
        circuit.rzz(1, 2, theta=values[3])
        return circuit

    mps_loss = fqmps.run_mps(build(params), max_bond=8).expectation_z((0, 2)).sum()
    ref_loss = build(ref_params).expectation_z((0, 2)).sum()
    mps_loss.backward()
    ref_loss.backward()

    assert params.grad is not None
    assert ref_params.grad is not None
    assert torch.allclose(mps_loss.detach(), ref_loss.detach(), atol=1e-6)
    assert torch.allclose(params.grad, ref_params.grad, atol=1e-5)


def test_mps_expectation_z_sum_matches_vectorized_z_gradient():
    params = torch.tensor([0.17, -0.31, 0.23, -0.19, 0.11, -0.07], requires_grad=True)
    ref_params = params.detach().clone().requires_grad_(True)

    def build(values):
        circuit = fq.Circuit(4)
        for wire in range(4):
            circuit.rx(wire, theta=values[wire % values.numel()])
            circuit.ry(wire, theta=values[(wire + 1) % values.numel()])
        circuit.cx(0, 1).cx(1, 2).cx(2, 3)
        return circuit

    loss = fqmps.run_mps(build(params), max_bond=8).expectation_z_sum().sum()
    ref_loss = fqmps.run_mps(build(ref_params), max_bond=8).expectation_z().sum()
    loss.backward()
    ref_loss.backward()

    assert params.grad is not None
    assert ref_params.grad is not None
    assert torch.allclose(loss.detach(), ref_loss.detach(), atol=1e-6)
    assert torch.allclose(params.grad, ref_params.grad, atol=1e-5)


def test_mps_expectation_z_sum_preserves_wire_multiplicity_and_empty_inputs():
    circuit = fq.Circuit(3)
    circuit.h(0).ry(1, theta=0.2).cx(0, 2)
    mps = fqmps.run_mps(circuit)

    repeated = mps.expectation_z_sum((0, 0, 2))
    vectorized = mps.expectation_z((0, 0, 2)).sum()
    empty = mps.expectation_z_sum(())

    assert torch.allclose(repeated, vectorized, atol=1e-6)
    assert torch.allclose(empty, torch.zeros_like(empty))


def test_compile_mps_training_step_allows_parameter_updates_and_matches_mps():
    params = torch.tensor([0.17, -0.31, 0.23, -0.19], requires_grad=False)

    def build(values):
        circuit = fq.Circuit(3)
        circuit.rx(0, theta=values[0])
        circuit.ry(1, theta=values[1])
        circuit.rz(2, theta=values[2])
        circuit.cx(0, 1).cx(1, 2)
        circuit.ry(0, theta=values[3])
        return circuit

    step = compile_mps_training_step(
        build,
        params,
        compile=False,
        max_bond=8,
        dense_observable_qubits=8,
    )
    loss, grad = step(params)

    ref_params = params.detach().clone().requires_grad_(True)
    ref_loss = (
        fqmps.run_mps(build(ref_params), max_bond=8, dense_observable_qubits=8)
        .expectation_z_sum()
        .sum()
    )
    ref_loss.backward()

    shifted = params + 0.07
    shifted_loss, shifted_grad = step(shifted)

    assert isinstance(step, MPSTrainingStep)
    assert torch.allclose(loss, ref_loss.detach(), atol=1e-6)
    assert ref_params.grad is not None
    assert torch.allclose(grad, ref_params.grad, atol=1e-5)
    assert not torch.allclose(shifted_loss, loss)
    assert shifted_grad.shape == params.shape


def test_compile_mps_training_step_compile_failure_falls_back(monkeypatch):
    params = torch.tensor([0.2, -0.1])

    def build(values):
        circuit = fq.Circuit(2)
        circuit.rx(0, theta=values[0]).ry(1, theta=values[1]).cx(0, 1)
        return circuit

    def failing_compile(*args, **kwargs):
        raise RuntimeError("compiler unavailable")

    monkeypatch.setattr(torch, "compile", failing_compile, raising=False)
    step = compile_mps_training_step(build, params, compile=True, max_bond=4)
    loss, grad = step(params)

    assert torch.isfinite(loss)
    assert torch.all(torch.isfinite(grad))
    assert step.summary()["status"] == "compile_failed_fallback"
    assert "compiler unavailable" in str(step.summary()["compile_error"])


def test_mps_non_adjacent_gate_uses_local_swaps():
    circuit = fq.Circuit(3)
    circuit.h(0).cx(0, 2).rz(1, theta=0.5)

    mps = fqr.run_native(circuit, mode="mps")

    assert torch.allclose(mps.to_statevector(), circuit.state(), atol=1e-6)
    assert mps.summary()["local_swap_count"] == 2


def test_mps_non_adjacent_reverse_wire_order():
    circuit = fq.Circuit(3)
    circuit.h(2).cx(2, 0).ry(1, theta=0.2)

    mps = fqmps.run_mps(circuit)

    assert torch.allclose(mps.to_statevector(), circuit.state(), atol=1e-6)
    assert mps.summary()["local_swap_count"] == 2


def test_mps_parameterized_remote_two_qubit_gate():
    circuit = fq.Circuit(4)
    circuit.h(0).ry(3, theta=0.4).rxx(0, 3, theta=-0.35).rz(2, theta=0.2)

    mps = fqmps.run_mps(circuit)

    assert torch.allclose(mps.to_statevector(), circuit.state(), atol=1e-6)
    assert mps.summary()["local_swap_count"] == 4


def test_mps_from_initial_state():
    initial = torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.complex64)
    circuit = fq.Circuit(2, inputs=initial)
    circuit.cx(0, 1)

    mps = fqmps.run_mps(circuit)

    assert torch.allclose(mps.to_statevector(), circuit.state(), atol=1e-6)


def test_mps_pauli_string_expectation_matches_statevector():
    circuit = fq.Circuit(2)
    circuit.h(0).cx(0, 1)

    mps = fqmps.run_mps(circuit)

    assert torch.allclose(
        mps.expectation_ps(z=[0, 1]), circuit.expectation_ps(z=[0, 1])
    )
    assert torch.allclose(
        mps.expectation_ps(x=[0, 1]), circuit.expectation_ps(x=[0, 1])
    )
    assert torch.allclose(
        mps.expectation_ps(y=[0, 1]), circuit.expectation_ps(y=[0, 1])
    )


def test_mps_expectations_use_transfer_contraction():
    circuit = fq.Circuit(2)
    circuit.h(0).cx(0, 1)
    mps = fqmps.run_mps(circuit)

    def blocked_statevector():
        raise AssertionError("expectations should not materialize statevector")

    mps.to_statevector = blocked_statevector

    assert torch.allclose(mps.expectation_z(), torch.zeros(1, 2), atol=1e-6)
    assert torch.allclose(mps.expectation_ps(x=[0, 1]), torch.ones(1), atol=1e-6)


def test_mps_sampling_and_counts_match_basis_state():
    generator = torch.Generator().manual_seed(1234)
    circuit = fq.Circuit(3)
    circuit.x(0).x(2)

    mps = fqmps.run_mps(circuit)
    samples = mps.sample(8, generator=generator)
    counts = mps.counts(8, generator=torch.Generator().manual_seed(1234))

    assert samples.shape == (1, 8, 3)
    assert torch.all(samples[..., 0] == 1)
    assert torch.all(samples[..., 1] == 0)
    assert torch.all(samples[..., 2] == 1)
    assert counts == [{"101": 8}]


def test_mps_sampling_uses_conditional_contraction():
    circuit = fq.Circuit(3)
    circuit.x(0).x(2)
    mps = fqmps.run_mps(circuit)

    def blocked_dense():
        raise AssertionError("sampling should not materialize dense probabilities")

    mps.to_statevector = blocked_dense
    mps.probabilities = blocked_dense

    samples = mps.sample(4, generator=torch.Generator().manual_seed(7))
    counts = mps.counts(4, generator=torch.Generator().manual_seed(7))

    assert torch.all(samples == torch.tensor([[[1, 0, 1]] * 4]))
    assert counts == [{"101": 4}]


def test_mps_sampling_batches_shots_without_mixing_circuit_batches():
    state = torch.zeros(2, 4, dtype=torch.complex64)
    state[0, 0] = 1
    state[1, 3] = 1
    mps = MPSState.from_statevector(state, 2)

    samples = mps.sample(513, generator=torch.Generator().manual_seed(9))

    assert samples.shape == (2, 513, 2)
    assert torch.all(samples[0] == 0)
    assert torch.all(samples[1] == 1)


def test_mps_counts_int_format():
    circuit = fq.Circuit(2)
    circuit.x(1)

    mps = fqr.run_native(circuit, mode="mps")

    assert mps.counts(4, generator=torch.Generator().manual_seed(1), format="int") == [
        {1: 4}
    ]


def test_mps_truncation_error_is_reported():
    circuit = fq.Circuit(2)
    circuit.h(0).cx(0, 1)

    mps = fqmps.run_mps(circuit, max_bond=1)
    summary = mps.summary()

    assert mps.max_bond == 1
    assert summary["truncation_steps"] >= 1
    assert summary["truncation_error"] > 0
    assert summary["truncation_by_bond"]
    assert not torch.allclose(mps.to_statevector(), circuit.state(), atol=1e-6)


def test_mps_truncation_records_are_reported_per_bond():
    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 1).h(2).cx(2, 3).cx(1, 2)

    mps = fqmps.run_mps(circuit, max_bond=1)
    profile = mps.bond_profile()

    assert profile.truncation_records
    assert all(
        isinstance(record, MPSTruncationRecord) for record in profile.truncation_records
    )
    assert all(record.kept_rank <= 1 for record in profile.truncation_records)
    assert profile.truncation_by_bond == tuple(
        sorted(mps.truncation_error_by_bond().items())
    )
    assert (
        sum(value for _, value in profile.truncation_by_bond)
        == profile.truncation_error
    )
    assert profile.summary()["truncation_records"][0]["source"] in {
        "from_statevector",
        "two_site",
    }


@pytest.mark.parametrize("cutoff", (0.0, 0.2))
def test_mps_factorization_metadata_batches_rank_and_truncation_summary(
    cutoff: float,
) -> None:
    from flagquantum.simulation.mps.factorization import (
        _discarded_weight,
        _factorization_metadata,
        _select_rank,
    )

    singular = torch.tensor(
        [
            [[2.0, 0.5, 0.15, 0.05, 0.0], [1.8, 0.4, 0.3, 0.1, 0.0]],
            [[1.0, 0.1, 0.05, 0.0, 0.0], [0.9, 0.35, 0.25, 0.2, 0.0]],
            [[1.0, 1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0, 2.0]],
        ],
        dtype=torch.float32,
    )
    max_bond = 3

    ranks, discarded_weights, gaps = _factorization_metadata(
        singular,
        max_bond=max_bond,
        cutoff=cutoff,
    )

    expected_ranks = []
    expected_weights = []
    expected_gaps = []
    for batch_spectra in singular:
        item_ranks = [
            _select_rank(values, max_bond, cutoff) for values in batch_spectra
        ]
        rank = max(item_ranks)
        expected_ranks.append(rank)
        expected_weights.append(
            max(
                _discarded_weight(values, rank)
                for values in batch_spectra
            )
        )
        expected_gaps.append(
            min(
                float(torch.abs(values[rank - 1] - values[rank]))
                for values in batch_spectra
            )
            if rank < int(singular.shape[-1])
            else None
        )

    assert ranks == expected_ranks
    assert discarded_weights == pytest.approx(expected_weights)
    for actual, expected in zip(gaps, expected_gaps, strict=True):
        if expected is None:
            assert actual is None
        else:
            assert actual == pytest.approx(expected)

    full_ranks, full_weights, full_gaps = _factorization_metadata(
        torch.ones((2, 1, 4)),
        max_bond=None,
        cutoff=0.0,
    )
    assert full_ranks == [4, 4]
    assert full_weights == [0.0, 0.0]
    assert full_gaps == [None, None]


def test_mps_adaptive_bond_plan_uses_truncation_hotspots():
    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 1).h(2).cx(2, 3).cx(1, 2)

    mps = fqmps.run_mps(circuit, max_bond=1)
    plan = mps.adaptive_bond_plan(global_error_budget=0.0, growth_factor=2.0)

    assert isinstance(plan, MPSAdaptiveBondPlan)
    assert not plan.budget_satisfied
    assert plan.observed_error == mps.summary()["truncation_error"]
    assert plan.hot_bonds
    assert plan.suggested_max_bond > plan.current_max_bond
    assert all(
        bond in dict(mps.summary()["truncation_by_bond"]) for bond in plan.hot_bonds
    )
    assert mps.summary()["adaptive_suggested_max_bond"] >= plan.current_max_bond
    assert not mps.truncation_error_within_budget(0.0)


def _unmeasured_record(bond: int) -> MPSTruncationRecord:
    """A record from the fixed-rank range QR route, whose weight is unknown."""

    return MPSTruncationRecord(
        bond=bond,
        kept_rank=1,
        original_rank=2,
        discarded_weight=float("nan"),
        max_bond=1,
        cutoff=0.0,
        source="fixed_rank_range_qr_unmeasured",
    )


def test_adaptive_bond_plan_separates_unmeasured_bonds_from_cold_bonds():
    """A bond nothing was measured about must not read as a cold bond.

    `nan` compares false against every threshold, so an unmeasured bond fell
    through `error > threshold` and the plan named it cold, suggesting no growth
    for the one bond the run had no evidence about. A measured bond at zero
    discarded weight is still cold, so the two cases must stay distinguishable.
    """

    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 1).cx(1, 2).cx(2, 3)
    mps = fqmps.run_mps(circuit, max_bond=1)

    mps.truncation_records = [
        _unmeasured_record(0),
        MPSTruncationRecord(
            bond=1,
            kept_rank=1,
            original_rank=2,
            discarded_weight=0.0,
            max_bond=1,
            cutoff=0.0,
        ),
    ]
    mps.truncation_errors = [
        record.discarded_weight for record in mps.truncation_records
    ]

    plan = mps.adaptive_bond_plan(global_error_budget=0.0, growth_factor=2.0)

    assert 0 in plan.hot_bonds
    assert 1 not in plan.hot_bonds
    assert not plan.budget_satisfied
    assert dict(plan.per_bond_suggestions)[0] > plan.current_max_bond

    refinement = mps.local_refinement_plan(global_error_budget=0.0)
    assert any(left <= 0 < right for left, right in refinement.windows)

    assert plan.unmeasured_bonds == (0,)
    assert refinement.unmeasured_bonds == (0,)
    assert mps.summary()["adaptive_unmeasured_bonds"] == (0,)


def test_run_mps_fixed_rank_qr_reports_unmeasured_bonds_as_hot(monkeypatch):
    """The real producer of an unmeasured record drives the plan, not a stub."""

    monkeypatch.setenv("FQ_MPS_FIXED_RANK_QR", "1")
    # A long-range gate forces the two-site swaps that reach the fixed-rank
    # range QR route, which is the only producer of an unmeasured record.
    circuit = fq.Circuit(5)
    circuit.h(0).cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 4).ry(2, 0.7).cx(0, 4)

    mps = fqmps.run_mps(circuit, max_bond=2)

    assert mps.fixed_rank_qr_regions > 0
    unmeasured = tuple(
        bond
        for bond, error in mps.truncation_error_by_bond().items()
        if not math.isfinite(error)
    )
    assert unmeasured

    plan = mps.adaptive_bond_plan(global_error_budget=0.0, growth_factor=2.0)

    assert set(unmeasured) <= set(plan.hot_bonds)
    assert not plan.budget_satisfied
    assert plan.suggested_max_bond > plan.current_max_bond
    assert set(plan.unmeasured_bonds) == set(unmeasured)


def test_run_mps_adaptive_grows_bond_for_unmeasured_bonds(monkeypatch):
    """An unmeasured bond is a growth reason, not a silent stop."""

    monkeypatch.setenv("FQ_MPS_FIXED_RANK_QR", "1")
    circuit = fq.Circuit(5)
    circuit.h(0).cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 4).ry(2, 0.7).cx(0, 4)

    result = run_mps_adaptive(
        circuit,
        global_error_budget=0.0,
        initial_max_bond=2,
        growth_factor=2.0,
    )

    assert result.rerun
    assert result.state.max_bond > result.initial_state.max_bond
    assert result.initial_plan.unmeasured_bonds


@pytest.mark.parametrize("growth_factor", (float("nan"), float("inf"), -float("inf")))
@pytest.mark.parametrize("truncated", (False, True))
def test_adaptive_bond_plan_rejects_nonfinite_growth(
    growth_factor: float, truncated: bool
) -> None:
    circuit = fq.Circuit(2)
    if truncated:
        circuit.gate("h", 0)
        circuit.gate("cx", (0, 1))
    mps = fqmps.run_mps(circuit, max_bond=1)

    with pytest.raises(ValueError, match="growth_factor must be finite"):
        mps.adaptive_bond_plan(growth_factor=growth_factor)
    with pytest.raises(ValueError, match="growth_factor must be finite"):
        mps.local_refinement_plan(growth_factor=growth_factor)


def test_adaptive_bond_growth_is_independent_of_default_tensor_dtype() -> None:
    circuit = fq.Circuit(2, dtype=torch.complex128)
    circuit.gate("h", 0).gate("cx", (0, 1))
    mps = fqmps.run_mps(circuit, max_bond=1)
    original_dtype = torch.get_default_dtype()
    plans = []
    try:
        for dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(dtype)
            plans.append(
                mps.adaptive_bond_plan(
                    global_error_budget=0.0,
                    growth_factor=1.00000001,
                    min_increment=0,
                )
            )
    finally:
        torch.set_default_dtype(original_dtype)

    assert plans[0].hot_bonds
    assert plans[0] == plans[1]
    assert plans[0].suggested_max_bond == 2


def test_mps_local_refinement_plan_maps_hot_bonds_to_windows():
    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 1).h(2).cx(2, 3).cx(1, 2)

    mps = fqmps.run_mps(circuit, max_bond=1)
    plan = mps.local_refinement_plan(global_error_budget=0.0, window_radius=0)

    assert isinstance(plan, MPSLocalRefinementPlan)
    assert plan.hot_bonds
    assert plan.windows
    assert all(
        any(left <= bond < right for left, right in plan.windows)
        for bond in plan.hot_bonds
    )
    assert mps.summary()["local_refinement_windows"] == plan.windows


def test_run_mps_adaptive_reruns_with_suggested_bond():
    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 1).h(2).cx(2, 3).cx(1, 2)

    result = run_mps_adaptive(
        circuit,
        initial_max_bond=1,
        global_error_budget=0.0,
        max_bond_cap=4,
    )

    assert isinstance(result, MPSAdaptiveRunResult)
    assert result.rerun
    assert result.initial_plan.hot_bonds
    assert result.final_plan.current_max_bond > result.initial_plan.current_max_bond
    assert result.summary()["state_mode"] == "adaptive_mps"
    assert result.summary()["rerun"] is True
    assert result.summary()["refinement_plan"]["windows"]
    assert torch.allclose(
        result.to_statevector(),
        fqr.run_native(circuit, mode="mps", max_bond=4).to_statevector(),
        atol=1e-6,
    )


def test_run_mps_adaptive_skips_rerun_when_budget_is_satisfied():
    circuit = fq.Circuit(2)
    circuit.h(0).cx(0, 1)

    result = run_mps_adaptive(
        circuit,
        initial_max_bond=2,
        global_error_budget=0.0,
    )

    assert not result.rerun
    assert result.initial_state is result.state
    assert result.summary()["final_plan"]["budget_satisfied"]
    assert torch.allclose(result.to_statevector(), circuit.state(), atol=1e-6)


def test_circuit_run_accepts_adaptive_mps_mode():
    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 1).h(2).cx(2, 3).cx(1, 2)

    result, plan = fqr.run_native(
        circuit,
        mode="adaptive_mps",
        initial_max_bond=1,
        global_error_budget=0.0,
        max_bond_cap=4,
        return_plan=True,
    )

    assert isinstance(result, MPSAdaptiveRunResult)
    assert result.summary()["state_mode"] == "adaptive_mps"
    assert plan.state_mode == "mps"
    assert torch.allclose(
        result.to_statevector(),
        fqmps.run_mps(circuit, max_bond=4).to_statevector(),
        atol=1e-6,
    )


def test_mps_canonicalize_rebuilds_left_canonical_form():
    circuit = fq.Circuit(3)
    circuit.h(0).cx(0, 2).ry(1, theta=0.25)

    mps = fqmps.run_mps(circuit)
    before = mps.to_statevector()
    mps.canonicalize()

    assert torch.allclose(mps.to_statevector(), before, atol=1e-6)
    assert mps.left_canonical_residual() < 1e-6


def test_mps_orthogonalize_left_preserves_state_and_profiles():
    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 3).ry(1, theta=0.25).rzz(2, 3, theta=-0.31)

    mps = fqmps.run_mps(circuit)
    mps.apply_one(torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=mps.dtype), 0)
    before = mps.to_statevector()

    mps.orthogonalize_left()
    profile = mps.bond_profile()

    assert isinstance(profile, MPSBondProfile)
    assert torch.allclose(mps.to_statevector(), before, atol=1e-6)
    assert profile.left_canonical_residual < 1e-6
    assert profile.parameter_count == mps.parameter_count
    assert profile.state_norm_min > 0.999
    assert profile.state_norm_max < 1.001


def test_mps_orthogonalize_right_preserves_state_and_profiles():
    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 3).ry(1, theta=0.25).rzz(2, 3, theta=-0.31)

    mps = fqmps.run_mps(circuit)
    before = mps.to_statevector()

    mps.orthogonalize_right()
    profile = mps.bond_profile()

    assert torch.allclose(mps.to_statevector(), before, atol=1e-6)
    assert mps.orthogonality_center == 0
    assert profile.right_canonical_residual < 1e-6
    assert profile.mixed_canonical_residual < 1e-6


def test_mps_move_orthogonality_center_to_middle():
    circuit = fq.Circuit(5)
    circuit.h(0).cx(0, 4).ry(1, theta=0.25).rzz(2, 3, theta=-0.31).cx(1, 3)

    mps = fqmps.run_mps(circuit)
    before = mps.to_statevector()

    mps.move_orthogonality_center(2)
    profile = mps.bond_profile()

    assert torch.allclose(mps.to_statevector(), before, atol=1e-6)
    assert mps.orthogonality_center == 2
    assert profile.orthogonality_center == 2
    assert profile.mixed_canonical_residual < 1e-6
    assert mps.summary()["orthogonality_center"] == 2


def test_noisy_mps_trajectory_bit_flip_matches_density_path():
    circuit = fq.Circuit(1)
    circuit.x(0)
    model = fqn_noise.NoiseModel().add("x", bit_flip_channel(1.0))

    mps = run_noisy_mps_trajectory(circuit, model)
    rho = fqn_noise_registry.noisy_density_matrix(circuit, model)

    assert torch.allclose(
        mps.expectation_z(0), expectation_z_density(rho, 0), atol=1e-6
    )
    assert torch.allclose(mps.expectation_z(0), torch.ones(1, 1), atol=1e-6)


def test_noisy_mps_wrapper_passes_lowered_ir_and_explicit_rng(monkeypatch):
    import flagquantum.simulation.mps.entrypoints as mps_entrypoints

    expected = object()
    calls = []

    def replacement(lowered_ir, state, *, generator):
        calls.append((lowered_ir, state, generator))
        return expected

    monkeypatch.setattr(mps_entrypoints, "run_local_noisy_mps_trajectory", replacement)
    circuit = fq.Circuit(1).x(0)
    model = fqn_noise.NoiseModel().add("x", bit_flip_channel(0.25))
    generator = torch.Generator().manual_seed(11)

    assert run_noisy_mps_trajectory(circuit, model, generator=generator) is expected
    assert isinstance(calls[0][0], fq.CircuitIR)
    assert any(item.metadata.get("is_channel") for item in calls[0][0])
    assert calls[0][1].n_qubits == 1
    assert calls[0][2] is generator


def test_noisy_mps_trajectory_amplitude_damping():
    circuit = fq.Circuit(1)
    circuit.x(0)
    model = fqn_noise.NoiseModel().add("x", amplitude_damping_channel(1.0))

    mps, plan = fqr.run_native(
        circuit,
        noise_model=model,
        mode="mps_trajectory",
        return_plan=True,
    )

    assert plan.state_mode == "mps"
    assert plan.noisy_execution_plan is not None
    assert plan.noisy_execution_plan.representation == "mps"
    assert plan.noisy_execution_plan.evolution == "quantum_trajectory"
    assert plan.noisy_execution_plan.trajectory.count == 1
    assert torch.allclose(mps.expectation_z(0), torch.ones(1, 1), atol=1e-6)


def test_noisy_mps_monte_carlo_aggregates_deterministic_channel():
    circuit = fq.Circuit(1)
    circuit.x(0)
    model = fqn_noise.NoiseModel().add("x", bit_flip_channel(1.0))

    result = fqr.run_noisy_mps(
        circuit,
        model,
        trajectories=4,
        generator=torch.Generator().manual_seed(3),
    )

    assert result.n_trajectories == 4
    assert len(result.trajectories) == 4
    assert torch.allclose(result.expectation_z_mean, torch.ones(1, 1), atol=1e-6)
    assert torch.allclose(result.expectation_z_variance, torch.zeros(1, 1), atol=1e-6)
    assert result.summary()["state_mode"] == "mps_trajectory"


def test_noisy_mps_counts_sample_the_retained_trajectory_mixture():
    circuit = fq.Circuit(1).x(0)
    model = fqn_noise.NoiseModel().add("x", bit_flip_channel(1.0))

    result = run_advanced(
        circuit,
        mode="noisy_mps",
        noise_model=model,
        trajectories=4,
        seed=7,
        measurements=(
            MeasurementNode("counts", (0,), shots=32, metadata={"seed": 11}),
        ),
    )

    assert result.counts == [{"0": 32}]
    assert result.measurements[0].statistics["trajectory_count"] == 4
    assert (
        result.measurements[0].statistics["sampling_semantics"]
        == "empirical_noisy_trajectory_mixture"
    )
    assert result.measurements[0].statistics["observed_max_bond"] == 1
    assert result.measurements[0].statistics["max_trajectory_truncation_error"] == 0
    assert result.measurements[0].statistics["max_discarded_weight"] is None


def test_noisy_mps_counts_apply_readout_error_after_trajectory_sampling():
    model = fqn_noise.NoiseModel().add_readout(
        0,
        ReadoutError(((0.0, 1.0), (1.0, 0.0))),
    )

    result = run_advanced(
        fq.Circuit(1),
        mode="noisy_mps",
        noise_model=model,
        trajectories=3,
        seed=13,
        measurements=(
            MeasurementNode("counts", (0,), shots=24, metadata={"seed": 17}),
        ),
    )

    assert result.counts == [{"1": 24}]


def test_noisy_mps_counts_match_small_density_matrix_oracle():
    circuit = fq.Circuit(2).h(0).cx(0, 1)
    model = fqn_noise.NoiseModel().add("cx", depolarizing_channel(0.2))

    result = run_advanced(
        circuit,
        mode="noisy_mps",
        noise_model=model,
        trajectories=256,
        seed=29,
        measurements=(
            MeasurementNode("counts", (0, 1), shots=4096, metadata={"seed": 31}),
        ),
    )
    counts = result.counts[0]
    observed = torch.tensor(
        [counts.get(f"{outcome:02b}", 0) / 4096 for outcome in range(4)]
    )
    density = fqn_noise_registry.noisy_density_matrix(circuit, model)
    expected = torch.real(torch.diagonal(density, dim1=-2, dim2=-1))[0]

    torch.testing.assert_close(observed, expected, atol=0.06, rtol=0)


def test_stable_run_selects_cpu_noisy_mps_when_density_exceeds_budget():
    n_qubits = 24
    circuit = fq.Circuit(n_qubits).x(0)
    model = fqn_noise.NoiseModel().add("x", bit_flip_channel(1.0))

    first = fq.run(
        circuit,
        options=fq.ExecutionOptions(
            method="auto",
            device="cpu",
            shots=32,
            seed=37,
            memory_limit_bytes=64 * 1024 * 1024,
            allow_approximate=True,
        ),
        outputs=fq.counts(),
        noise_model=model,
    )
    plan = first.plan
    restored = type(plan).from_json(plan.to_json())
    result = fq.run(restored)

    assert result.plan.identity == plan.identity
    assert result.plan.state_mode == "mps"
    assert result.plan.noisy_execution_plan.representation == "mps"
    assert result.plan.noisy_execution_plan.trajectory.count == 32
    assert result.plan.noisy_execution_plan.memory.estimated_bytes == (
        result.plan.state_bytes * 32
    )
    assert result.plan.noisy_execution_plan.memory.fits
    assert result.counts == [{"0" * n_qubits: 32}]
    statistics = result.measurement("counts").statistics
    assert statistics["configured_max_bond"] >= statistics["observed_max_bond"]
    assert statistics["configured_cutoff"] == 0.0


def test_noisy_mps_sampling_requires_retained_trajectory_states():
    result = fqr.run_noisy_mps(
        fq.Circuit(1),
        fqn_noise.NoiseModel(),
        trajectories=2,
        retain_trajectories=False,
    )

    with pytest.raises(RuntimeError, match="retain_trajectories=True"):
        result.sample(1)


def test_wide_noisy_mps_counts_do_not_use_int64_basis_indices():
    n_qubits = 100
    result = run_advanced(
        fq.Circuit(n_qubits).x(0),
        mode="noisy_mps",
        noise_model=fqn_noise.NoiseModel(),
        device="cpu",
        trajectories=2,
        max_bond=1,
        seed=19,
        measurements=(
            MeasurementNode(
                "counts",
                tuple(range(n_qubits)),
                shots=16,
                metadata={"seed": 23},
            ),
        ),
    )

    assert result.counts == [{"1" + "0" * 99: 16}]
    native = result.native()
    with pytest.raises(ValueError, match="at most 63 qubits"):
        native.sample(1, format="index")


@pytest.mark.parametrize("n_qubits", (16, 20, 24, 1000))
def test_cpu_noisy_mps_counts_scale_past_dense_service_limit(n_qubits: int):
    circuit = fq.Circuit(n_qubits).h(0)
    for wire in range(n_qubits - 1):
        circuit.cx(wire, wire + 1)
    model = fqn_noise.NoiseModel().add("cx", depolarizing_channel(0.01))

    result = run_advanced(
        circuit,
        mode="noisy_mps",
        noise_model=model,
        device="cpu",
        trajectories=4,
        max_bond=8,
        cutoff=1e-10,
        seed=19,
        measurements=(
            MeasurementNode(
                "counts",
                tuple(range(n_qubits)),
                shots=32,
                metadata={"seed": 23},
            ),
        ),
    )

    assert sum(result.counts[0].values()) == 32
    assert all(len(bitstring) == n_qubits for bitstring in result.counts[0])
    assert result.plan.noisy_execution_plan.representation == "mps"


def test_run_native_noisy_mps_mode():
    circuit = fq.Circuit(1)
    circuit.x(0)
    model = fqn_noise.NoiseModel().add("x", amplitude_damping_channel(1.0))

    result, plan = fqr.run_native(
        circuit,
        noise_model=model,
        mode="noisy_mps",
        trajectories=3,
        return_plan=True,
    )

    assert plan.state_mode == "mps"
    assert plan.noisy_execution_plan is not None
    assert plan.noisy_execution_plan.trajectory.count == 3
    assert result.n_trajectories == 3
    assert torch.allclose(result.expectation_z_mean, torch.ones(1, 1), atol=1e-6)


@pytest.mark.parametrize("budget", (-1.0, float("nan"), float("inf"), float("-inf")))
def test_mps_planners_reject_invalid_global_error_budget(budget: float) -> None:
    mps = fqmps.run_mps(fq.Circuit(2))
    with pytest.raises(
        ValueError, match="global_error_budget must be finite and non-negative"
    ):
        mps.adaptive_bond_plan(global_error_budget=budget)
    with pytest.raises(
        ValueError, match="global_error_budget must be finite and non-negative"
    ):
        mps.local_refinement_plan(global_error_budget=budget)


def test_adaptive_planning_reads_bond_dimensions_once_for_multiple_hotspots() -> None:
    circuit = fq.Circuit(4)
    circuit.gate("h", 0).gate("cx", (0, 1))
    circuit.gate("h", 2).gate("cx", (2, 3))
    state = fqmps.run_mps(circuit, max_bond=1)
    expected = state.adaptive_bond_plan(global_error_budget=0.0)
    assert len(expected.hot_bonds) > 1
    dimensions = state.bond_dims

    with patch.object(
        type(state), "bond_dims", new_callable=PropertyMock, return_value=dimensions
    ) as read_dimensions:
        actual = state.adaptive_bond_plan(global_error_budget=0.0)

    assert actual == expected
    read_dimensions.assert_called_once_with()


@pytest.mark.parametrize("max_bond", (1, 4))
def test_mps_summary_computes_adaptive_plan_once(max_bond: int) -> None:
    circuit = fq.Circuit(2).gate("h", 0).gate("cx", (0, 1))
    state = fqmps.run_mps(circuit, max_bond=max_bond)
    expected = state.summary()

    with patch.object(
        state, "adaptive_bond_plan", wraps=state.adaptive_bond_plan
    ) as build_adaptive:
        actual = state.summary()

    assert actual == expected
    build_adaptive.assert_called_once_with(global_error_budget=None, growth_factor=2.0)


@pytest.mark.parametrize("value", [1.5, True, float("nan"), float("inf")])
@pytest.mark.parametrize("truncated", [False, True])
@pytest.mark.parametrize("control", ["min_increment", "window_radius"])
def test_mps_planners_reject_noninteger_counts(
    value: float | bool, truncated: bool, control: str
) -> None:
    circuit = fq.Circuit(2)
    if truncated:
        circuit.h(0).cx(0, 1)
    state = fqmps.run_mps(circuit, max_bond=1)
    with pytest.raises(ValueError, match=f"{control} must be an integer"):
        if control == "min_increment":
            state.adaptive_bond_plan(min_increment=value)
        else:
            state.local_refinement_plan(window_radius=value)


@pytest.mark.parametrize("center", [None, 1])
@pytest.mark.unit
def test_mps_bond_profile_does_not_repeat_canonical_diagnostics(
    center: int | None,
) -> None:
    state = fqmps.run_mps(fq.Circuit(3).h(0).cx(0, 1).ry(2, theta=0.3))
    if center is not None:
        state.move_orthogonality_center(center)
    else:
        state.orthogonality_center = None
    expected = state.bond_profile()
    with (
        patch.object(
            state, "left_canonical_residual", wraps=state.left_canonical_residual
        ) as left,
        patch.object(
            state, "right_canonical_residual", wraps=state.right_canonical_residual
        ) as right,
        patch.object(
            state, "mixed_canonical_residual", wraps=state.mixed_canonical_residual
        ) as mixed,
    ):
        actual = state.bond_profile()
    assert actual == expected
    left.assert_called_once_with()
    right.assert_called_once_with()
    assert mixed.call_count == (0 if center is None else 1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "method",
    [
        "left_canonical_residual",
        "right_canonical_residual",
        "mixed_canonical_residual",
        "bond_profile",
    ],
)
def test_mps_canonical_diagnostics_do_not_save_backward_tensors(method: str) -> None:
    theta = torch.tensor(0.3, requires_grad=True)
    state = fqmps.run_mps(fq.Circuit(3).ry(0, theta=theta).cx(0, 1).cx(1, 2))
    state.orthogonality_center = 1
    diagnostic = getattr(state, method)
    expected = diagnostic()
    saved: list[torch.Tensor] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        actual = diagnostic()
    assert actual == expected
    assert not saved
    state.expectation_z(0).sum().backward()
    assert theta.grad is not None
    torch.testing.assert_close(theta.grad, -theta.detach().sin())


@pytest.mark.unit
def test_mps_planning_requires_a_concrete_numerical_state() -> None:
    from flagquantum.simulation.mps.planning import MPSPlanningMixin

    with pytest.raises(TypeError, match="abstract"):
        MPSPlanningMixin()
    state = fqmps.run_mps(fq.Circuit(2).h(0).cx(0, 1))
    profile = state.bond_profile()
    assert profile.n_qubits == 2
    assert profile.state_norm_min == pytest.approx(1.0)
