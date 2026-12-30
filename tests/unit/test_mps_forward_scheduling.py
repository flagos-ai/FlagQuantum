"""Commuting-wave scheduling must reorder only mathematically safe gates."""

from __future__ import annotations

import gc
import math
import weakref

import pytest
import torch

import flagquantum as fq
import flagquantum.runtime.executors.mps.forward as forward
import flagquantum.runtime.executors.mps.scheduling as scheduling
from flagquantum.core.ir.circuit import Instruction, ensure_circuit_ir
from flagquantum.runtime.executors.mps.scheduling import (
    MPSForwardInstructionSchedule,
    plan_mps_forward_schedule,
)
from flagquantum.simulation.gate_matrix import gate_matrix

pytestmark = pytest.mark.unit


def _apply_dense(
    state: torch.Tensor, wires: tuple[int, ...], matrix: torch.Tensor
) -> torch.Tensor:
    if len(wires) == 1:
        moved = state.movedim(wires[0], -1)
        updated = torch.einsum("oi,...i->...o", matrix, moved.reshape(-1, 2))
        return updated.reshape(moved.shape).movedim(-1, wires[0])
    left, right = wires
    moved = state.movedim((left, right), (-2, -1))
    updated = torch.einsum("oi,...i->...o", matrix, moved.reshape(-1, 4))
    return updated.reshape(moved.shape).movedim((-2, -1), (left, right))


def test_diagonal_chain_preserves_its_contiguous_bond_sweep_on_one_rank() -> None:
    circuit = fq.Circuit(8)
    for wire in range(8):
        circuit.rx(wire, 0.13 * (wire + 1))
    for wire in range(7):
        circuit.rzz(wire, wire + 1, 0.17 * (wire + 1))
    instructions = ensure_circuit_ir(circuit).instructions

    schedule = plan_mps_forward_schedule(instructions, ownership=(tuple(range(8)),))

    assert schedule.wave_count == 2
    assert schedule.instruction_order == tuple(range(len(instructions)))
    assert schedule.reordered_instruction_count == 0
    assert schedule.instruction_waves == (0,) * 8 + (1,) * 7


def test_diagonal_chain_pipelines_rank_local_sweeps_before_boundaries() -> None:
    circuit = fq.Circuit(8)
    for wire in range(8):
        circuit.rx(wire, 0.13 * (wire + 1))
    for wire in range(7):
        circuit.rzz(wire, wire + 1, 0.17 * (wire + 1))
    instructions = ensure_circuit_ir(circuit).instructions
    ownership = ((0, 1, 2, 3), (4, 5, 6, 7))

    schedule = plan_mps_forward_schedule(
        instructions,
        ownership=ownership,
    )

    assert schedule.wave_count == 2
    assert schedule.instruction_order[:8] == tuple(range(8))
    # Rank-local bonds remain in their original left-to-right order. The one
    # boundary bond follows both complete local sweeps.
    assert schedule.instruction_order[8:] == (8, 9, 10, 12, 13, 14, 11)
    assert schedule.reordered_instruction_count > 0


def test_boundary_gates_are_packed_into_disjoint_rank_pair_rounds() -> None:
    circuit = fq.Circuit(8, dtype=torch.complex128)
    for wire in range(7):
        phase = torch.randn(4, dtype=torch.float64)
        circuit.any(
            wire,
            wire + 1,
            matrix=torch.diag(torch.exp(1j * phase)),
            name="prebuilt",
        )
    instructions = ensure_circuit_ir(circuit).instructions
    ownership = tuple((wire,) for wire in range(8))

    schedule = plan_mps_forward_schedule(instructions, ownership=ownership)

    # Even boundaries use disjoint rank pairs and run first; odd boundaries
    # share a rank with the preceding round and run second.
    assert schedule.instruction_order == (0, 2, 4, 6, 1, 3, 5)


def test_overlapping_noncommuting_gates_keep_their_input_order() -> None:
    circuit = fq.Circuit(8)
    for wire in range(7):
        circuit.rxx(wire, wire + 1, 0.11 * (wire + 1))
    instructions = ensure_circuit_ir(circuit).instructions

    schedule = plan_mps_forward_schedule(instructions)

    assert schedule.instruction_order == tuple(range(7))
    assert schedule.wave_count == 7


def test_prebuilt_diagonal_proof_is_exact_after_mutation() -> None:
    diagonal = torch.diag(torch.tensor([1, 1j, -1j, 1], dtype=torch.complex64))
    circuit = fq.Circuit(3)
    circuit.any(0, 1, matrix=diagonal, name="prebuilt")
    circuit.any(1, 2, matrix=diagonal, name="prebuilt")
    instructions = ensure_circuit_ir(circuit).instructions

    initial = plan_mps_forward_schedule(instructions)
    assert initial.wave_count == 1
    assert initial.instruction_order == (0, 1)

    diagonal[0, 1] = 1.0e-7
    mutated = plan_mps_forward_schedule(instructions)
    assert mutated.wave_count == 2
    assert mutated.instruction_order == (0, 1)


def test_matrix_diagonal_proof_cache_reuses_unchanged_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduling._clear_matrix_diagonal_cache()
    diagonal = torch.diag(torch.tensor([1, 1j, -1j, 1], dtype=torch.complex64))
    circuit = fq.Circuit(3)
    circuit.any(0, 1, matrix=diagonal, name="prebuilt")
    circuit.any(1, 2, matrix=diagonal, name="prebuilt")
    instructions = ensure_circuit_ir(circuit).instructions

    calls = 0
    original_cat = torch.cat

    def counting_cat(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original_cat(*args, **kwargs)

    monkeypatch.setattr(scheduling.torch, "cat", counting_cat)

    first = plan_mps_forward_schedule(instructions)
    assert first.wave_count == 1
    assert calls == 1

    second = plan_mps_forward_schedule(instructions)
    assert second == first
    assert calls == 1

    # Restoring the diagonal entry bumps _version again and must recompute.
    diagonal[0, 1] = 0
    restored = plan_mps_forward_schedule(instructions)
    assert restored.wave_count == 1
    assert calls == 2


def test_matrix_diagonal_proof_cache_invalidates_through_shared_view() -> None:
    scheduling._clear_matrix_diagonal_cache()
    diagonal = torch.diag(torch.tensor([1, 1j, -1j, 1], dtype=torch.complex64))
    circuit = fq.Circuit(3)
    circuit.any(0, 1, matrix=diagonal, name="prebuilt")
    circuit.any(1, 2, matrix=diagonal, name="prebuilt")
    instructions = ensure_circuit_ir(circuit).instructions

    assert plan_mps_forward_schedule(instructions).wave_count == 1

    alias = diagonal.view(-1, 4)
    alias[0, 1] = 2.0e-7
    assert plan_mps_forward_schedule(instructions).wave_count == 2

    alias[0, 1] = 0
    assert plan_mps_forward_schedule(instructions).wave_count == 1


def test_matrix_diagonal_proof_cache_does_not_retain_matrices() -> None:
    scheduling._clear_matrix_diagonal_cache()
    matrix = torch.diag(torch.tensor([1, 1j, -1j, 1], dtype=torch.complex64))
    reference = weakref.ref(matrix)
    circuit = fq.Circuit(3)
    circuit.any(0, 1, matrix=matrix, name="prebuilt")
    instructions = ensure_circuit_ir(circuit).instructions

    plan_mps_forward_schedule(instructions)
    assert scheduling._MATRIX_DIAGONAL_CACHE

    del matrix, instructions, circuit
    gc.collect()

    assert reference() is None
    assert not scheduling._MATRIX_DIAGONAL_CACHE


def test_matrix_diagonal_proof_cache_skips_functorch_wrapped_tensors() -> None:
    scheduling._clear_matrix_diagonal_cache()
    matrix = torch.diag(torch.tensor([1, 1j, -1j, 1], dtype=torch.complex64))
    seen: list[bool] = []

    def inner(batched: torch.Tensor) -> torch.Tensor:
        seen.append(scheduling._matrix_is_cacheable(batched))
        return batched * 2

    torch.func.vmap(inner)(matrix.expand(2, 4, 4))
    torch.func.vmap(inner)(matrix.expand(2, 4, 4))

    assert seen == [False, False]
    assert scheduling._matrix_is_cacheable(matrix)


def test_reordered_evolution_matches_independent_dense_reference() -> None:
    generator = torch.Generator().manual_seed(20261225)
    n_qubits = 6
    circuit = fq.Circuit(n_qubits, dtype=torch.complex128)
    # Put a disjoint one-site gate after an entangler on wires 0 and 1. The
    # scheduler moves this wave-zero gate ahead of the entangler.
    circuit.rx(0, 0.17)
    circuit.rx(1, -0.23)
    circuit.rxx(0, 1, 0.31)
    circuit.rx(5, 0.11)
    for wire in range(n_qubits):
        angle = float(torch.randn((), generator=generator))
        circuit.rx(wire, angle)
    for wire in range(n_qubits - 1):
        phase = torch.randn(4, dtype=torch.float64, generator=generator)
        circuit.any(
            wire,
            wire + 1,
            matrix=torch.diag(torch.exp(1j * phase)),
            name="prebuilt",
        )
    for wire in range(n_qubits):
        angle = float(torch.randn((), generator=generator))
        circuit.ry(wire, angle)
    instructions = ensure_circuit_ir(circuit).instructions
    schedule = plan_mps_forward_schedule(instructions)
    assert schedule.reordered

    initial = torch.zeros((2,) * n_qubits, dtype=torch.complex128)
    initial[(0,) * n_qubits] = 1
    original = initial
    reordered = initial
    for instruction in instructions:
        matrix = gate_matrix(
            instruction,
            bsz=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )
        matrix = matrix.reshape(matrix.shape[-2:])
        original = _apply_dense(original, instruction.wires, matrix)
    for index in schedule.instruction_order:
        instruction = instructions[index]
        matrix = gate_matrix(
            instruction,
            bsz=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )
        matrix = matrix.reshape(matrix.shape[-2:])
        reordered = _apply_dense(reordered, instruction.wires, matrix)

    torch.testing.assert_close(reordered, original, atol=1e-12, rtol=1e-12)


def test_rank_local_batches_respect_waves_ownership_and_disjoint_wires() -> None:
    instructions = (
        Instruction("rzz", (0, 1), params={"theta": 0.1}),
        Instruction("rzz", (1, 2), params={"theta": 0.2}),
        Instruction("rzz", (2, 3), params={"theta": 0.3}),
        Instruction("rx", (3,), params={"theta": 0.4}),
        Instruction("rzz", (1, 0), params={"theta": 0.5}),
        Instruction(
            "rzz",
            (0, 1),
            params={"theta": 0.6},
            metadata={"is_channel": True},
        ),
        Instruction("rzz", (3, 4), params={"theta": 0.7}),
        Instruction("rzz", (0, 2), params={"theta": 0.8}),
        Instruction("rzz", (4, 5), params={"theta": 0.9}),
    )
    schedule = MPSForwardInstructionSchedule(
        instruction_order=tuple(range(len(instructions))),
        wave_count=1,
        reordered_instruction_count=0,
        instruction_waves=(0,) * len(instructions),
    )

    batches = forward._rank_local_two_site_batches(
        instructions,
        ownership=((0, 1, 2, 3), (4, 5)),
        schedule=schedule,
        rank=0,
    )

    # The two even bonds are packed. The overlapping odd bond stays on the
    # ordinary path, as do reversed, channel, non-adjacent, and cross-rank gates.
    assert batches == {0: (0, 2)}


def test_rank_local_one_site_batches_respect_waves_ownership_and_barriers() -> None:
    instructions = (
        Instruction("x", (0,)),
        Instruction("h", (1,)),
        Instruction("x", (2,)),
        Instruction("h", (3,)),
        Instruction(
            "x",
            (0,),
            metadata={"is_channel": True},
        ),
        Instruction("x", (4,)),
        Instruction("x", (0,)),
        Instruction("h", (1,)),
        Instruction(
            "x",
            (2,),
            metadata={"opaque": True},
        ),
        Instruction("x", (2,)),
        Instruction("h", (3,)),
        Instruction("x", (0,)),
    )
    schedule = MPSForwardInstructionSchedule(
        instruction_order=tuple(range(len(instructions))),
        wave_count=1,
        reordered_instruction_count=0,
        instruction_waves=(0,) * len(instructions),
    )

    batches = forward._rank_local_one_site_batches(
        instructions,
        ownership=((0, 1, 2, 3), (4, 5)),
        schedule=schedule,
        rank=0,
    )

    # Each group contains only same-rank, same-wave, disjoint-wire gates and
    # keeps their scheduled order. Channels and metadata-bearing operations
    # split the packing segments, while cross-rank gates never enter a batch.
    assert batches == {
        0: (0, 1, 2, 3),
        6: (6, 7),
        9: (9, 10, 11),
    }
    for group in batches.values():
        assert len({int(instructions[index].wires[0]) for index in group}) == len(group)
        assert list(group) == sorted(group)
        for index in group:
            assert instructions[index].wires[0] < 4
            assert not instructions[index].metadata


def test_rank_local_one_site_batches_are_disabled_without_dependency_waves() -> None:
    instructions = (
        Instruction("x", (0,)),
        Instruction("h", (1,)),
    )
    schedule = MPSForwardInstructionSchedule(
        instruction_order=(0, 1),
        wave_count=2,
        reordered_instruction_count=0,
        policy="compiled_layer_order",
    )

    assert (
        forward._rank_local_one_site_batches(
            instructions,
            ownership=((0, 1),),
            schedule=schedule,
            rank=0,
        )
        == {}
    )


def test_rank_local_batches_are_disabled_without_dependency_waves() -> None:
    instructions = (
        Instruction("rzz", (0, 1), params={"theta": 0.1}),
        Instruction("rzz", (2, 3), params={"theta": 0.2}),
    )
    schedule = MPSForwardInstructionSchedule(
        instruction_order=(0, 1),
        wave_count=2,
        reordered_instruction_count=0,
        policy="compiled_layer_order",
    )

    assert (
        forward._rank_local_two_site_batches(
            instructions,
            ownership=((0, 1, 2, 3),),
            schedule=schedule,
            rank=0,
        )
        == {}
    )


def _configure_single_rank_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(forward.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(forward.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(forward.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(forward._placement, "resolve_local_world_size", lambda _: 1)
    monkeypatch.setattr(forward.dist, "all_gather", lambda *args, **kwargs: None)
    monkeypatch.setattr(forward, "all_gather_json", lambda records: (records,))
    monkeypatch.setattr(
        forward,
        "canonicalize_rank_owned_mps",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(forward, "_global_mps_layout", lambda _: ((), (0,)))


def _dense_state_from_result(
    result: forward.TorchDistributedMPSForwardResult,
) -> torch.Tensor:
    tensors = result.shard_state.local_tensors
    wires = sorted(tensors)
    dense = tensors[wires[0]][0]
    for wire in wires[1:]:
        dense = torch.tensordot(dense, tensors[wire][0], dims=([-1], [0]))
    return dense.squeeze(-1)


@pytest.mark.parametrize("one_site_name", ["ry", "prebuilt"])
@pytest.mark.parametrize("max_bond", [None, 2])
def test_batched_rank_local_execution_matches_individual_path(
    monkeypatch: pytest.MonkeyPatch,
    max_bond: int | None,
    one_site_name: str,
) -> None:
    _configure_single_rank_forward(monkeypatch)
    circuit = fq.Circuit(6, dtype=torch.complex128)
    for layer in range(2):
        for wire in range(6):
            theta = 0.17 + 0.03 * wire + 0.01 * layer
            if one_site_name == "ry":
                circuit.ry(wire, theta)
            else:
                cosine, sine = math.cos(theta), math.sin(theta)
                phase = 0.07 * wire - 0.05 * layer
                rotation = torch.tensor(
                    [
                        [cosine, -1j * sine],
                        [-1j * sine, cosine],
                    ],
                    dtype=torch.complex128,
                )
                unitary = rotation @ torch.diag(
                    torch.exp(
                        1j * torch.tensor([phase, -phase], dtype=torch.complex128)
                    )
                )
                circuit.any(wire, matrix=unitary, name="prebuilt")
        for wire in range(5):
            circuit.rzz(wire, wire + 1, 0.11 + 0.02 * wire + 0.013 * layer)

    original_one_site_batches = forward._rank_local_one_site_batches
    original_two_site_batches = forward._rank_local_two_site_batches
    monkeypatch.setattr(
        forward,
        "_rank_local_one_site_batches",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        forward,
        "_rank_local_two_site_batches",
        lambda *args, **kwargs: {},
    )
    individual = forward.execute_torch_distributed_mps_forward(
        circuit,
        rebalance_threshold=float("inf"),
        dtype=torch.complex128,
        max_bond=max_bond,
    )
    one_site_batch_calls = 0
    two_site_batch_calls = 0

    def count_one_site_bucket(*args, **kwargs):
        nonlocal one_site_batch_calls
        one_site_batch_calls += 1
        assert kwargs["compile_ry"] is False
        return original_one_site_bucket(*args, **kwargs)

    def count_two_site_bucket(*args, **kwargs):
        nonlocal two_site_batch_calls
        two_site_batch_calls += 1
        assert kwargs["compiled"] is False
        assert kwargs["isolate_factorizations"] is False
        return original_two_site_bucket(*args, **kwargs)

    original_one_site_bucket = forward.apply_mps_one_site_bucket
    original_two_site_bucket = forward.apply_compiled_mps_two_site_bucket
    monkeypatch.setattr(
        forward, "_rank_local_one_site_batches", original_one_site_batches
    )
    monkeypatch.setattr(
        forward, "_rank_local_two_site_batches", original_two_site_batches
    )
    monkeypatch.setattr(forward, "apply_mps_one_site_bucket", count_one_site_bucket)
    monkeypatch.setattr(
        forward,
        "apply_compiled_mps_two_site_bucket",
        count_two_site_bucket,
    )
    batched = forward.execute_torch_distributed_mps_forward(
        circuit,
        rebalance_threshold=float("inf"),
        dtype=torch.complex128,
        max_bond=max_bond,
    )

    assert one_site_batch_calls > 0
    assert two_site_batch_calls > 0
    actual = _dense_state_from_result(batched)
    expected = _dense_state_from_result(individual)
    fidelity_error = 1.0 - float(
        (actual.conj() * expected).sum().abs().square()
        / (actual.abs().square().sum() * expected.abs().square().sum())
    )
    assert fidelity_error <= 1e-5
    assert batched.local_gate_count == individual.local_gate_count
    assert len(batched.truncation_records) == len(individual.truncation_records)
    batched_records = {
        (record["bond"], record["source"]) for record in batched.truncation_records
    }
    individual_records = {
        (record["bond"], record["source"]) for record in individual.truncation_records
    }
    assert batched_records == individual_records


@pytest.mark.parametrize(
    "reason",
    ["empty", "single", "channel", "wrong_matrix_shape", "non_tensor_matrix"],
)
def test_degenerate_and_unproved_inputs_remain_in_input_order(reason: str) -> None:
    if reason == "empty":
        instructions = ()
    elif reason == "single":
        instructions = ensure_circuit_ir(fq.Circuit(2).rzz(0, 1, 0.2)).instructions
    else:
        instruction = ensure_circuit_ir(fq.Circuit(2).rzz(0, 1, 0.2)).instructions[0]
        if reason == "channel":
            instructions = (
                instruction.__class__(
                    instruction.name,
                    instruction.wires,
                    params=instruction.params,
                    metadata={"is_channel": True},
                ),
            )
        elif reason == "wrong_matrix_shape":
            malformed = object.__new__(instruction.__class__)
            object.__setattr__(malformed, "name", "prebuilt")
            object.__setattr__(malformed, "wires", (0, 1))
            object.__setattr__(malformed, "params", {})
            object.__setattr__(
                malformed,
                "matrix",
                torch.eye(2, dtype=torch.complex64),
            )
            object.__setattr__(malformed, "metadata", {})
            instructions = (malformed,)
        else:
            malformed = object.__new__(instruction.__class__)
            object.__setattr__(malformed, "name", "prebuilt")
            object.__setattr__(malformed, "wires", (0, 1))
            object.__setattr__(malformed, "params", {})
            object.__setattr__(malformed, "matrix", [[1, 0], [0, 1]])
            object.__setattr__(malformed, "metadata", {})
            instructions = (malformed,)

    schedule = plan_mps_forward_schedule(instructions)

    assert schedule.instruction_order == tuple(range(len(instructions)))


def test_exact_cap_proof_uses_original_order_and_full_thin_ranks() -> None:
    # Successive sweeps raise the middle bond from two to four.
    bonds = [(i, left) for i, left in enumerate((0, 1, 2, 0, 1))]
    assert forward._fits_exact_sweep(bonds[:-1], 4, 2)
    assert not forward._fits_exact_sweep(bonds, 4, 3)
    assert forward._fits_exact_sweep(bonds, 4, 4)
    assert not forward._fits_exact_sweep([(0, 0)], 2, 1)


def test_canonical_product_prefix_preserves_thin_shapes_and_stops_at_cap() -> None:
    from flagquantum.runtime.executors.mps.canonicalization import _TruncationSweep
    from flagquantum.runtime.executors.mps.p2p_transport import TORCH_DISTRIBUTED_P2P

    # The middle cut starts at one, but its neighbors already have dimension
    # two. A two-term expansion there would disagree with the predicted four.
    cuts = [(2, 0), (5, 2), (8, 1), (11, 4)]
    sweep = _TruncationSweep(6, 4, TORCH_DISTRIBUTED_P2P)
    assert sweep.product_prefix(cuts) == {2: 2, 5: 2, 11: 2}
    assert sweep.bonds == [1] * 7
    limited = _TruncationSweep(6, 3, TORCH_DISTRIBUTED_P2P)
    assert limited.product_prefix(cuts) == {2: 2, 5: 2}
    assert limited.product_prefix(cuts, compact=True) == {2: 2, 5: 2, 8: 2, 11: 2}
    # A second rotation on the middle cut could need four terms. Do not
    # resume the product plan on the untouched cut after that projection.
    assert limited.product_prefix(cuts[:3] + [(9, 1), (11, 4)], compact=True) == {
        2: 2,
        5: 2,
        8: 2,
    }
    assert _TruncationSweep(6, 1, TORCH_DISTRIBUTED_P2P).product_prefix(cuts) == {}


@pytest.mark.parametrize(
    "cuts,accepted",
    [
        ([0, 1, 2, 0, 1, 2], True),
        ([2, 1, 0, 0, 1, 2], True),
        ([0, 1, 2, 1, 2], False),
        ([0, 1, 2, 0, 2, 1], False),
        ([0, 1, 2], False),
        ([], False),
    ],
)
def test_stationary_sweep_requires_complete_passes(cuts, accepted):
    assert scheduling._full_rotation_sweeps(list(enumerate(cuts)), 4) is accepted


def test_independent_sweeps_require_isolated_truncating_shards() -> None:
    shards = ((0, 1, 2), (3, 4))
    cuts = [(0, 0), (1, 3), (2, 1)]
    order = scheduling._independent_sweep_order
    expected = [(0, 0), (3, 1), (0, 0)]
    assert order(cuts, shards, 1) == expected
    assert order(cuts + [(3, 2)], shards, 1) == expected
    assert order(list(enumerate(range(4))), shards, 1) is None
    assert order(cuts[:1], shards, 1) is None
    assert order(cuts, shards, None) is None
    assert order(cuts, shards, 8) is None


@pytest.mark.parametrize("cap", [128, 256, 512, 1024])
def test_center_projection_requires_saturated_balanced_sweeps(
    cap: int,
) -> None:
    half = cap.bit_length()
    left = tuple(range(half))
    right = tuple(range(half, 2 * half))
    cuts = list(enumerate(list(range(2 * half - 1)) * 2))
    rotations = {"rz", "rxx", "ryy", "rzz"}
    policy = scheduling._center_projection_policy
    assert policy(cuts, (left, right), cap, rotations, "gloo") == (True, True)
    assert policy(cuts, (left, right), cap, rotations, "nccl") == (True, cap >= 256)
    for axis in ("rx", "ry"):
        dense = rotations | {axis}
        assert policy(cuts, (left, right), cap, dense, "nccl") == (True, False)
        assert policy(cuts, (left, right), cap, dense, "gloo") == (
            cap <= 512,
            False,
        )
    uneven = (left[:-1], (left[-1],) + right)
    assert policy(cuts, uneven, cap, rotations, "nccl") == (False, False)
    span = 2 * half - 1
    for sequence in (cuts[::-1], cuts[:span] + cuts[span:][::-1]):
        assert policy(sequence, (left, right), cap, rotations, "gloo") == (True, True)
        assert policy(sequence, (left, right), cap, rotations, "nccl") == (
            cap >= 256,
            cap >= 256,
        )
        assert policy(sequence, (left, right), cap, rotations | {"rx"}, "nccl") == (
            False,
            False,
        )
        assert policy(sequence[:-1], (left, right), cap, rotations, "gloo") == (
            False,
            False,
        )
    assert policy(cuts, (left, right), cap, rotations, "other") == (False, False)


def test_prefix_tracks_group_norms_across_reporting_ranks() -> None:
    shards = ((0, 1), (4, 3), (4, 5), (6, 7))
    cuts = list(enumerate([1, 5, 0, 2, 4, 6, 3, 0]))
    assert scheduling._independent_sweep_order(cuts, shards, 1) == [
        (0, 0),
        (4, 2),
        (0, 0),
        (0, 1),
        (4, 2),
        (4, 3),
    ]
    # Both reporters belong to a single component.
    assert scheduling._independent_sweep_order([(0, 1), (1, 2)], shards, 1) is None


def test_prefix_can_end_at_an_interior_cut() -> None:
    shards = ((0, 1, 2, 3), (4, 5, 6, 7))
    cuts = list(enumerate([0, 4, 2, 6, 1, 3, 5]))
    assert scheduling._independent_sweep_order(cuts, shards, 1) == [
        (0, 0),
        (4, 1),
        (2, 0),
        (6, 1),
    ]


@pytest.mark.parametrize("sites", [8, 9, 32])
@pytest.mark.parametrize("start", [0, 1])
def test_brickwork_requires_complete_alternating_layers(sites, start):
    layers = [list(range((start + i) % 2, sites - 1, 2)) for i in range(5)]
    layers[1].reverse()
    layers[2].reverse()
    cuts = sum(layers, [])
    assert scheduling._brickwork_sweeps(list(enumerate(cuts)), sites)
    for invalid in (
        cuts[:-1],
        cuts[1:],
        cuts[:2] + cuts[1:],
        layers[0] + layers[0] + cuts,
        layers[0] + layers[1],
        [cuts[0], cuts[2], cuts[1], *cuts[3:]],
    ):
        assert not scheduling._brickwork_sweeps(list(enumerate(invalid)), sites)


@pytest.mark.parametrize("cap", [128, 256, 512])
@pytest.mark.parametrize("batch", [2, 4])
def test_batch_plan_only_shares_brickwork_at_a_single_center(cap, batch):
    def plan(n, ranks=2, size=batch, limit=cap):
        cuts = [q for layer in range(6) for q in range(layer % 2, n - 1, 2)]
        return scheduling._shared_sweep_plan(
            list(enumerate(cuts)), n, ranks, size, limit
        )

    n = 2 * cap.bit_length()
    assert plan(n) == (True, True)
    assert plan(n, ranks=1) == (True, False)
    assert plan(n + 1) == (True, False)
    assert plan(n + 8) == (True, False)
    assert plan(n, ranks=4) == (False, False)
    assert plan(n, size=3) == (False, False)
    assert plan(n, limit=64) == (False, False)
    sweep = list(enumerate(list(range(n - 1)) * 4))
    assert scheduling._shared_sweep_plan(sweep, n, 2, batch, cap) == (False, True)
    assert scheduling._shared_sweep_plan(sweep, n, 1, batch, cap) == (False, False)


def test_canonical_sweep_keeps_exact_flanks_and_tracks_products() -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.mps.canonicalization import _TruncationSweep
    from flagquantum.runtime.executors.mps.p2p_transport import TORCH_DISTRIBUTED_P2P

    state = Mock(spec=forward.RankOwnedMPSState)
    sweep = _TruncationSweep(16, 64, TORCH_DISTRIBUTED_P2P)
    sweep.square_gauges = True
    sweep.bonds = [min(64, 1 << min(i, 16 - i)) for i in range(17)]
    sweep.first, sweep.last = 6, 14
    # Exact steps only update the interval and never read state tensors.
    sweep.prepare(state, 2, local_exact=True)
    assert sweep.identity and (sweep.first, sweep.last) == (6, 14)
    sweep.prepare(state, 13, local_exact=True)
    assert sweep.identity and (sweep.first, sweep.last) == (6, 13)
    sweep.prepare(state, 11, local_exact=True)
    assert sweep.identity and (sweep.first, sweep.last) == (6, 13)
    sweep.prepare(state, 2, product=True, local_exact=True)
    assert not sweep.identity and (sweep.first, sweep.last) == (2, 13)


def test_projected_lookahead_requires_an_aligned_unchanged_exterior() -> None:
    from unittest.mock import Mock, patch

    from flagquantum.runtime.executors.mps import lookahead
    from flagquantum.runtime.executors.mps.canonicalization import _TruncationSweep
    from flagquantum.runtime.executors.mps.p2p_transport import TORCH_DISTRIBUTED_P2P

    circuit = fq.Circuit(24)
    for left in range(12, 23, 2):
        circuit.rzz(left, left + 1, 0.3)
    gates = ensure_circuit_ir(circuit).instructions
    state = Mock(spec=forward.RankOwnedMPSState)
    state.rank = 1
    state.ownership = (tuple(range(12)), tuple(range(12, 24)))
    state.local_tensors = {i: torch.empty(0) for i in range(12, 24)}
    sweep = _TruncationSweep(24, 64, TORCH_DISTRIBUTED_P2P)
    sweep.square_gauges = True
    sweep.bonds = [min(64, 1 << min(i, 24 - i)) for i in range(25)]
    sweep.first, sweep.last = 10, 14
    # Cuts 12, 14 and 16 require projection. Cut 18 is the first exact pair.
    with patch.object(lookahead, "apply_rank_local_mps_instruction") as apply:
        assert (
            lookahead._projected_layer_work(state, gates, 0, {}, sweep, {}, {}) is None
        )
        sweep.last = 13
        lookahead._projected_layer_work(state, gates, 0, {}, sweep, {3: 1}, {})
        sweep.bonds[19] = 16
        lookahead._projected_layer_work(state, gates, 0, {}, sweep, {}, {})
        sweep.bonds[18:21] = [16, 32, 16]
        lookahead._projected_layer_work(state, gates, 0, {}, sweep, {}, {})
        apply.assert_not_called()


@pytest.mark.parametrize("cap", [128, 256, 512, 1024])
def test_two_parity_cuts_require_ascending_sweeps_and_aligned_ownership(
    cap: int,
) -> None:
    half = cap.bit_length()
    sites = tuple(range(2 * half + 1))
    owners = (sites[:half], sites[half:])
    cuts = list(enumerate(list(range(2 * half)) * 2))
    names = {"rz", "rxx", "ryy", "rzz"}
    plan = scheduling._center_projection_policy
    for layout in (owners, (sites,)):
        assert plan(cuts, layout, cap, names, "gloo") == (True, True)
        assert plan(cuts, layout, cap, names, "nccl") == (cap >= 256, cap >= 256)
        assert plan(cuts, layout, cap, names | {"rx"}, "gloo") == (False, False)
        assert plan(cuts[::-1], layout, cap, names, "nccl") == (False, False)
    shifted = (sites[: half + 1], sites[half + 1 :])
    assert plan(cuts, shifted, cap, names, "gloo") == (False, False)


def test_dense_projection_span_limits() -> None:
    span = scheduling._dense_projection_span
    for cap in (128, 256, 512, 1024):
        edge = cap.bit_length() - 1
        sites = 2 * edge + 3
        for ranks in (1, 2):
            assert span(sites, ranks, cap, {"ry", "rzz"}, "nccl") == (edge, edge + 1)
        assert span(sites - 1, 2, cap, {"rx"}, "nccl") is None
        assert span(sites + 6, 2, cap, {"rx"}, "nccl") is None
    assert span(23, 2, 1024, {"rx"}, "gloo") is None
    assert span(24, 2, 1024, {"rx"}, "nccl") is None
    assert span(24, 2, 256, {"rx"}, "gloo") == (8, 14)
    assert span(19, 3, 256, {"rx"}, "gloo") is None
    assert span(19, 2, 256, {"rz", "ryy"}, "gloo") is None
    assert span(19, 2, 256, {"rx"}, "custom") is None
    for limit in (None, 64, 192):
        assert span(19, 2, limit, {"rx"}, "gloo") is None


def test_dense_sweeps_keep_center_on_shared_site() -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.mps.canonicalization import _TruncationSweep
    from flagquantum.runtime.executors.mps.p2p_transport import TORCH_DISTRIBUTED_P2P

    state = Mock(spec=forward.RankOwnedMPSState)
    state.rank = 0
    state.ownership = (tuple(range(19)),)
    sweep = _TruncationSweep(19, 256, TORCH_DISTRIBUTED_P2P)
    sweep.square_gauges = sweep.bidirectional = True
    sweep.inward = (8, 9)
    sweep.bonds = [min(256, 1 << min(i, 19 - i)) for i in range(20)]
    sweep.first = sweep.last = 9
    for left in [*range(18), *reversed(range(18))]:
        sweep.prepare(state, left, local_exact=True)
        assert sweep.projecting == (left in (8, 9))
        if sweep.projecting:
            assert sweep.weights_left == (left == 9)
        assert sweep.first == sweep.last == 9
        assert sweep.steps == 0
