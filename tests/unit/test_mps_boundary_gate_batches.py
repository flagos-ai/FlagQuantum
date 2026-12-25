"""Pipelined boundary batches preserve rank-shared, disjoint site work."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Queue

import pytest
import torch

import flagquantum.runtime.executors.mps.forward as forward
from flagquantum.core.ir.circuit import Instruction
from flagquantum.runtime.executors.mps.distribution import (
    apply_rank_boundary_gate,
    apply_rank_boundary_gate_batch,
)
from flagquantum.runtime.executors.mps.scheduling import (
    MPSForwardInstructionSchedule,
    plan_mps_forward_schedule,
)
from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.rank_local import instruction_matrix_for_mps

pytestmark = pytest.mark.unit


def test_boundary_batches_group_same_wave_gates_across_shared_ranks() -> None:
    instructions = tuple(
        Instruction("rzz", wires, params={"theta": 0.07 * (index + 1)})
        for index, wires in enumerate(((1, 2), (3, 4), (5, 6)))
    )
    ownership = ((0, 1), (2, 3), (4, 5), (6, 7))
    schedule = plan_mps_forward_schedule(instructions, ownership=ownership)

    # The matching rounds are [bond 1, bond 5] followed by [bond 3]. The sites
    # of all three gates are disjoint, so rank sharing alone need not split them.
    assert schedule.instruction_order == (0, 2, 1)
    assert forward._rank_boundary_gate_batches(
        instructions,
        ownership,
        schedule,
    ) == {0: (0, 2, 1)}


def test_boundary_batches_keep_overlapping_chain_gates_separate() -> None:
    instructions = tuple(
        Instruction("rzz", (wire, wire + 1), params={"theta": 0.1 * wire})
        for wire in range(7)
    )
    ownership = tuple((wire,) for wire in range(8))
    schedule = plan_mps_forward_schedule(instructions, ownership=ownership)

    assert schedule.instruction_order == (0, 2, 4, 6, 1, 3, 5)
    assert forward._rank_boundary_gate_batches(
        instructions,
        ownership,
        schedule,
    ) == {0: (0, 2, 4, 6), 1: (1, 3, 5)}


def test_boundary_batches_accept_descending_adjacent_wire_order() -> None:
    instructions = (
        Instruction("rxx", (2, 1), params={"theta": 0.11}),
        Instruction("ryy", (4, 3), params={"theta": 0.23}),
    )
    ownership = tuple((wire,) for wire in range(5))
    schedule = plan_mps_forward_schedule(instructions, ownership=ownership)

    assert forward._rank_boundary_gate_batches(
        instructions,
        ownership,
        schedule,
    ) == {0: schedule.instruction_order}


def test_boundary_batches_flush_at_waves_and_non_boundary_instructions() -> None:
    instructions = (
        Instruction("rzz", (0, 1), params={"theta": 0.1}),
        Instruction("rx", (0,), params={"theta": 0.2}),
        Instruction("rzz", (2, 3), params={"theta": 0.3}),
    )
    ownership = ((0,), (1,), (2,), (3,))
    interleaved = MPSForwardInstructionSchedule(
        instruction_order=(0, 1, 2),
        wave_count=1,
        reordered_instruction_count=0,
        instruction_waves=(0, 0, 0),
    )
    assert (
        forward._rank_boundary_gate_batches(
            instructions,
            ownership,
            interleaved,
        )
        == {}
    )

    different_waves = MPSForwardInstructionSchedule(
        instruction_order=(0, 2),
        wave_count=2,
        reordered_instruction_count=0,
        instruction_waves=(0, 1, 1),
    )
    assert (
        forward._rank_boundary_gate_batches(
            instructions,
            ownership,
            different_waves,
        )
        == {}
    )

    no_wave_proof = MPSForwardInstructionSchedule(
        instruction_order=(0, 2),
        wave_count=1,
        reordered_instruction_count=0,
    )
    assert (
        forward._rank_boundary_gate_batches(
            instructions,
            ownership,
            no_wave_proof,
        )
        == {}
    )


def test_boundary_batches_split_cross_host_members_from_each_ipc_group() -> None:
    instructions = tuple(
        Instruction("rzz", (wire, wire + 1), params={"theta": 0.1 * wire})
        for wire in (3, 7, 11, 15, 19, 23, 27, 31)
    )
    ownership = tuple(tuple(range(4 * rank, 4 * rank + 4)) for rank in range(16))
    schedule = plan_mps_forward_schedule(instructions, ownership=ownership)

    assert forward._rank_boundary_gate_batches(
        instructions,
        ownership,
        schedule,
    ) == {0: schedule.instruction_order}
    assert forward._same_host_pipeline_boundary_gate_batches(
        instructions,
        ownership,
        schedule,
        local_world_size=8,
    ) == {0: tuple(member for member in schedule.instruction_order if member != 7)}


@dataclass
class _BoundedPipelineTransport:
    capacity_bytes: int
    supports_pipelined_boundary_batches = True

    def can_pipeline_boundary_batch(
        self,
        *,
        tensor_bytes: int,
        world_size: int,
        rank: int,
        local_world_size: int | None = None,
    ) -> bool:
        del local_world_size
        return world_size == 2 and rank == 0 and tensor_bytes <= self.capacity_bytes


def test_boundary_batch_eligibility_uses_global_max_bond_bound() -> None:
    transport = _BoundedPipelineTransport(capacity_bytes=128)

    # batch=1, max_bond=2, complex64: 1 * 2 * 2^2 * 8 = 64 bytes per site.
    assert forward._can_pipeline_boundary_batches(
        transport,
        batch_size=1,
        max_bond=2,
        element_size=8,
        world_size=2,
        rank=0,
    )
    # batch=2 exhausts the link capacity exactly.
    assert forward._can_pipeline_boundary_batches(
        transport,
        batch_size=2,
        max_bond=2,
        element_size=8,
        world_size=2,
        rank=0,
    )
    assert not forward._can_pipeline_boundary_batches(
        transport,
        batch_size=1,
        max_bond=3,
        element_size=8,
        world_size=2,
        rank=0,
    )
    assert not forward._can_pipeline_boundary_batches(
        transport,
        batch_size=1,
        max_bond=None,
        element_size=8,
        world_size=2,
        rank=0,
    )


@dataclass
class _QueueBroker:
    queues: dict[tuple[int, int], Queue[torch.Tensor]] = field(default_factory=dict)

    def channel(self, receiver: int, sender: int) -> Queue[torch.Tensor]:
        return self.queues.setdefault((receiver, sender), Queue())


class _QueueTransport:
    communication_primitive = "test.ordered_queue"
    supports_pipelined_boundary_batches = True

    def __init__(self, broker: _QueueBroker, rank: int) -> None:
        self._broker = broker
        self._rank = rank

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        self._broker.channel(dst, self._rank).put(tensor.detach().clone())

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        tensor = self._broker.channel(self._rank, src).get(timeout=5.0)
        return tensor.to(device=reference.device, dtype=reference.dtype)


def _states(
    sites: tuple[torch.Tensor, ...],
    ownership: tuple[tuple[int, ...], ...],
) -> dict[int, RankOwnedMPSState]:
    return {
        rank: RankOwnedMPSState(
            n_qubits=len(sites),
            bsz=1,
            rank=rank,
            world_size=len(ownership),
            config=MPSConfig(max_bond=8),
            local_tensors={wire: sites[wire].clone() for wire in owned_wires},
            ownership=ownership,
        )
        for rank, owned_wires in enumerate(ownership)
    }


def _run_individual(
    sites: tuple[torch.Tensor, ...],
    ownership: tuple[tuple[int, ...], ...],
    gates: tuple[tuple[int, Instruction, torch.Tensor], ...],
) -> tuple[
    dict[int, RankOwnedMPSState],
    dict[int, int],
    dict[int, int],
    dict[int, list[dict[str, object]]],
]:
    broker = _QueueBroker()
    states = _states(sites, ownership)

    def execute(
        rank: int,
    ) -> tuple[int, int, list[dict[str, object]]]:
        messages = byte_count = 0
        records: list[dict[str, object]] = []
        transport = _QueueTransport(broker, rank)
        for left_rank, instruction, matrix in gates:
            left_wire, right_wire = sorted(int(wire) for wire in instruction.wires)
            if rank not in (
                states[rank].owner(left_wire),
                states[rank].owner(right_wire),
            ):
                continue
            event_messages, event_bytes, record = apply_rank_boundary_gate(
                states[rank],
                instruction,
                matrix,
                transport=transport,
            )
            messages += event_messages
            byte_count += event_bytes
            if record is not None:
                records.append(record)
        return messages, byte_count, records

    with ThreadPoolExecutor(max_workers=len(ownership)) as executor:
        results = list(executor.map(execute, range(len(ownership))))
    return (
        states,
        {rank: result[0] for rank, result in enumerate(results)},
        {rank: result[1] for rank, result in enumerate(results)},
        {rank: result[2] for rank, result in enumerate(results)},
    )


def _run_batched(
    sites: tuple[torch.Tensor, ...],
    ownership: tuple[tuple[int, ...], ...],
    gates: tuple[tuple[int, Instruction, torch.Tensor], ...],
) -> tuple[
    dict[int, RankOwnedMPSState],
    dict[int, int],
    dict[int, int],
    dict[int, list[dict[str, object]]],
]:
    broker = _QueueBroker()
    states = _states(sites, ownership)

    def execute(
        rank: int,
    ) -> tuple[int, int, list[dict[str, object]]]:
        batch = []
        for _, instruction, matrix in gates:
            left_wire = min(int(wire) for wire in instruction.wires)
            batch.append(
                (
                    instruction,
                    matrix if states[rank].owner(left_wire) == rank else None,
                )
            )
        messages, byte_count, records = apply_rank_boundary_gate_batch(
            states[rank],
            tuple(batch),
            transport=_QueueTransport(broker, rank),
        )
        return messages, byte_count, list(records)

    with ThreadPoolExecutor(max_workers=len(ownership)) as executor:
        results = list(executor.map(execute, range(len(ownership))))
    return (
        states,
        {rank: result[0] for rank, result in enumerate(results)},
        {rank: result[1] for rank, result in enumerate(results)},
        {rank: result[2] for rank, result in enumerate(results)},
    )


def test_pipelined_batch_matches_individual_execution_with_shared_ranks() -> None:
    sites = tuple(
        torch.tensor(
            [0.2 + 0.03 * site, -0.4 + 0.05j * (site + 1)],
            dtype=torch.complex128,
        ).reshape(1, 1, 2, 1)
        for site in range(8)
    )
    ownership = ((0, 1), (2, 3), (4, 5), (6, 7))
    instructions = (
        Instruction("rxx", (1, 2), params={"theta": 0.37}),
        Instruction("ryy", (3, 4), params={"theta": -0.23}),
        Instruction("rxx", (5, 6), params={"theta": 0.19}),
    )
    gates = tuple(
        (
            min(instruction.wires),
            instruction,
            instruction_matrix_for_mps(
                instruction,
                bsz=1,
                device=torch.device("cpu"),
                dtype=torch.complex128,
            ),
        )
        for instruction in instructions
    )

    individual = _run_individual(sites, ownership, gates)
    batched = _run_batched(sites, ownership, gates)
    individual_states, individual_messages, individual_bytes, individual_records = (
        individual
    )
    batched_states, batched_messages, batched_bytes, batched_records = batched

    for rank, owned_wires in enumerate(ownership):
        for wire in owned_wires:
            torch.testing.assert_close(
                batched_states[rank].local_tensors[wire],
                individual_states[rank].local_tensors[wire],
                atol=0.0,
                rtol=0.0,
            )
        assert batched_messages[rank] == individual_messages[rank]
        assert batched_bytes[rank] == individual_bytes[rank] > 0
        assert batched_records[rank] == individual_records[rank]

    # The two interior ranks touch both neighbouring boundaries in one call,
    # including one right-owner and one left-owner role each.
    assert batched_messages == {0: 2, 1: 4, 2: 4, 3: 2}
    assert sum(batched_messages.values()) == 4 * len(instructions)
    assert sum(batched_bytes.values()) == sum(individual_bytes.values())


def test_pipelined_batch_rejects_overlapping_sites() -> None:
    sites = tuple(torch.zeros((1, 1, 2, 1), dtype=torch.complex64) for _ in range(4))
    ownership = ((0,), (1,), (2,), (3,))
    state = _states(sites, ownership)[0]
    matrix = torch.eye(4, dtype=torch.complex64)

    with pytest.raises(ValueError, match="cannot reuse a site"):
        apply_rank_boundary_gate_batch(
            state,
            (
                (Instruction("cx", (0, 1)), matrix),
                (Instruction("cx", (1, 2)), None),
            ),
            transport=_QueueTransport(_QueueBroker(), 0),
        )


def test_pipelined_batch_rejects_blocking_transport() -> None:
    sites = tuple(torch.zeros((1, 1, 2, 1), dtype=torch.complex64) for _ in range(2))
    ownership = ((0,), (1,))
    state = _states(sites, ownership)[0]

    class _BlockingTransport(_QueueTransport):
        supports_pipelined_boundary_batches = False

    with pytest.raises(ValueError, match="nonblocking-send"):
        apply_rank_boundary_gate_batch(
            state,
            (
                (
                    Instruction("cx", (0, 1)),
                    torch.eye(4, dtype=torch.complex64),
                ),
            ),
            transport=_BlockingTransport(_QueueBroker(), 0),
        )


def test_pipelined_batch_propagates_transport_failures() -> None:
    sites = tuple(torch.zeros((1, 1, 2, 1), dtype=torch.complex64) for _ in range(2))
    ownership = ((0,), (1,))
    state = _states(sites, ownership)[1]

    class _FailingSendTransport(_QueueTransport):
        def send(self, tensor: torch.Tensor, *, dst: int) -> None:
            del tensor, dst
            raise RuntimeError("injected transport failure")

    with pytest.raises(RuntimeError, match="injected transport failure"):
        apply_rank_boundary_gate_batch(
            state,
            ((Instruction("cx", (0, 1)), None),),
            transport=_FailingSendTransport(_QueueBroker(), 1),
        )
