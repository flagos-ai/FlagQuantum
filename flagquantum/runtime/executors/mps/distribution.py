"""Cross-rank state exchange, collection, and MPS ownership rebalancing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import Instruction

from ....simulation.mps.rank_local import (
    apply_two_mps_tensors_with_info as _apply_two_mps_tensors_with_info,
)
from ....simulation.mps.rank_local import (
    tensor_nbytes as _tensor_nbytes,
)
from .state import RankOwnedMPSState, _owner, _weighted_ownership
from .transport import (
    ForwardTransportPlanEntry,
    _recv_tensor_payload_p2p,
    _recv_tensor_p2p,
    _send_tensor_payload_p2p,
    _send_tensor_p2p,
)

MPS_REBALANCE_POLICY_VERSION = "mps_rebalance_policy_v2"
MPS_REBALANCE_DEFAULT_MAX_INTERVAL = 32
MPS_REBALANCE_DEFAULT_CANDIDATE_RATIO = 0.8
MPS_REBALANCE_DEFAULT_CONFIRMATIONS = 3
MPS_REBALANCE_DEFAULT_COOLDOWN_GATES = 8


def _validate_forward_transport_plan_entry(
    entry: ForwardTransportPlanEntry,
    *,
    instruction_index: int,
    left_rank: int,
    right_rank: int,
    left_wire: int,
    right_wire: int,
) -> None:
    expected = (
        int(instruction_index),
        int(left_rank),
        int(right_rank),
        int(left_wire),
        int(right_wire),
    )
    actual = (
        int(entry.instruction_index),
        int(entry.left_rank),
        int(entry.right_rank),
        int(entry.left_wire),
        int(entry.right_wire),
    )
    if actual != expected:
        raise RuntimeError(
            "MPS forward transport plan mismatch before P2P: "
            f"expected (instruction,left_rank,right_rank,left_wire,right_wire) "
            f"{expected}, plan has {actual}"
        )


def apply_rank_boundary_gate(
    state: RankOwnedMPSState,
    instruction: Instruction,
    matrix: torch.Tensor,
    *,
    instruction_index: int | None = None,
    transport_plan_entry: ForwardTransportPlanEntry | None = None,
    transport_observations: list[dict[str, Any]] | None = None,
) -> tuple[int, int, dict[str, Any] | None]:
    """Execute one adjacent two-site gate whose tensors have different owners."""
    if (
        transport_plan_entry is not None
        and transport_observations is not None
    ):
        raise ValueError(
            "MPS forward boundary cannot use a hot transport plan and "
            "record cold observations in the same event"
        )
    first, second = (int(wire) for wire in instruction.wires)
    left_wire, right_wire = sorted((first, second))
    left_rank = state.owner(left_wire)
    right_rank = state.owner(right_wire)
    if transport_plan_entry is not None:
        if instruction_index is None:
            raise ValueError(
                "hot MPS forward transport plans require instruction_index"
            )
        _validate_forward_transport_plan_entry(
            transport_plan_entry,
            instruction_index=instruction_index,
            left_rank=left_rank,
            right_rank=right_rank,
            left_wire=left_wire,
            right_wire=right_wire,
        )
    if transport_observations is not None and instruction_index is None:
        raise ValueError(
            "MPS forward transport observations require instruction_index"
        )
    reference = next(iter(state.local_tensors.values()))
    sent_bytes = 0
    record = None
    observation: ForwardTransportPlanEntry | None = None
    hot = transport_plan_entry is not None
    if state.rank == right_rank:
        right = state.local_tensors[right_wire]
        request_shape = tuple(int(dimension) for dimension in right.shape)
        sent_bytes += _tensor_nbytes(right)
        if hot:
            assert transport_plan_entry is not None
            _send_tensor_payload_p2p(
                right,
                dst=left_rank,
                expected_shape=transport_plan_entry.request_shape,
                diagnostic=(
                    f"direction=payload_only_send,peer={left_rank},"
                    f"instruction={instruction_index},"
                    f"planned_shape={transport_plan_entry.request_shape}"
                ),
            )
            updated = _recv_tensor_payload_p2p(
                src=left_rank,
                reference=right,
                expected_shape=transport_plan_entry.response_shape,
                diagnostic=(
                    f"direction=payload_only_receive,peer={left_rank},"
                    f"instruction={instruction_index},"
                    f"planned_shape={transport_plan_entry.response_shape}"
                ),
            )
        else:
            _send_tensor_p2p(right, dst=left_rank)
            updated = _recv_tensor_p2p(src=left_rank, reference=right)
        response_shape = tuple(int(dimension) for dimension in updated.shape)
        state.local_tensors[right_wire] = updated
        sent_bytes += _tensor_nbytes(updated)
        if transport_observations is not None:
            assert instruction_index is not None
            observation = ForwardTransportPlanEntry(
                instruction_index=instruction_index,
                left_rank=left_rank,
                right_rank=right_rank,
                left_wire=left_wire,
                right_wire=right_wire,
                request_shape=request_shape,
                response_shape=response_shape,
            )
    elif state.rank == left_rank:
        left = state.local_tensors[left_wire]
        if hot:
            assert transport_plan_entry is not None
            right = _recv_tensor_payload_p2p(
                src=right_rank,
                reference=reference,
                expected_shape=transport_plan_entry.request_shape,
                diagnostic=(
                    f"direction=payload_only_receive,peer={right_rank},"
                    f"instruction={instruction_index},"
                    f"planned_shape={transport_plan_entry.request_shape}"
                ),
            )
        else:
            right = _recv_tensor_p2p(src=right_rank, reference=reference)
        request_shape = tuple(int(dimension) for dimension in right.shape)
        received_bytes = _tensor_nbytes(right)
        left, right, split_info = _apply_two_mps_tensors_with_info(
            left,
            right,
            matrix,
            state.config,
            reverse=first > second,
        )
        response_shape = tuple(int(dimension) for dimension in right.shape)
        state.local_tensors[left_wire] = left
        record = {
            **dict(split_info),
            "bond": left_wire,
            "source": "rank_boundary_gate",
        }
        if hot:
            assert transport_plan_entry is not None
            _send_tensor_payload_p2p(
                right,
                dst=right_rank,
                expected_shape=transport_plan_entry.response_shape,
                diagnostic=(
                    f"direction=payload_only_send,peer={right_rank},"
                    f"instruction={instruction_index},"
                    f"planned_shape={transport_plan_entry.response_shape}"
                ),
            )
        else:
            _send_tensor_p2p(right, dst=right_rank)
        sent_bytes += received_bytes + _tensor_nbytes(right)
        if transport_observations is not None:
            assert instruction_index is not None
            observation = ForwardTransportPlanEntry(
                instruction_index=instruction_index,
                left_rank=left_rank,
                right_rank=right_rank,
                left_wire=left_wire,
                right_wire=right_wire,
                request_shape=request_shape,
                response_shape=response_shape,
            )
    if observation is not None and transport_observations is not None:
        transport_observations.append(observation.to_metadata())
    messages = 2 if state.rank in {left_rank, right_rank} else 0
    return messages, sent_bytes, record


def _device_footprint(state: RankOwnedMPSState, qubit: int) -> torch.Tensor:
    """One site's byte footprint as a device scalar, on the state's device.

    The footprint is `numel * element_size`, which the host already knows from
    the tensor's shape and dtype, so stating it reads nothing back from the
    device. Writing that integer into a device vector would instead lift a fresh
    device scalar per site, which a profiler reports as one host-to-device copy
    per site inside whatever region asked for the footprint. Multiplying a
    device scalar by the same integer passes it as a kernel argument, so the
    vector assembles on the device and the collective below is the only
    interchange this accounting performs.
    """

    reference = next(iter(state.local_tensors.values()))
    tensor = state.local_tensors.get(qubit)
    if tensor is None:
        return torch.zeros((), dtype=torch.int64, device=reference.device)
    one = torch.ones((), dtype=torch.int64, device=reference.device)
    return one * _tensor_nbytes(tensor)


def global_mps_tensor_bytes(state: RankOwnedMPSState) -> tuple[int, ...]:
    """Collect the current per-site tensor footprint on every rank."""
    sizes = torch.stack(
        [_device_footprint(state, qubit) for qubit in range(state.n_qubits)]
    )
    dist.all_reduce(sizes)
    return tuple(int(value) for value in sizes.tolist())


def global_mps_bond_dimensions(state: RankOwnedMPSState) -> tuple[int, ...]:
    """Collect the current internal bond dimensions on every rank."""
    reference = next(iter(state.local_tensors.values()))
    entries: list[torch.Tensor] = []
    for qubit in range(max(0, state.n_qubits - 1)):
        tensor = state.local_tensors.get(qubit)
        if tensor is None:
            entries.append(torch.zeros((), dtype=torch.int64, device=reference.device))
        else:
            one = torch.ones((), dtype=torch.int64, device=reference.device)
            entries.append(one * int(tensor.shape[3]))
    dimensions = torch.stack(entries)
    dist.all_reduce(dimensions)
    return tuple(int(value) for value in dimensions.tolist())


def mps_rank_load_ratio(
    tensor_bytes: Sequence[int],
    ownership: Sequence[Sequence[int]],
) -> float:
    """Return the max/min ratio across ranks with positive measured load."""

    rank_bytes = [
        sum(int(tensor_bytes[wire]) for wire in wires)
        for wires in ownership
    ]
    positive = [value for value in rank_bytes if value > 0]
    if not positive:
        return 1.0
    return max(positive) / min(positive)


@dataclass(frozen=True)
class MPSRebalancePolicy:
    """Deterministic plan-aware controls for distributed MPS migration."""

    threshold: float = 1.5
    minimum_interval: int = 1
    maximum_interval: int = MPS_REBALANCE_DEFAULT_MAX_INTERVAL
    maximum_candidate_ratio: float = MPS_REBALANCE_DEFAULT_CANDIDATE_RATIO
    confirmation_observations: int = MPS_REBALANCE_DEFAULT_CONFIRMATIONS
    cooldown_two_site_gates: int = MPS_REBALANCE_DEFAULT_COOLDOWN_GATES
    version: str = MPS_REBALANCE_POLICY_VERSION

    def __post_init__(self) -> None:
        threshold = float(self.threshold)
        if math.isnan(threshold):
            raise ValueError("rebalance_threshold must not be NaN")
        if (
            isinstance(self.minimum_interval, bool)
            or not isinstance(self.minimum_interval, int)
            or self.minimum_interval <= 0
        ):
            raise ValueError("rebalance_interval must be a positive integer")
        if (
            isinstance(self.maximum_interval, bool)
            or not isinstance(self.maximum_interval, int)
            or self.maximum_interval < self.minimum_interval
        ):
            raise ValueError(
                "maximum_interval must be an integer at least minimum_interval"
            )
        if not 0.0 < float(self.maximum_candidate_ratio) <= 1.0:
            raise ValueError(
                "maximum_candidate_ratio must be in the interval (0, 1]"
            )
        if (
            isinstance(self.confirmation_observations, bool)
            or not isinstance(self.confirmation_observations, int)
            or self.confirmation_observations <= 0
        ):
            raise ValueError(
                "confirmation_observations must be a positive integer"
            )
        if (
            isinstance(self.cooldown_two_site_gates, bool)
            or not isinstance(self.cooldown_two_site_gates, int)
            or self.cooldown_two_site_gates < 0
        ):
            raise ValueError(
                "cooldown_two_site_gates must be a non-negative integer"
            )
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("rebalance policy version must be a non-empty string")

    @property
    def enabled(self) -> bool:
        return not math.isinf(float(self.threshold))

    def metadata(self) -> dict[str, Any]:
        threshold = float(self.threshold)
        return {
            "version": self.version,
            "threshold": "inf" if math.isinf(threshold) else threshold,
            "minimum_interval": int(self.minimum_interval),
            "maximum_interval": int(self.maximum_interval),
            "maximum_candidate_ratio": float(self.maximum_candidate_ratio),
            "confirmation_observations": int(self.confirmation_observations),
            "cooldown_two_site_gates": int(self.cooldown_two_site_gates),
        }


@dataclass(frozen=True)
class MPSRebalanceCandidate:
    ownership: tuple[tuple[int, ...], ...]
    current_rank_bytes: tuple[int, ...]
    candidate_rank_bytes: tuple[int, ...]
    current_ratio: float
    candidate_ratio: float


@dataclass(frozen=True)
class MPSRebalanceCheckOutcome:
    candidate: MPSRebalanceCandidate | None
    migration_ownership: tuple[tuple[int, ...], ...] | None
    confirmation_count: int


@dataclass(frozen=True)
class MPSRebalanceEvent:
    """One scheduled footprint check, including an applied migration."""

    event_index: int
    two_site_gate_count: int
    ownership: tuple[tuple[int, ...], ...]
    per_site_bytes: tuple[int, ...]
    current_rank_bytes: tuple[int, ...]
    current_ratio: float
    candidate_ownership: tuple[tuple[int, ...], ...] | None
    candidate_rank_bytes: tuple[int, ...] | None
    candidate_ratio: float | None
    confirmation_count: int
    confirmed: bool
    migrated: bool
    migration_sites: int
    migration_payload_bytes: int
    migration_messages: int
    migration_bytes: int
    cooldown_until_two_site_gate: int
    next_check_gate: int

    def to_metadata(self) -> dict[str, Any]:
        return {
            "event_index": int(self.event_index),
            "two_site_gate_count": int(self.two_site_gate_count),
            "ownership": [
                [int(wire) for wire in shard] for shard in self.ownership
            ],
            "per_site_bytes": [int(value) for value in self.per_site_bytes],
            "current_rank_bytes": [
                int(value) for value in self.current_rank_bytes
            ],
            "current_ratio": float(self.current_ratio),
            "candidate_ownership": (
                None
                if self.candidate_ownership is None
                else [
                    [int(wire) for wire in shard]
                    for shard in self.candidate_ownership
                ]
            ),
            "candidate_rank_bytes": (
                None
                if self.candidate_rank_bytes is None
                else [int(value) for value in self.candidate_rank_bytes]
            ),
            "candidate_ratio": (
                None
                if self.candidate_ratio is None
                else float(self.candidate_ratio)
            ),
            "confirmation_count": int(self.confirmation_count),
            "confirmed": bool(self.confirmed),
            "migrated": bool(self.migrated),
            "migration_sites": int(self.migration_sites),
            "migration_payload_bytes": int(self.migration_payload_bytes),
            "migration_messages": int(self.migration_messages),
            "migration_bytes": int(self.migration_bytes),
            "cooldown_until_two_site_gate": int(
                self.cooldown_until_two_site_gate
            ),
            "next_check_gate": int(self.next_check_gate),
        }


def evaluate_mps_rebalance_candidate(
    tensor_bytes: Sequence[int],
    ownership: tuple[tuple[int, ...], ...],
    world_size: int,
    policy: MPSRebalancePolicy,
) -> MPSRebalanceCandidate | None:
    """Return a profitable new partition, or ``None`` when migration is waste."""

    sizes = tuple(int(value) for value in tensor_bytes)
    current_ratio = mps_rank_load_ratio(sizes, ownership)
    if not policy.enabled or current_ratio < float(policy.threshold):
        return None
    candidate_ownership = _weighted_ownership(sizes, world_size)
    if candidate_ownership == ownership:
        return None
    candidate_ratio = mps_rank_load_ratio(sizes, candidate_ownership)
    if candidate_ratio > current_ratio * float(policy.maximum_candidate_ratio):
        return None
    return MPSRebalanceCandidate(
        ownership=candidate_ownership,
        current_rank_bytes=tuple(
            sum(sizes[wire] for wire in wires) for wires in ownership
        ),
        candidate_rank_bytes=tuple(
            sum(sizes[wire] for wire in wires)
            for wires in candidate_ownership
        ),
        current_ratio=current_ratio,
        candidate_ratio=candidate_ratio,
    )


@dataclass
class MPSRebalanceController:
    """Adaptive backoff, confirmation, and cooldown state for one execution."""

    policy: MPSRebalancePolicy
    current_interval: int = field(init=False)
    next_check_gate: int = field(init=False)
    pending_ownership: tuple[tuple[int, ...], ...] | None = field(
        default=None,
        init=False,
    )
    confirmation_count: int = field(default=0, init=False)
    check_count: int = field(default=0, init=False)
    cooldown_until_two_site_gate: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.current_interval = self.policy.minimum_interval
        self.next_check_gate = self.policy.minimum_interval

    def should_check(self, two_site_gate_count: int) -> bool:
        return (
            self.policy.enabled
            and int(two_site_gate_count) >= self.next_check_gate
        )

    def _backoff_after_unprofitable_check(self, gate_count: int) -> None:
        self.pending_ownership = None
        self.confirmation_count = 0
        self.current_interval = min(
            self.policy.maximum_interval,
            self.current_interval * 2,
        )
        self.next_check_gate = gate_count + self.current_interval

    def observe_check(
        self,
        two_site_gate_count: int,
        tensor_bytes: Sequence[int],
        ownership: tuple[tuple[int, ...], ...],
        world_size: int,
    ) -> MPSRebalanceCheckOutcome:
        """Consume one due footprint check and advance the controller."""

        gate_count = int(two_site_gate_count)
        if not self.should_check(gate_count):
            raise ValueError("rebalance footprint check is not due")
        self.check_count += 1
        candidate = evaluate_mps_rebalance_candidate(
            tensor_bytes,
            ownership,
            world_size,
            self.policy,
        )
        if candidate is None:
            self._backoff_after_unprofitable_check(gate_count)
            return MPSRebalanceCheckOutcome(
                candidate=None,
                migration_ownership=None,
                confirmation_count=0,
            )

        if self.pending_ownership == candidate.ownership:
            self.confirmation_count += 1
        else:
            self.pending_ownership = candidate.ownership
            self.confirmation_count = 1
        self.current_interval = self.policy.minimum_interval
        if self.confirmation_count < self.policy.confirmation_observations:
            self.next_check_gate = gate_count + self.policy.minimum_interval
            return MPSRebalanceCheckOutcome(
                candidate=candidate,
                migration_ownership=None,
                confirmation_count=self.confirmation_count,
            )

        self.pending_ownership = None
        self.confirmation_count = 0
        self.cooldown_until_two_site_gate = (
            gate_count + self.policy.cooldown_two_site_gates
        )
        self.next_check_gate = (
            self.cooldown_until_two_site_gate
            + self.policy.minimum_interval
        )
        return MPSRebalanceCheckOutcome(
            candidate=candidate,
            migration_ownership=candidate.ownership,
            confirmation_count=self.policy.confirmation_observations,
        )


def migrate_mps_partitions(
    state: RankOwnedMPSState, ownership: tuple[tuple[int, ...], ...]
) -> tuple[int, int]:
    """Move site tensors to a new validated ownership plan."""
    old = state.ownership
    reference = next(iter(state.local_tensors.values()))
    messages = byte_count = 0
    for wire in range(state.n_qubits):
        source = _owner(old, wire)
        target = _owner(ownership, wire)
        if source == target:
            continue
        if state.rank == source:
            tensor = state.local_tensors.pop(wire)
            byte_count += _tensor_nbytes(tensor)
            messages += 1
            _send_tensor_p2p(tensor, dst=target)
        elif state.rank == target:
            tensor = _recv_tensor_p2p(src=source, reference=reference)
            state.local_tensors[wire] = tensor
            byte_count += _tensor_nbytes(tensor)
            messages += 1
    state.ownership = ownership
    return messages, byte_count


def observe_mps_rebalance(
    state: RankOwnedMPSState,
    controller: MPSRebalanceController,
    two_site_gate_count: int,
    *,
    event_log: list[dict[str, Any]] | None = None,
) -> tuple[bool, int, int]:
    """Run one controller-scheduled footprint check and migrate if confirmed."""

    if not controller.should_check(two_site_gate_count):
        return False, 0, 0
    previous_ownership = state.ownership
    sizes = global_mps_tensor_bytes(state)
    current_rank_bytes = tuple(
        sum(sizes[wire] for wire in shard)
        for shard in previous_ownership
    )
    current_ratio = mps_rank_load_ratio(sizes, previous_ownership)
    outcome = controller.observe_check(
        two_site_gate_count,
        sizes,
        previous_ownership,
        state.world_size,
    )
    if outcome.migration_ownership is None:
        if event_log is not None:
            event_log.append(
                MPSRebalanceEvent(
                    event_index=controller.check_count - 1,
                    two_site_gate_count=int(two_site_gate_count),
                    ownership=previous_ownership,
                    per_site_bytes=sizes,
                    current_rank_bytes=current_rank_bytes,
                    current_ratio=current_ratio,
                    candidate_ownership=(
                        None
                        if outcome.candidate is None
                        else outcome.candidate.ownership
                    ),
                    candidate_rank_bytes=(
                        None
                        if outcome.candidate is None
                        else outcome.candidate.candidate_rank_bytes
                    ),
                    candidate_ratio=(
                        None
                        if outcome.candidate is None
                        else outcome.candidate.candidate_ratio
                    ),
                    confirmation_count=int(outcome.confirmation_count),
                    confirmed=False,
                    migrated=False,
                    migration_sites=0,
                    migration_payload_bytes=0,
                    migration_messages=0,
                    migration_bytes=0,
                    cooldown_until_two_site_gate=(
                        controller.cooldown_until_two_site_gate
                    ),
                    next_check_gate=controller.next_check_gate,
                ).to_metadata()
            )
        return False, 0, 0
    moved_wires = tuple(
        wire
        for wire in range(state.n_qubits)
        if _owner(previous_ownership, wire)
        != _owner(outcome.migration_ownership, wire)
    )
    migration_payload_bytes = sum(sizes[wire] for wire in moved_wires)
    messages, byte_count = migrate_mps_partitions(
        state,
        outcome.migration_ownership,
    )
    if event_log is not None:
        event_log.append(
            MPSRebalanceEvent(
                event_index=controller.check_count - 1,
                two_site_gate_count=int(two_site_gate_count),
                ownership=previous_ownership,
                per_site_bytes=sizes,
                current_rank_bytes=current_rank_bytes,
                current_ratio=current_ratio,
                candidate_ownership=outcome.migration_ownership,
                candidate_rank_bytes=(
                    None
                    if outcome.candidate is None
                    else outcome.candidate.candidate_rank_bytes
                ),
                candidate_ratio=(
                    None
                    if outcome.candidate is None
                    else outcome.candidate.candidate_ratio
                ),
                confirmation_count=int(outcome.confirmation_count),
                confirmed=True,
                migrated=True,
                migration_sites=len(moved_wires),
                migration_payload_bytes=migration_payload_bytes,
                migration_messages=int(messages),
                migration_bytes=int(byte_count),
                cooldown_until_two_site_gate=(
                    controller.cooldown_until_two_site_gate
                ),
                next_check_gate=controller.next_check_gate,
            ).to_metadata()
        )
    return True, messages, byte_count


def rebalance_mps_if_needed(
    state: RankOwnedMPSState, threshold: float
) -> tuple[bool, int, int]:
    """Immediately apply a profitable rebalance for one-shot callers."""
    if threshold == float("inf"):
        # No ratio can cross an infinite threshold, so the footprint collective
        # below could only ever return "do not migrate". The compiled site
        # kernel path requires exactly this threshold, because its buckets are
        # sized for the plan and must not move between ranks mid-layer; paying
        # for a collective per two-site gate to re-confirm that would be work
        # the configuration cannot act on.
        return False, 0, 0
    sizes = global_mps_tensor_bytes(state)
    policy = MPSRebalancePolicy(threshold=threshold)
    candidate = evaluate_mps_rebalance_candidate(
        sizes,
        state.ownership,
        state.world_size,
        policy,
    )
    if candidate is None:
        return False, 0, 0
    messages, byte_count = migrate_mps_partitions(state, candidate.ownership)
    return True, messages, byte_count


__all__ = (
    "MPSRebalanceCandidate",
    "MPSRebalanceCheckOutcome",
    "MPSRebalanceController",
    "MPSRebalanceEvent",
    "MPSRebalancePolicy",
    "MPS_REBALANCE_POLICY_VERSION",
    "apply_rank_boundary_gate",
    "evaluate_mps_rebalance_candidate",
    "global_mps_bond_dimensions",
    "global_mps_tensor_bytes",
    "migrate_mps_partitions",
    "mps_rank_load_ratio",
    "observe_mps_rebalance",
    "rebalance_mps_if_needed",
)
