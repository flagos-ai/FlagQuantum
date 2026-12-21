"""Configuration, compiled schedules, and results for MPS numerics."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import torch

from flagquantum.core.ir.circuit import Instruction

_MPS_SCHEDULE_CACHE_MAXSIZE = 256
_MPS_SCHEDULE_CACHE_LOCK = Lock()
_MPS_INSTRUCTION_SCHEDULE_CACHE: OrderedDict[
    tuple[Any, ...], tuple[tuple[int, ...], ...]
] = OrderedDict()

# The record the pair-split primitives return alongside the two factors. Every
# producer fills the four core keys; the SVD path adds the two that describe how
# it approximated, and only when it actually truncated, so they are optional.
MpsSplitMethod = Literal[
    "qr",
    "svd",
    "exact_autograd",
    "identity_left_gauge",
    "identity_right_gauge",
]


class _MpsSplitInfoCore(TypedDict):
    method: MpsSplitMethod
    rank: int
    original_rank: int
    discarded_weight: float


class MpsSplitInfo(_MpsSplitInfoCore, total=False):
    gradient_method: Literal["projected_stop_subspace", "none"]
    singular_value_gap: float


#: What a backward pass may do through a bond split that discarded weight.
TruncatedGradient = Literal["refuse", "projected_stop_subspace"]


@dataclass(frozen=True)
class MPSConfig:
    max_bond: int | None = None
    cutoff: float = 0.0
    dense_observable_qubits: int = 12
    svd_driver: str | None = "gesvd"
    #: What a backward pass may do when a bond split discarded weight. The split
    #: keeps the retained subspace fixed and lets autograd differentiate
    #: ``U_r^H A``; that equals the derivative of the forward map only when the
    #: projector is the identity. ``"refuse"`` stops the backward rather than
    #: returning a gradient that is not one, and
    #: ``"projected_stop_subspace"`` authorizes the approximation.
    truncated_gradient: TruncatedGradient = "refuse"
    # A structural cap reduction must not re-enable a solver vetoed for
    # the original chain. dataclasses.replace preserves this decision.
    allow_wide_projection: bool = True
    # Only a bounded prefix of a spatial bucket may opt into projection.
    limit_shard_projection: bool = False
    refine_projection: bool = False
    # Only consulted by the restricted spatial bucket path.
    half_shard_projection: bool = False


if TYPE_CHECKING:
    from .state import MPSState


def _mps_instruction_schedule(
    instructions: tuple[Instruction, ...], fuse_single_qubit: bool
) -> tuple[tuple[int, ...], ...]:
    key = (
        bool(fuse_single_qubit),
        tuple(
            (
                instruction.name,
                instruction.wires,
                tuple(sorted(instruction.params)),
                instruction.matrix is not None,
                bool(instruction.metadata.get("is_channel")),
            )
            for instruction in instructions
        ),
    )
    with _MPS_SCHEDULE_CACHE_LOCK:
        cached = _MPS_INSTRUCTION_SCHEDULE_CACHE.get(key)
        if cached is not None:
            _MPS_INSTRUCTION_SCHEDULE_CACHE.move_to_end(key)
            return cached

    groups: list[tuple[int, ...]] = []
    index = 0
    while index < len(instructions):
        instruction = instructions[index]
        group = [index]
        if fuse_single_qubit and _is_fusible_one_qubit_instruction(instruction):
            qubit = int(instruction.wires[0])
            next_index = index + 1
            while (
                next_index < len(instructions)
                and _is_fusible_one_qubit_instruction(instructions[next_index])
                and int(instructions[next_index].wires[0]) == qubit
            ):
                group.append(next_index)
                next_index += 1
        elif (
            len(instruction.wires) == 2
            and abs(instruction.wires[0] - instruction.wires[1]) == 1
            and instruction.wires[0] < instruction.wires[1]
        ):
            occupied = set(instruction.wires)
            next_index = index + 1
            while next_index < len(instructions):
                candidate = instructions[next_index]
                if (
                    len(candidate.wires) != 2
                    or abs(candidate.wires[0] - candidate.wires[1]) != 1
                    or candidate.wires[0] > candidate.wires[1]
                    or occupied.intersection(candidate.wires)
                ):
                    break
                group.append(next_index)
                occupied.update(candidate.wires)
                next_index += 1
        groups.append(tuple(group))
        index = group[-1] + 1
    schedule = tuple(groups)
    with _MPS_SCHEDULE_CACHE_LOCK:
        _MPS_INSTRUCTION_SCHEDULE_CACHE[key] = schedule
        if len(_MPS_INSTRUCTION_SCHEDULE_CACHE) > _MPS_SCHEDULE_CACHE_MAXSIZE:
            _MPS_INSTRUCTION_SCHEDULE_CACHE.popitem(last=False)
    return schedule


def _is_fusible_one_qubit_instruction(instruction: Instruction) -> bool:
    return (
        len(instruction.wires) == 1
        and not instruction.metadata.get("is_channel")
        and instruction.name not in {"measure", "reset"}
    )


@dataclass(frozen=True)
class CompiledMPSOperation:
    instruction_indices: tuple[int, ...]
    kind: str
    qubits: tuple[int, ...]


@dataclass(frozen=True)
class CompiledMPSProgram:
    """Shape-specialized immutable MPS execution schedule."""

    signature: tuple[Any, ...]
    operations: tuple[CompiledMPSOperation, ...]

    @classmethod
    def compile(
        cls,
        instructions: tuple[Instruction, ...],
        *,
        signature: tuple[Any, ...],
        fuse_single_qubit: bool,
    ) -> "CompiledMPSProgram":
        schedule = _mps_instruction_schedule(instructions, fuse_single_qubit)
        operations = []
        for group in schedule:
            instruction = instructions[group[0]]
            qubits = tuple(instruction.wires)
            if len(group) > 1:
                kind = (
                    "adjacent_two_bucket"
                    if len(instruction.wires) == 2
                    else "fused_one"
                )
            elif len(qubits) == 1:
                kind = "one"
            elif len(qubits) == 2 and abs(qubits[0] - qubits[1]) == 1:
                kind = "adjacent_two"
            elif len(qubits) == 2:
                kind = "remote_two"
            else:
                kind = "dense_fallback"
            operations.append(CompiledMPSOperation(group, kind, qubits))
        return cls(signature=signature, operations=tuple(operations))


@dataclass(frozen=True)
class MPSTruncationRecord:
    """Per-bond truncation metadata emitted by MPS SVD updates."""

    bond: int
    kept_rank: int
    original_rank: int
    discarded_weight: float
    max_bond: int | None
    cutoff: float
    source: str = "two_site"

    def summary(self) -> dict[str, Any]:
        return {
            "bond": self.bond,
            "kept_rank": self.kept_rank,
            "original_rank": self.original_rank,
            "discarded_weight": self.discarded_weight,
            "max_bond": self.max_bond,
            "cutoff": self.cutoff,
            "source": self.source,
        }


@dataclass(frozen=True)
class MPSAdaptiveBondPlan:
    """Suggested bond growth plan derived from observed truncation records."""

    current_max_bond: int
    suggested_max_bond: int
    global_error_budget: float | None
    observed_error: float
    budget_satisfied: bool
    hot_bonds: tuple[int, ...]
    per_bond_suggestions: tuple[tuple[int, int], ...]
    # Bonds with no recorded discarded weight, so the run holds no measurement
    # of them. They also appear in `hot_bonds`, because an unmeasured bond has
    # no evidence of being cold; keeping them in a separate field preserves the
    # difference between "measured and small" and "never measured".
    unmeasured_bonds: tuple[int, ...] = ()

    def summary(self) -> dict[str, Any]:
        return {
            "current_max_bond": self.current_max_bond,
            "suggested_max_bond": self.suggested_max_bond,
            "global_error_budget": self.global_error_budget,
            "observed_error": self.observed_error,
            "budget_satisfied": self.budget_satisfied,
            "hot_bonds": self.hot_bonds,
            "per_bond_suggestions": self.per_bond_suggestions,
            "unmeasured_bonds": self.unmeasured_bonds,
        }


@dataclass(frozen=True)
class MPSLocalRefinementPlan:
    """Local windows suggested for future adaptive MPS refinement."""

    windows: tuple[tuple[int, int], ...]
    hot_bonds: tuple[int, ...]
    suggested_max_bond: int
    observed_error: float
    unmeasured_bonds: tuple[int, ...] = ()

    def summary(self) -> dict[str, Any]:
        return {
            "windows": self.windows,
            "hot_bonds": self.hot_bonds,
            "suggested_max_bond": self.suggested_max_bond,
            "observed_error": self.observed_error,
            "unmeasured_bonds": self.unmeasured_bonds,
        }


@dataclass(frozen=True)
class MPSAdaptiveRunResult:
    """Two-stage adaptive MPS execution result."""

    state: MPSState
    initial_state: MPSState
    initial_plan: MPSAdaptiveBondPlan
    final_plan: MPSAdaptiveBondPlan
    refinement_plan: MPSLocalRefinementPlan
    rerun: bool

    def summary(self) -> dict[str, Any]:
        state_summary = self.state.summary()
        state_summary.update(
            {
                "state_mode": "adaptive_mps",
                "rerun": self.rerun,
                "initial_plan": self.initial_plan.summary(),
                "final_plan": self.final_plan.summary(),
                "refinement_plan": self.refinement_plan.summary(),
            }
        )
        return state_summary

    def to_statevector(self) -> torch.Tensor:
        return self.state.to_statevector()

    statevector = to_statevector


@dataclass(frozen=True)
class MPSBondProfile:
    """Observable profile for an MPS state and its truncation budget."""

    n_qubits: int
    batch_size: int
    bond_dims: tuple[int, ...]
    max_bond: int
    mean_bond: float
    parameter_count: int
    state_norm_min: float
    state_norm_max: float
    orthogonality_center: int | None
    left_canonical_residual: float
    right_canonical_residual: float
    mixed_canonical_residual: float
    truncation_steps: int
    truncation_error: float
    max_truncation_error: float
    truncation_by_bond: tuple[tuple[int, float], ...]
    truncation_records: tuple[MPSTruncationRecord, ...]
    error_budget_satisfied: bool | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "n_qubits": self.n_qubits,
            "batch_size": self.batch_size,
            "bond_dims": self.bond_dims,
            "max_bond": self.max_bond,
            "mean_bond": self.mean_bond,
            "parameter_count": self.parameter_count,
            "state_norm_min": self.state_norm_min,
            "state_norm_max": self.state_norm_max,
            "orthogonality_center": self.orthogonality_center,
            "left_canonical_residual": self.left_canonical_residual,
            "right_canonical_residual": self.right_canonical_residual,
            "mixed_canonical_residual": self.mixed_canonical_residual,
            "truncation_steps": self.truncation_steps,
            "truncation_error": self.truncation_error,
            "max_truncation_error": self.max_truncation_error,
            "truncation_by_bond": self.truncation_by_bond,
            "truncation_records": tuple(
                record.summary() for record in self.truncation_records
            ),
            "error_budget_satisfied": self.error_budget_satisfied,
        }
