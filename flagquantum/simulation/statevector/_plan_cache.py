"""Process-local numerical preparation for static statevector plans."""

from __future__ import annotations

import os
from _thread import LockType
from collections.abc import Sequence
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ...core.ir.circuit import CircuitIR, Instruction
    from .program import _StatevectorProgramStep

_SCALAR_TYPES = frozenset((type(None), bool, int, float, complex, str))
_CXSequenceMasks = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class _UncacheableOperandError(Exception):
    """An operand has no stable specialization key."""


def _value_key(value: object) -> object:
    kind = type(value)
    if kind in _SCALAR_TYPES:
        return kind, value
    if isinstance(value, torch.Tensor):
        # Tensor operands are read during execution. Their values are never
        # folded into the plan's constant matrices.
        return (
            kind,
            id(value),
            value.shape,
            value.dtype,
            value.device,
            value.requires_grad,
        )
    if type(value) is tuple:
        return tuple(map(_value_key, value))
    if type(value) is dict:
        return tuple((_value_key(key), _value_key(item)) for key, item in value.items())
    raise _UncacheableOperandError


def statevector_cache_context(
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    initial_state: torch.Tensor | None,
) -> tuple[object, ...] | None:
    """Identify the runtime context independently of the instruction stream."""
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
    elif device.type == "cpu":
        stream = None
    else:
        # Reusing asynchronously created tensors requires a stream contract.
        return None
    autocast_dtype = (
        torch.get_autocast_dtype(device.type)
        if torch.is_autocast_enabled(device.type)
        else None
    )
    return (
        device,
        dtype,
        batch_size,
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        autocast_dtype,
        os.getenv("FQ_OPERATOR_BACKEND"),
        initial_state is not None and initial_state.requires_grad,
        stream,
    )


@dataclass(frozen=True)
class _StatevectorCacheKey:
    context: tuple[object, ...]
    operands: tuple[object, ...]


def statevector_cache_key(
    instructions: Sequence[Instruction], context: tuple[object, ...]
) -> _StatevectorCacheKey | None:
    """Specialize the numerical program without reading tensor values."""
    try:
        operands = tuple(
            (
                instruction.name,
                instruction.wires,
                _value_key(instruction.params),
                _value_key(instruction.matrix),
                _value_key(instruction.metadata),
            )
            for instruction in instructions
        )
    except _UncacheableOperandError:
        return None
    return _StatevectorCacheKey(context, operands)


@dataclass(frozen=True)
class _StatevectorGraph:
    graph: torch.cuda.CUDAGraph
    stream: torch.cuda.Stream
    output: torch.Tensor
    _lock: LockType = field(default_factory=Lock, repr=False, compare=False)

    def replay(self) -> torch.Tensor:
        caller = torch.cuda.current_stream(self.output.device)
        with self._lock, torch.cuda.stream(self.stream):
            self.graph.replay()
            result = self.output.clone()
        caller.wait_stream(self.stream)
        result.record_stream(caller)
        return result


@dataclass(frozen=True)
class _StatevectorPreparation:
    key: _StatevectorCacheKey
    programs: dict[tuple[object, ...], tuple[_StatevectorProgramStep, ...]]
    constants: dict[tuple[int, str, torch.dtype, int], torch.Tensor]
    cx_masks: dict[tuple[tuple[int, ...], tuple[int, ...], str], _CXSequenceMasks]
    graph: _StatevectorGraph | None = None
    graph_capture_failed: bool = False


@dataclass
class _StatevectorPlanCache:
    """Keep one preparation snapshot owned by a live ExecutionPlan."""

    owned_program: CircuitIR | None = None
    entry: _StatevectorPreparation | None = None

    def __getstate__(self) -> dict[str, object]:
        return {"owned_program": self.owned_program}
