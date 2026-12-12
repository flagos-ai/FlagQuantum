"""Process-local numerical preparation for static statevector plans."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from . import operations
from .program import _has_constant_fused_operands, _StatevectorFusedGateStep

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


class _GraphReplay(Protocol):
    def replay(self) -> torch.Tensor: ...


@dataclass(frozen=True)
class _StatevectorCudaRuntime:
    current_stream: Callable[[torch.device], torch.Stream]
    is_capturing: Callable[[torch.device], bool]
    capture: Callable[
        [torch.device, Iterable[torch.Tensor], Callable[[], torch.Tensor]],
        _GraphReplay | None,
    ]


def statevector_cache_context(
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    initial_state: torch.Tensor | None,
    cuda: _StatevectorCudaRuntime | None,
) -> tuple[object, ...] | None:
    """Identify the runtime context independently of the instruction stream."""
    if device.type == "cuda" and cuda is not None:
        stream = cuda.current_stream(device)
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
class _StatevectorPreparation:
    key: _StatevectorCacheKey
    programs: dict[tuple[object, ...], tuple[_StatevectorProgramStep, ...]]
    constants: dict[tuple[int, str, torch.dtype, int], torch.Tensor]
    cx_masks: dict[tuple[tuple[int, ...], tuple[int, ...], str], _CXSequenceMasks]
    graph: _GraphReplay | None = None
    graph_capture_failed: bool = False


@dataclass
class _StatevectorPlanCache:
    """Keep one preparation snapshot owned by a live ExecutionPlan."""

    owned_program: CircuitIR | None = None
    cuda: _StatevectorCudaRuntime | None = None
    entry: _StatevectorPreparation | None = None

    def __getstate__(self) -> dict[str, object]:
        return {"owned_program": self.owned_program, "cuda": self.cuda}


def _fused_constant_matrix(
    step: _StatevectorFusedGateStep,
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    cache: dict[tuple[int, str, torch.dtype, int], torch.Tensor] | None,
) -> torch.Tensor | None:
    if (
        cache is None
        or parameter_bindings is not None
        or not _has_constant_fused_operands(step)
    ):
        return None
    key = (id(step), str(state.device), state.dtype, int(state.shape[0]))
    cached = cache.get(key)
    if cached is None:
        cached = operations._fused_gate_matrix(
            step,
            bsz=state.shape[0],
            device=state.device,
            dtype=state.dtype,
            parameter_bindings=None,
        ).detach()
        cache[key] = cached
    return cached
