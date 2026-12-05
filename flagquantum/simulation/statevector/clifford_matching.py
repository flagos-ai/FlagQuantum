"""Compilation of exact disjoint Clifford matching layers."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.operators.schema import canonical_opcode

from ..kernels.native_cpu.permutation import (
    compact_cx_permutation_images,
    fused_clifford_matching_out,
    native_cpu_clifford_matching_available,
    use_compact_cpu_cx_mapping,
)
from .fixed_layer_cpu import _matrix_tensors
from .program import (
    _StatevectorCliffordMatchingStep,
    _StatevectorDisjointDenseStep,
    _StatevectorGateStep,
    _StatevectorPreCXStep,
    _StatevectorProgramStep,
)

_CLIFFORD_PHASE_MAP_CACHE_BYTES = 128 * 1024 * 1024
_MIN_NATIVE_SCALAR_MATCHING_AMPLITUDES = 1 << 16
_CLIFFORD_PHASE_MAP_CACHE: dict[
    tuple[
        int,
        tuple[int, ...],
        tuple[int, ...],
        tuple[tuple[int, int], ...],
        str,
        torch.dtype,
    ],
    torch.Tensor,
] = {}


def native_clifford_matching_enabled() -> bool:
    """Return whether the native matching kernel is enabled and loadable."""

    return bool(
        os.getenv("FQ_CPU_NATIVE_CLIFFORD_MATCHING", "1").strip().lower()
        not in {"0", "false", "off", "no"}
        and native_cpu_clifford_matching_available()
    )


def _clifford_phase_map_cache_bytes() -> int:
    return sum(
        int(mapping.numel()) * int(mapping.element_size())
        for mapping in _CLIFFORD_PHASE_MAP_CACHE.values()
    )


def _store_clifford_phase_map(
    key: tuple[
        int,
        tuple[int, ...],
        tuple[int, ...],
        tuple[tuple[int, int], ...],
        str,
        torch.dtype,
    ],
    mapping: torch.Tensor,
) -> torch.Tensor:
    _CLIFFORD_PHASE_MAP_CACHE[key] = mapping
    while (
        len(_CLIFFORD_PHASE_MAP_CACHE) > 1
        and _clifford_phase_map_cache_bytes() > _CLIFFORD_PHASE_MAP_CACHE_BYTES
    ):
        oldest = next(iter(_CLIFFORD_PHASE_MAP_CACHE))
        del _CLIFFORD_PHASE_MAP_CACHE[oldest]
    return mapping


def _encode_clifford_phase_mapping(
    cx_mapping: torch.Tensor,
    step: _StatevectorCliffordMatchingStep,
    n_qubits: int,
) -> tuple[torch.Tensor, tuple[tuple[int, int], ...] | None]:
    """Encode each destination's CZ sign into a cached full CX mapping."""

    enabled = (
        bool(step.cz_edges)
        and cx_mapping.numel() == 1 << n_qubits
        and os.getenv("FQ_CPU_NATIVE_CLIFFORD_PHASE_MAP", "1").strip().lower()
        not in {"0", "false", "off", "no"}
    )
    if not enabled:
        return cx_mapping, step.cz_edges
    key = (
        n_qubits,
        step.controls,
        step.targets,
        step.cz_edges,
        str(cx_mapping.device),
        cx_mapping.dtype,
    )
    cached = _CLIFFORD_PHASE_MAP_CACHE.get(key)
    if cached is not None:
        return cached, None

    destinations = torch.arange(
        cx_mapping.numel(), dtype=torch.int64, device=cx_mapping.device
    )
    negative = torch.zeros(
        cx_mapping.numel(), dtype=torch.bool, device=cx_mapping.device
    )
    for left, right in step.cz_edges:
        left_mask = 1 << (n_qubits - left - 1)
        right_mask = 1 << (n_qubits - right - 1)
        negative.logical_xor_(
            ((destinations & left_mask) != 0) & ((destinations & right_mask) != 0)
        )
    signed = torch.where(negative, -cx_mapping - 1, cx_mapping).contiguous()
    return _store_clifford_phase_map(key, signed), None


def clifford_matching_output_reuse_enabled(
    program: Sequence[_StatevectorProgramStep],
) -> bool:
    """Return whether every region preserves a reusable two-state lifetime."""

    return bool(
        os.getenv("FQ_CPU_CLIFFORD_MATCHING_OUTPUT_REUSE", "1").strip().lower()
        not in {"0", "false", "off", "no"}
        and all(
            isinstance(step, _StatevectorCliffordMatchingStep)
            or (
                isinstance(step, _StatevectorDisjointDenseStep)
                and (
                    step.native_preferred
                    or step.native_clifford
                    or step.native_parameterized
                )
            )
            for step in program
        )
    )


def apply_native_clifford_matching(
    step: _StatevectorCliffordMatchingStep,
    state: torch.Tensor,
    *,
    n_qubits: int,
    scratch: torch.Tensor | None,
    reuse_output: bool,
    owns_state: bool,
    mapping_builder: Callable[..., torch.Tensor],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Apply one matching and retain only a safe previous-state scratch."""

    cx_mapping = (
        compact_cx_permutation_images(step.controls, step.targets, n_qubits)
        if use_compact_cpu_cx_mapping(n_qubits)
        else mapping_builder(
            step.controls,
            step.targets,
            n_qubits,
            device=state.device,
            dtype=state.dtype,
        )
    )
    cx_mapping, cz_edges = _encode_clifford_phase_mapping(cx_mapping, step, n_qubits)
    output = fused_clifford_matching_out(
        state,
        cx_mapping,
        cz_edges,
        n_qubits,
        output=scratch if reuse_output else None,
    )
    if output is None:
        return None, scratch
    if reuse_output and owns_state and state.shape == output.shape:
        return output, state
    return output, None if scratch is output else scratch


def native_clifford_matching_compile_enabled(
    instructions: Sequence[Instruction],
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    state: torch.Tensor,
    *,
    batch_size: int,
) -> bool:
    """Whether native disjoint CX/CZ matchings are safe and enabled."""

    requires_grad = bool(
        state.requires_grad
        or (
            parameter_bindings is not None
            and any(value.requires_grad for value in parameter_bindings)
        )
        or any(
            isinstance(value, torch.Tensor) and value.requires_grad
            for instruction in instructions
            for value in instruction.params.values()
        )
        or any(
            isinstance(value, torch.Tensor) and value.requires_grad
            for instruction in instructions
            for value in _matrix_tensors(instruction.matrix)
        )
    )
    scalar_matching = bool(
        batch_size == 1
        and state.shape[1] >= _MIN_NATIVE_SCALAR_MATCHING_AMPLITUDES
        and os.getenv("FQ_CPU_NATIVE_SCALAR_CLIFFORD_MATCHING", "1").strip().lower()
        not in {"0", "false", "off", "no"}
    )
    return bool(
        state.device.type == "cpu"
        and (batch_size >= 2 or scalar_matching)
        and not requires_grad
        and native_clifford_matching_enabled()
    )


def fuse_native_disjoint_clifford_matchings(
    program: Sequence[_StatevectorPreCXStep],
) -> list[_StatevectorPreCXStep]:
    """Compile each disjoint matching containing CX into one native step."""

    optimized: list[_StatevectorPreCXStep] = []
    index = 0
    while index < len(program):
        step = program[index]
        if not _is_exact_cx_or_cz(step):
            optimized.append(step)
            index += 1
            continue

        matching: list[_StatevectorGateStep] = []
        occupied_qubits: set[int] = set()
        cursor = index
        while cursor < len(program):
            candidate = program[cursor]
            if not _is_exact_cx_or_cz(candidate):
                break
            assert isinstance(candidate, _StatevectorGateStep)
            qubits = set(map(int, candidate.instruction.wires))
            if not occupied_qubits.isdisjoint(qubits):
                break
            matching.append(candidate)
            occupied_qubits.update(qubits)
            cursor += 1

        cx_steps = tuple(
            item for item in matching if canonical_opcode(item.instruction.name) == "cx"
        )
        cz_edges = tuple(
            (int(item.instruction.wires[0]), int(item.instruction.wires[1]))
            for item in matching
            if canonical_opcode(item.instruction.name) == "cz"
        )
        if len(matching) >= 2 and cx_steps:
            optimized.append(
                _StatevectorCliffordMatchingStep(
                    controls=tuple(int(item.instruction.wires[0]) for item in cx_steps),
                    targets=tuple(int(item.instruction.wires[1]) for item in cx_steps),
                    cz_edges=cz_edges,
                )
            )
        else:
            optimized.extend(matching)
        index = cursor
    return optimized


def _reorder_disjoint_clifford_matchings(
    program: Sequence[_StatevectorPreCXStep],
) -> list[_StatevectorPreCXStep]:
    """Place disjoint CZ edges before CX edges so each kind can be batched."""

    optimized: list[_StatevectorPreCXStep] = []
    index = 0
    while index < len(program):
        step = program[index]
        if not _is_exact_cx_or_cz(step):
            optimized.append(step)
            index += 1
            continue

        matching: list[_StatevectorGateStep] = []
        occupied_qubits: set[int] = set()
        cursor = index
        while cursor < len(program):
            candidate = program[cursor]
            if not _is_exact_cx_or_cz(candidate):
                break
            assert isinstance(candidate, _StatevectorGateStep)
            qubits = set(map(int, candidate.instruction.wires))
            if not occupied_qubits.isdisjoint(qubits):
                break
            matching.append(candidate)
            occupied_qubits.update(qubits)
            cursor += 1

        cz_steps = [
            item for item in matching if canonical_opcode(item.instruction.name) == "cz"
        ]
        cx_steps = [
            item for item in matching if canonical_opcode(item.instruction.name) == "cx"
        ]
        optimized.extend((*cz_steps, *cx_steps) if cz_steps and cx_steps else matching)
        index = cursor
    return optimized


def _is_exact_cx_or_cz(step: _StatevectorPreCXStep) -> bool:
    if not isinstance(step, _StatevectorGateStep):
        return False
    instruction = step.instruction
    return (
        instruction.matrix is None
        and not instruction.params
        and canonical_opcode(instruction.name) in {"cx", "cz"}
    )
