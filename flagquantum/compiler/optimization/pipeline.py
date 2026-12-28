"""Declared optimization levels executed by the pass manager."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import fields, replace
from typing import Any

import torch

from flagquantum.core.ir.circuit import (
    CircuitIR,
    Instruction,
    MeasurementNode,
    ObservableNode,
    ensure_circuit_ir,
)

from ...core.runtime_config import RuntimeConfig
from .commutation import _reuse_commutation_analysis
from .optimization_levels import DEFAULT_OPTIMIZATION_LEVEL, optimization_level_stages
from .pass_manager import PassBinding, PassManager, PassRegistry
from .pass_registry import _BUILTIN_ANALYSES, _BUILTIN_PASS_SPECS, default_pass_registry


def _with_recorded_level(
    ir: CircuitIR,
    level: int,
    admitted: tuple[str, ...] = (),
    *,
    instructions: tuple[Instruction, ...] | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> CircuitIR:
    """Record the level the caller asked for, so the request is readable.

    A caller who asked for level 0 and a caller who passed `optimize=False` to
    `compile` get different programs only in this field: level 0 is a request
    that was honored, and no field at all means no request was made.

    A program built with admitted passes records their names beside the level,
    because a program a caller's own pass changed is not the program the level
    describes and the difference has to be readable from the result rather than
    only from the call. The key appears only when there is something to say, so a
    program that ran nothing but the built-in stages carries no new field.
    """

    metadata = dict(ir.metadata)
    if runtime_config is not None:
        metadata["runtime_config"] = runtime_config.to_manifest()
    metadata["optimization"] = {"level": level}
    if admitted:
        metadata["admitted_passes"] = list(admitted)
    return replace(
        ir,
        instructions=ir.instructions if instructions is None else instructions,
        metadata=metadata,
    )


def _registry_admitting(
    passes: Mapping[str, PassBinding] | None,
    *,
    registry_factory: Callable[[], PassRegistry] = default_pass_registry,
) -> PassRegistry:
    """The built-in registry, extended with the caller's own names.

    Registration completes before the first pass runs, so a reserved built-in name,
    a name already taken, an empty name, and a name bound to something that is not
    callable are all refused while the program is untouched. The names are added in
    the order the mapping declares them, because a pass runs on the program the
    previous one produced and the order is therefore part of the request.

    `with_pass` accepts no declaration, so a pass that reads or preserves an
    analysis is registered on a `PassRegistry` directly -- `default_pass_registry`
    is exported beside the manager for exactly that route.
    """

    registry = registry_factory()
    for name, function in (passes or {}).items():
        registry = registry.with_pass(name, function)
    return registry


def _optimize_to_fixed_point(
    circuit_or_ir: Any,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    passes: Mapping[str, PassBinding] | None = None,
    *,
    registry_factory: Callable[[], PassRegistry] = default_pass_registry,
) -> CircuitIR:
    """Run one declared level's pass sequence to a fixed point.

    The sequence, and the reason each pass sits where it does, are declared in
    `optimization_levels.OPTIMIZATION_LEVEL_STAGES`. This function resolves the
    declaration and hands it to `PassManager.to_fixed_point`, which owns the loop
    and the termination condition; neither the sequence nor the loop has a second
    copy here. A level whose sequence is empty is answered with the program
    unchanged, which is what level 0 means -- unless the caller admitted passes, in
    which case they run and the empty level is the whole of the built-in work.

    An admitted pass joins the sequence after the declared stages rather than
    replacing one of them, and it joins it inside the loop, so it runs whenever the
    loop runs a round. A pass that is not idempotent therefore keeps the loop going
    until `to_fixed_point` refuses to continue, which is the same verdict the
    built-in passes are held to.
    """

    stages = optimization_level_stages(optimization_level)
    ir = ensure_circuit_ir(circuit_or_ir)
    admitted = tuple((passes or {}).keys())
    sequence = (*stages, *admitted)
    if not sequence:
        return _with_recorded_level(ir, optimization_level)
    with _reuse_commutation_analysis(), ExitStack() as scope:
        if "collapse_two_qubit_blocks" in stages and not admitted:
            from .two_qubit_optimization import _reuse_block_misses

            scope.enter_context(_reuse_block_misses())
        registry = _registry_admitting(passes, registry_factory=registry_factory)
        # A custom registry can replace an analysis even under a familiar name.
        # Tensor readers, extension callbacks and dynamic instructions retain
        # the full traversal and their existing evaluation order.
        reuse = (
            not admitted
            and type(registry) is PassRegistry
            and all(registry.specs.get(k) is _BUILTIN_PASS_SPECS[k] for k in stages)
            and all(registry.analyses.get(k) is v for k, v in _BUILTIN_ANALYSES.items())
            and all(
                type(gate) is Instruction
                and gate.matrix is None
                and not gate.metadata
                and all(type(v) in (float, int) for v in gate.params.values())
                for gate in ir
            )
        )
        manager = PassManager(registry)
        if reuse:
            from .canonicalization import _track_run_edits

            scope.enter_context(_track_run_edits())
            optimized = manager._to_fixed_point(ir, sequence, reuse_unchanged=True)
        elif any(
            isinstance(value, torch.Tensor) and value.numel() != 1
            for gate in ir
            for value in gate.params.values()
        ):
            # Dataclass equality coerces batched angle comparisons to a single
            # bool. Reuse the native comparison, including its autograd guard.
            optimized = manager._to_fixed_point(
                ir, sequence, equivalent=_same_round_value
            )
        else:
            optimized = manager.to_fixed_point(ir, sequence)
    return _with_recorded_level(optimized, optimization_level, admitted)


def _same_round_value(left: object, right: object) -> bool:
    """Compare a native round without scalar coercion or losing autograd identity."""
    if left is right:
        return True
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (
            isinstance(left, torch.Tensor)
            and isinstance(right, torch.Tensor)
            and not (left.requires_grad or right.requires_grad)
            and left.dtype == right.dtype
            and left.device == right.device
            and torch.equal(left, right)
        )
    if type(left) is type(right) and isinstance(
        left, (CircuitIR, Instruction, MeasurementNode, ObservableNode)
    ):
        return all(
            _same_round_value(getattr(left, field.name), getattr(right, field.name))
            for field in fields(left)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _same_round_value(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and type(left) is type(right):
        assert isinstance(right, (list, tuple))
        return len(left) == len(right) and all(
            _same_round_value(a, b) for a, b in zip(left, right, strict=True)
        )
    comparison = left == right
    all_equal = getattr(comparison, "all", None)
    return bool(all_equal() if callable(all_equal) else comparison)


def _optimize_native_with_passes(
    source: CircuitIR,
    passes: Mapping[str, PassBinding],
    runtime_config: RuntimeConfig,
    *,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    registry_factory: Callable[[], PassRegistry] = default_pass_registry,
    optimize_instructions: (
        Callable[[CircuitIR, int], tuple[Instruction, ...]] | None
    ) = None,
    record_runtime_config: bool = True,
) -> CircuitIR:
    """Run one native optimization stage before the admitted passes each round."""
    from .upstream_targetless import _optimized_instructions

    transform = optimize_instructions or _optimized_instructions
    admitted = tuple(passes)
    manager = PassManager(
        _registry_admitting(passes, registry_factory=registry_factory)
    )
    if record_runtime_config:
        source = replace(
            source,
            metadata={
                **source.metadata,
                "runtime_config": runtime_config.to_manifest(),
            },
        )
    optimized_instructions: tuple[Instruction, ...] | None = None

    def optimize_round(program: CircuitIR) -> CircuitIR:
        nonlocal optimized_instructions
        if optimized_instructions is not None and _same_round_value(
            program.instructions, optimized_instructions
        ):
            # A metadata-only pass does not require another synthesis of the same gates.
            return program
        optimized_instructions = transform(program, optimization_level)
        return replace(program, instructions=optimized_instructions)

    optimized = manager._to_fixed_point(
        source, admitted, before_round=optimize_round, equivalent=_same_round_value
    )
    return _with_recorded_level(optimized, optimization_level, admitted)
