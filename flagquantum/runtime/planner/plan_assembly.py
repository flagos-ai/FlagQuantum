"""Assemble statevector plans and select an executable Triton candidate."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import groupby
from typing import Any

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import CapabilityError, CompilationError, ValidationError

from ..execution_plan import CircuitAnalysis, ExecutionPlan
from ..execution_plan_contract import build_layer_plans


def build_execution_plan(
    *,
    ir: CircuitIR,
    analysis: CircuitAnalysis,
    state_bytes: int,
    recommended_mode: str,
    world_size: int,
    state_mode: str,
    runtime_config: Mapping[str, Any],
) -> ExecutionPlan:
    """Assemble the stable plan product from resolved Runtime policy."""

    distributed = world_size > 1
    routing_plan = dict(ir.metadata.get("routing", {}) or {})
    strategy_selection = ir.metadata.get("routing_strategy_selection")
    if strategy_selection:
        routing_plan["strategy_selection"] = strategy_selection
    return ExecutionPlan(
        analysis=analysis,
        layers=build_layer_plans(ir),
        state_bytes=state_bytes,
        recommended_mode=recommended_mode,
        world_size=int(world_size),
        shardable_wires=tuple(range(max(0, ir.n_wires - 1))),
        state_mode=state_mode,
        user_tier=("production_distributed" if distributed else "single_device"),
        usability_contract=(
            "single_api_distributed_scale_out"
            if distributed
            else "single_api_fast_path"
        ),
        runtime_config=runtime_config,
        routing_plan=routing_plan,
    )


def select_triton_cuda_program(
    source: CircuitIR,
    *,
    compile_python: Callable[[CircuitIR], CircuitIR],
    compile_rust: Callable[[CircuitIR], CircuitIR],
    gradients: bool,
) -> CircuitIR:
    from ...simulation.statevector.triton_schedule import (
        estimate_cuda_matrix_program_ms,
    )
    from ..simulation_routes import _validate_triton_instructions

    # Keep the extra compiler out of short or lightly optimizable programs.
    has_long_run = any(
        len(qubits) == 1 and sum(1 for _ in run) >= 16
        for qubits, run in groupby(source.instructions, key=lambda gate: gate.wires)
    )
    if len(source.instructions) < 128 or not has_long_run:
        return compile_python(source)
    try:
        candidate = compile_rust(source)
        _validate_triton_instructions(candidate, cuda=True)
    except (CompilationError, CapabilityError, ValidationError):
        return compile_python(source)

    # Large blocks of noncommuting rotations can collapse to a very small
    # matrix word. For that case avoid a second, expensive optimization pass.
    if len(candidate.instructions) * 8 <= len(source.instructions) and all(
        gate.name == "unitary" and len(gate.wires) == 2
        for gate in candidate.instructions
    ):
        return candidate

    baseline = compile_python(source)

    def cost(program: CircuitIR) -> float:
        instructions = tuple(
            instruction
            for layer in build_layer_plans(program)
            for instruction in layer.instructions
        )
        return estimate_cuda_matrix_program_ms(
            instructions, n_qubits=program.n_wires, gradients=gradients
        )

    # Reserve several milliseconds of predicted gain for the extra compilation.
    return candidate if cost(candidate) + 4.0 < cost(baseline) else baseline
