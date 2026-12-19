"""Public compiler entry points composing the owned transformation stages."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import partial
from typing import Any

from flagquantum.compiler.optimization.pass_manager import (
    OPTIMIZATION_PIPELINE as OPTIMIZATION_PIPELINE,
)
from flagquantum.compiler.optimization.pass_manager import (
    AnalysisSpec as AnalysisSpec,
)
from flagquantum.compiler.optimization.pass_manager import (
    PassBinding,
    PassRegistry,
)
from flagquantum.compiler.optimization.pass_manager import (
    PassFunction as PassFunction,
)
from flagquantum.compiler.optimization.pass_manager import (
    PassManager as PassManager,
)
from flagquantum.compiler.optimization.pass_manager import (
    PassSpec as PassSpec,
)
from flagquantum.compiler.topology.routing import (
    CouplingMap,
    LinkErrorRates,
    route_to_topology,
)
from flagquantum.compiler.topology.routing import (
    record_post_routing_optimization as record_post_routing_optimization,
)
from flagquantum.compiler.topology.routing import (
    select_routing_strategy as select_routing_strategy,
)
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.ir.circuit import ensure_circuit_ir as ensure_circuit_ir

from ..core.runtime_config import RuntimeConfig
from ..core.runtime_config import get_runtime_config as get_runtime_config
from .lowering.pipeline import _lower_source
from .lowering.pipeline import compile_circuit as _compile_circuit
from .lowering.schedule_legalization import schedule_layers as schedule_layers
from .optimization import pipeline as _optimization_pipeline
from .optimization.canonicalization import (
    merge_adjacent_rotations as merge_adjacent_rotations,
)
from .optimization.canonicalization import merge_self_inverse as merge_self_inverse
from .optimization.canonicalization import (
    remove_identity_gates as remove_identity_gates,
)
from .optimization.commutation import CommutationAnalysis as CommutationAnalysis
from .optimization.commutation import analyze_commutation as analyze_commutation
from .optimization.optimization_levels import (
    DEFAULT_OPTIMIZATION_LEVEL,
)
from .optimization.optimization_levels import (
    optimization_level_stages as optimization_level_stages,
)
from .optimization.pass_registry import BUILTIN_PASSES as BUILTIN_PASSES
from .optimization.pass_registry import default_pass_registry as _default_pass_registry
from .optimization.zero_state_reset import (
    remove_zero_state_resets as remove_zero_state_resets,
)
from .topology._pipeline_selection import _has_upstream_compiler, _rust_pipeline_setting
from .topology.directed_topology import DirectedCouplingMap


def default_pass_registry() -> PassRegistry:
    """The registry that resolves exactly the built-in optimization passes."""

    return _default_pass_registry()


_BUILTIN_REGISTRY_FACTORY = default_pass_registry


def _use_native_pipeline() -> bool:
    """Whether the installed extension owns the built-in optimization sequence."""

    return (
        default_pass_registry is _BUILTIN_REGISTRY_FACTORY
        and _rust_pipeline_setting("FQ_RUST_STATIC_PIPELINE") == "sabre"
        and _has_upstream_compiler()
    )


def _optimize_to_fixed_point(
    circuit_or_ir: Any,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    passes: Mapping[str, PassBinding] | None = None,
    *,
    compact: bool = False,
    consolidate: bool = False,
    allow_fragments: bool = False,
) -> CircuitIR:
    # A classical write invalidates earlier predicates even on disjoint qubits.
    if optimization_level and default_pass_registry is _BUILTIN_REGISTRY_FACTORY:
        source = ensure_circuit_ir(circuit_or_ir)
        if any(
            op.name == "classical_xor"
            or op.metadata.get("conditions")
            or op.metadata.get("condition_clauses")
            for op in source
        ):
            from .optimization.feedback_regions import optimize_regions

            return _optimize_lowered_native(
                source,
                optimization_level,
                passes,
                config=get_runtime_config(),
                transform=partial(optimize_regions, allow_fragments=allow_fragments),
            )
        if (
            optimization_level == 2
            and not passes
            and not _has_upstream_compiler()
            and _rust_pipeline_setting("FQ_RUST_STATIC_PIPELINE") is None
        ):
            from .optimization.local_reduction import (
                reduce_bound_source,
                reduce_phase_layers,
            )

            if consolidate and len(source) and source.instructions[0].name == "h":
                layered = reduce_phase_layers(source)
                if layered is not None:
                    return _optimization_pipeline._with_recorded_level(
                        layered, optimization_level
                    )

            reduced = reduce_bound_source(
                source, compact=compact, capture_source=consolidate
            )
            if reduced is not None:
                if consolidate:
                    from .optimization.local_reduction import consolidate_targetless

                    reduced = consolidate_targetless(reduced)
                return _optimization_pipeline._with_recorded_level(
                    reduced, optimization_level
                )
    # Bind the public registry factory for optimize and post-routing optimization.
    return _optimization_pipeline._optimize_to_fixed_point(
        circuit_or_ir,
        optimization_level,
        passes,
        registry_factory=default_pass_registry,
    )


def optimize(
    circuit_or_ir: Any,
    *,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    passes: Mapping[str, PassBinding] | None = None,
) -> CircuitIR:
    """Apply target-independent circuit optimizations to a fixed point.

    `optimization_level` selects one of the declared pass sequences in
    `flagquantum.compiler.optimization.optimization_levels`: 1 collapses adjacent gates and
    removes work that cannot be observed, 2 additionally commutes gates past one
    another, and 0 is the request to leave the program as submitted. The level
    this call used is recorded under `metadata["optimization"]`. A reserved or
    unknown level raises `CompilationError` rather than falling back, so a
    caller cannot be handed a weaker program than it asked for.

    `passes` admits transformations this repository does not ship. Each name is a
    pass name the caller owns and each value is the transformation it resolves to,
    and the passes run after the level's declared stages, in the order the mapping
    declares them, inside the same fixed-point loop. The names they ran under are
    recorded under `metadata["admitted_passes"]`. A name a built-in pass already
    owns is refused with `PassRegistryError` before any pass runs, because a
    caller-supplied pass must never redefine what the level means. A pass that
    needs an analysis, or that vouches for one, is registered on a `PassRegistry`
    instead and run through `PassManager`: a mapping carries names and functions,
    not declarations.

    Examples:
        >>> import math
        >>> import flagquantum as fq
        >>> from dataclasses import replace
        >>> from flagquantum.compiler import optimize
        >>> from flagquantum.core.ir import Instruction
        >>> def lower_x_to_rx(program):
        ...     # One qubit wide, so the replacement names that qubit directly.
        ...     return replace(program, instructions=tuple(
        ...         Instruction("rx", (0,), {"theta": math.pi})
        ...         if held.name == "x" else held
        ...         for held in program.instructions
        ...     ))
        >>> program = fq.Circuit(1).x(0).to_ir()
        >>> out = optimize(program, optimization_level=0, passes={"acme.rx": lower_x_to_rx})
        >>> [held.name for held in out.instructions], out.metadata["admitted_passes"]
        (['rx'], ['acme.rx'])
    """

    optimization_level_stages(optimization_level)
    if _use_native_pipeline() and (optimization_level > 0 or passes):
        source, instructions = _lower_source(circuit_or_ir)
        if instructions is not source.instructions:
            source = replace(source, instructions=instructions)
        return _optimize_lowered_native(
            source,
            optimization_level,
            passes,
            config=get_runtime_config(),
            transform=_optimized_targetless_instructions,
        )
    return _optimize_to_fixed_point(
        circuit_or_ir, optimization_level, passes, allow_fragments=True
    )


# Bounded construction prices and validates transformations on registered
# leaves. Runtime must use the same profile when it compiles the submission.
_BOUND_CONSTRUCTION = "construction_registered_leaves"


def compile(
    circuit_or_ir: Any,
    *,
    coupling_map: (
        CouplingMap
        | DirectedCouplingMap
        | LinkErrorRates
        | Iterable[tuple[int, int]]
        | None
    ) = None,
    routing_strategy: str = "auto",
    optimize: bool = True,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    config: RuntimeConfig | None = None,
    passes: Mapping[str, PassBinding] | None = None,
) -> CircuitIR:
    """Compile a circuit with optional topology routing and optimization.

    `coupling_map` states the device. A `CouplingMap` says which qubits a device
    couples and can therefore be routed by hop count only; a `LinkErrorRates` says
    that and what each coupling costs to use, so the route choice, the price the
    estimate reports, and the routing metadata all read the calibration.

    Automatic routing selects among existing deployable strategies, honoring
    calibration restrictions and restoring logical output placement. Request
    ``routing_strategy="restore_after_each_gate"`` to retain the previous policy.

    `optimization_level` is forwarded to `optimize` at both points this function
    optimizes -- before routing and again after it, because routing inserts SWAPs
    and the second pass is what cancels them. It is validated here whether or not
    `optimize` is set: a reserved level is a capability this release does not
    have, and a caller that also asked for no optimization is the one case where
    ignoring the level would hide that instead of reporting it.

    `passes` is forwarded the same way and therefore runs at both points too: it is
    part of the optimization rather than an epilogue, so an admitted pass sees the
    program a level's stages would have handed it, and after routing it sees the
    SWAPs the router inserted. Admitting passes while `optimize` is off is refused
    rather than ignored, because the caller asked for a transformation and the same
    call asked for nothing to run.
    """

    # A replacement registry owns the built-in passes and their ordering.
    # The native fused optimizer implements only the standard registry.
    use_native = optimize and _use_native_pipeline()
    if use_native and coupling_map is None:
        return _compile_targetless(
            circuit_or_ir,
            passes=passes,
            config=config,
            optimization_level=optimization_level,
        )
    optimize_program = partial(
        _optimize_to_fixed_point,
        compact=coupling_map is None or isinstance(coupling_map, CouplingMap),
        consolidate=coupling_map is None,
    )
    optimize_routed_program = None
    if use_native:
        from .optimization.manual_topology import (
            _logical_instructions,
            _physical_instructions,
        )

        selected_config = config or get_runtime_config()
        optimize_program = partial(
            _optimize_lowered_native,
            config=selected_config,
            transform=_logical_instructions,
        )

        def optimize_native_route(
            program: CircuitIR,
            coupling: CouplingMap | DirectedCouplingMap | LinkErrorRates,
            level: int,
            admitted: Mapping[str, PassBinding] | None,
        ) -> CircuitIR:
            return _optimize_lowered_native(
                program,
                level,
                admitted,
                config=selected_config,
                transform=partial(_physical_instructions, coupling=coupling),
            )

        optimize_routed_program = optimize_native_route
    elif (
        optimize
        and optimization_level == 2
        and not passes
        and routing_strategy == "auto"
        and isinstance(coupling_map, CouplingMap)
        and default_pass_registry is _BUILTIN_REGISTRY_FACTORY
        and not _has_upstream_compiler()
        and _rust_pipeline_setting("FQ_RUST_STATIC_PIPELINE") is None
    ):
        from .optimization.local_reduction import reduce_routed_swaps

        def optimize_static_route(
            program: CircuitIR,
            coupling: CouplingMap | DirectedCouplingMap | LinkErrorRates,
            level: int,
            admitted: Mapping[str, PassBinding] | None,
        ) -> CircuitIR:
            reduced = reduce_routed_swaps(program)
            if reduced is not None:
                return reduced
            return optimize_program(program, level, admitted)

        optimize_routed_program = optimize_static_route

    return _compile_circuit(
        circuit_or_ir,
        coupling_map=coupling_map,
        routing_strategy=routing_strategy,
        optimize=optimize,
        optimization_level=optimization_level,
        config=config,
        passes=passes,
        optimize_program=optimize_program,
        route_program=route_to_topology,
        optimize_routed_program=optimize_routed_program,
    )


def _compile_python_targetless(
    program: CircuitIR, *, config: RuntimeConfig
) -> CircuitIR:
    return _compile_circuit(
        program,
        config=config,
        optimize_program=_optimize_to_fixed_point,
        route_program=route_to_topology,
    )


def _compile_targetless(
    circuit_or_ir: Any,
    *,
    passes: Mapping[str, PassBinding] | None = None,
    config: RuntimeConfig | None = None,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
) -> CircuitIR:
    """Run the native optimizer through existing source lowering."""
    if not _has_upstream_compiler():
        return compile(
            circuit_or_ir,
            passes=passes,
            config=config,
            optimization_level=optimization_level,
        )
    from .optimization.upstream_targetless import _optimized_instructions

    optimization_level_stages(optimization_level)
    source, instructions = _lower_source(circuit_or_ir)
    if instructions is not source.instructions:
        source = replace(source, instructions=instructions)
    return _optimize_lowered_native(
        source,
        optimization_level,
        passes,
        config=config or get_runtime_config(),
        transform=_optimized_instructions,
        record_runtime_config=True,
    )


def _optimized_targetless_instructions(
    program: CircuitIR, optimization_level: int
) -> tuple[Instruction, ...]:
    from .optimization.upstream_targetless import _optimized_instructions

    return _optimized_instructions(program, optimization_level)


def _optimize_lowered_native(
    source: CircuitIR,
    optimization_level: int,
    passes: Mapping[str, PassBinding] | None,
    *,
    config: RuntimeConfig,
    transform: Callable[[CircuitIR, int], tuple[Instruction, ...]],
    record_runtime_config: bool = False,
) -> CircuitIR:
    def optimize_instructions(
        program: CircuitIR, level: int
    ) -> tuple[Instruction, ...]:
        # Construction schedules and prices the registered leaves replayed by
        # Runtime. Apply the same qubit-local optimization profile before and
        # after routing and during Runtime normalization.
        if source.metadata.get(_BOUND_CONSTRUCTION) is True:
            level = min(level, 1)
        return transform(program, level)

    if passes:
        return _optimization_pipeline._optimize_native_with_passes(
            source,
            passes,
            config,
            optimization_level=optimization_level,
            registry_factory=default_pass_registry,
            optimize_instructions=optimize_instructions,
            record_runtime_config=record_runtime_config,
        )
    return _optimization_pipeline._with_recorded_level(
        source,
        optimization_level,
        instructions=optimize_instructions(source, optimization_level),
        runtime_config=config if record_runtime_config else None,
    )


__all__ = [
    "BUILTIN_PASSES",
    "CouplingMap",
    "LinkErrorRates",
    "compile",
    "default_pass_registry",
    "optimize",
    "route_to_topology",
    "schedule_layers",
]
