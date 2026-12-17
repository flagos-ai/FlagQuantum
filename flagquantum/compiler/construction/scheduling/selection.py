"""Finite, deterministic selection of checked target circuits."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from time import perf_counter
from types import MappingProxyType
from typing import Literal

from flagquantum.compiler.construction.codegen.arithmetic import (
    ArithmeticCandidate,
    BoundArithmetic,
    Schedule,
)
from flagquantum.compiler.construction.codegen.boolean import BooleanCandidateError
from flagquantum.compiler.construction.codegen.register_expansion import (
    expand_register_calls,
)
from flagquantum.compiler.construction.codegen.registers import (
    RegisterCandidate,
    schedule_register_program,
)
from flagquantum.compiler.construction.scheduling.target import (
    PHASE_BASIS,
    Target,
    TargetError,
    TargetProduct,
    compile_target,
)
from flagquantum.compiler.construction.verification.bindings import OutputMode
from flagquantum.compiler.construction.verification.constraints import CircuitLimits
from flagquantum.compiler.construction.verification.profile import verify_construction
from flagquantum.compiler.construction.verification.register_profile import (
    register_ports,
    semantic_hidden_width,
    verify_register_program,
)
from flagquantum.compiler.frontends.structured.model import HybridProgram
from flagquantum.compiler.frontends.structured.verifier import (
    Diagnostic,
    HybridVerificationError,
)
from flagquantum.compiler.optimization.resource_estimation import (
    ResourceEstimate,
    estimate_resources,
)
from flagquantum.core.classical.control import is_classical_control_instruction
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.schema import get_operator_schema
from flagquantum.core.parameters import parameter_names_in_value


@dataclass(frozen=True)
class Constraints:
    limits: CircuitLimits = field(default_factory=CircuitLimits)
    max_workspace: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.limits, CircuitLimits):
            raise TypeError("limits must be the shared CircuitLimits")
        if self.max_workspace is not None and (
            type(self.max_workspace) is not int or self.max_workspace < 0
        ):
            raise ValueError("max_workspace requires a nonnegative plain integer")

    def violations(
        self, resources: ResourceEstimate, workspace: int
    ) -> tuple[Diagnostic, ...]:
        extra: tuple[Diagnostic, ...] = ()
        if self.max_workspace is not None and workspace > self.max_workspace:
            extra = (
                Diagnostic(
                    "synthesis.constraints.max_workspace",
                    f"max_workspace={self.max_workspace}, actual={workspace}",
                ),
            )
        return (*self.limits.violations(resources), *extra)


@dataclass(frozen=True)
class ConstructionBudget:
    qubits: int = 256
    operations: int = 100_000
    candidate_checks: int = 2

    def __post_init__(self) -> None:
        for name, value, maximum in (
            ("qubits", self.qubits, 256),
            ("operations", self.operations, 100_000),
            ("candidate_checks", self.candidate_checks, 2),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(
                    f"{name} construction budget must be a plain integer in [1,{maximum}]"
                )


CandidateStrategy = Literal["retain", "recompute", "boolean", "materialized"]


@dataclass(frozen=True)
class CandidateRow:
    strategy: CandidateStrategy
    source_identities: tuple[str, ...]
    arithmetic: ArithmeticCandidate | RegisterCandidate | None
    target: TargetProduct | None
    resources: ResourceEstimate | None
    stage_resources: tuple[tuple[str, ResourceEstimate], ...]
    diagnostics: tuple[Diagnostic, ...]
    construction_seconds: float

    @property
    def feasible(self) -> bool:
        return self.target is not None and not self.diagnostics


@dataclass(frozen=True)
class Recovery:
    strategy: CandidateStrategy
    constraints: Constraints
    message: str = "Feasible for this checked candidate; not a global lower bound."


@dataclass(frozen=True)
class Selection:
    rows: tuple[CandidateRow, ...]
    selected: CandidateRow | None
    registers: Mapping[str, tuple[int, ...]]
    constraints: Constraints
    target: Target
    objective: Literal["width", "depth"]
    complete: bool
    recoveries: tuple[Recovery, ...]
    diagnostics: tuple[Diagnostic, ...]
    ranking_version: int = 1


def _rank(row: CandidateRow, objective: str) -> tuple[int, ...]:
    assert row.resources is not None and row.arithmetic is not None
    r = row.resources
    costs = (
        (r.n_qubits, r.depth, r.n_operations)
        if objective == "width"
        else (r.depth, r.n_operations, r.n_qubits)
    )
    return (*costs, row.arithmetic.peak_workspace, _STRATEGY_RANK[row.strategy])


def _recover(row: CandidateRow, constraints: Constraints) -> Recovery:
    assert row.resources is not None and row.arithmetic is not None
    r, limits = row.resources, constraints.limits

    def relaxed(value: int | None, actual: int) -> int | None:
        return None if value is None else max(value, actual)

    amended = Constraints(
        CircuitLimits(
            relaxed(limits.max_qubits, r.n_qubits),
            relaxed(limits.max_operations, r.n_operations),
            relaxed(limits.max_depth, r.depth),
        ),
        relaxed(constraints.max_workspace, row.arithmetic.peak_workspace),
    )
    assert not amended.violations(r, row.arithmetic.peak_workspace)
    return Recovery(row.strategy, amended)


_DEFAULT_CONSTRAINTS = Constraints()
_DEFAULT_BUDGET = ConstructionBudget()
_DEFAULT_TARGET = Target()
_STRATEGY_RANK = {"retain": 0, "recompute": 1, "boolean": 2, "materialized": 3}


def _check_phase_target(target: Target) -> None:
    if target.basis is None and target.couplings:
        raise ValueError(
            "routed phase output requires the conservative PHASE_BASIS profile"
        )
    if target.basis is not None and (
        set(target.basis) != set(PHASE_BASIS) or target.optimize
    ):
        raise ValueError(
            "phase output admits only native logical targets or the unoptimized PHASE_BASIS profile; other conversions may drop global phase"
        )


def select_arithmetic(
    functions: Sequence[HybridProgram],
    *,
    entry: str,
    input_names: Sequence[str] | None = None,
    preparation: CircuitIR | None = None,
    constraints: Constraints = _DEFAULT_CONSTRAINTS,
    budget: ConstructionBudget = _DEFAULT_BUDGET,
    target: Target = _DEFAULT_TARGET,
    objective: Literal["width", "depth"] = "width",
    output_mode: OutputMode = "value",
) -> Selection:
    """Check both schedules; return no selected program after incomplete search.

    Input names are explicit presentation labels, never SSA namespace scopes.
    Preparation is an already explicit static input/output block. It may prepare
    a nonzero XOR target but never touches fresh workspace. No state is executed.
    """
    if (
        not isinstance(constraints, Constraints)
        or not isinstance(budget, ConstructionBudget)
        or not isinstance(target, Target)
    ):
        raise TypeError("use Constraints, ConstructionBudget and Target records")
    if objective not in {"width", "depth"}:
        raise ValueError("objective must be width or depth")
    if output_mode not in ("value", "phase"):
        raise ValueError("choose value or phase output mode")
    if output_mode == "phase":
        _check_phase_target(target)
    graph = verify_construction(functions, entry=entry)
    block = graph.body.blocks[0]
    if isinstance(input_names, (str, bytes)):
        raise TypeError("input_names must be a sequence of logical parameter names")
    names = (
        tuple(f"arg{i}" for i in range(len(block.arguments)))
        if input_names is None
        else tuple(input_names)
    )
    if (
        len(names) != len(block.arguments)
        or any(
            not isinstance(name, str) or not name or name == "result" for name in names
        )
        or len(set(names)) != len(names)
    ):
        raise ValueError(
            "input_names must uniquely cover all arguments and cannot reserve result"
        )
    mapping: dict[str, tuple[int, ...]] = {}
    bindings = {}
    position = 0
    for name, value in zip(names, block.arguments, strict=True):
        width = value.type.parameters[0]
        assert isinstance(width, int)
        ports = tuple(range(position, position + width))
        mapping[name] = ports
        bindings[value.id] = ports
        position += width
    width = block.operations[-1].operands[0].type.parameters[0]
    assert isinstance(width, int)
    if output_mode == "phase":
        if width != 1:
            raise ValueError("phase output requires an exactly one-bit return")
        output: tuple[int, ...] = ()
    else:
        output = tuple(range(position, position + width))
        mapping["result"] = output
        position += width
    if preparation is not None and not isinstance(preparation, CircuitIR):
        raise TypeError("preparation must be an explicit CircuitIR")
    prepared = () if preparation is None else preparation.instructions
    if preparation is not None:
        if (
            preparation.n_wires > position
            or preparation.shape
            not in {(1 << preparation.n_wires,), (1, 1 << preparation.n_wires)}
            or preparation.measurements
            or preparation.observables
        ):
            raise ValueError(
                "preparation must cover input/output only without observations"
            )
        if (
            output_mode == "phase"
            and target.basis is not None
            and any(gate.name not in target.basis or gate.metadata for gate in prepared)
        ):
            raise ValueError(
                "phase basis preparation requires plain native gates without control metadata"
            )
        for gate in prepared:
            if any(parameter_names_in_value(value) for value in gate.params.values()):
                raise ValueError(
                    "bind symbolic preparation parameters before selection"
                )
            schema = get_operator_schema(gate.name)
            if (
                schema is None
                or schema.semantic_kind != "unitary"
                or gate.matrix is not None
                or gate.metadata.get("is_dynamic")
                or is_classical_control_instruction(gate)
            ):
                raise ValueError(
                    "preparation requires explicit registered static unitaries"
                )
    identities = tuple(
        f.semantic_identity for f in sorted(functions, key=lambda f: f.name)
    )

    effect = BoundArithmetic(
        functions,
        entry,
        bindings,
        output,
        tuple(range(position, budget.qubits)),
        output_mode,
    )

    def build(strategy: Schedule) -> ArithmeticCandidate:
        return effect.lower(
            n_qubits=budget.qubits,
            max_operations=budget.operations,
            scheduling=strategy,
        )

    return _select_candidates(
        build,
        identities,
        mapping,
        position,
        constraints,
        budget,
        target,
        objective,
        preparation=prepared,
    )


def select_register_program(
    program: HybridProgram,
    functions: Sequence[HybridProgram] = (),
    *,
    constraints: Constraints = _DEFAULT_CONSTRAINTS,
    budget: ConstructionBudget = _DEFAULT_BUDGET,
    target: Target = _DEFAULT_TARGET,
    objective: Literal["width", "depth"] = "width",
    include_boolean: bool = False,
    _max_effects: int = 4096,
) -> Selection:
    """Check complete fresh-register programs through the same candidate consumer."""
    if (
        not isinstance(constraints, Constraints)
        or not isinstance(budget, ConstructionBudget)
        or not isinstance(target, Target)
    ):
        raise TypeError("use Constraints, ConstructionBudget and Target records")
    if objective not in {"width", "depth"}:
        raise ValueError("objective must be width or depth")
    # Keep capacity exhaustion in the selector's existing incomplete-search
    # diagnostic rather than mistaking a resource budget for invalid semantics.
    verify_register_program(program, functions, max_effects=_max_effects)
    expanded = expand_register_calls(program, functions, max_effects=_max_effects)
    pending = [expanded]
    symbols = {function.name: function for function in functions}
    visited: set[str] = set()
    has_score = False
    phase_sensitive = False
    while pending:
        current = pending.pop()
        if current.name in visited:
            continue
        visited.add(current.name)
        for op in current.body.blocks[0].operations:
            has_score |= op.name == "qreg.computed_rotation"
            phase_sensitive |= op.name in {
                "qreg.phase",
                "qreg.unitary",
                "qreg.inverse_qft",
                "qreg.control_qft",
            } or (op.name == "qreg.control_phase" and "indices" in op.attributes)
            if op.name == "qreg.unitary_call":
                pending.append(symbols[op.attributes["callee"]])
    if phase_sensitive:
        _check_phase_target(target)
    mapping, _, position = register_ports(program)
    position += semantic_hidden_width(expanded)
    # An unconstrained construction capacity preserves compact default masks.
    # A tighter width/work ceiling bounds the faster clean decomposition.
    clean_qubits = (
        None
        if (
            constraints.limits.max_qubits is None
            or constraints.limits.max_qubits >= budget.qubits
        )
        and constraints.max_workspace is None
        else min(
            budget.qubits,
            (
                constraints.limits.max_qubits
                if constraints.limits.max_qubits is not None
                else budget.qubits
            ),
            (
                position + constraints.max_workspace
                if constraints.max_workspace is not None
                else budget.qubits
            ),
        )
    )
    identities = (
        program.semantic_identity,
        *(f.semantic_identity for f in sorted(functions, key=lambda f: f.name)),
    )

    def build(strategy: Schedule, *, materialize: bool = False) -> RegisterCandidate:
        return schedule_register_program(
            program,
            functions,
            n_qubits=budget.qubits,
            max_operations=budget.operations,
            scheduling=strategy,
            _materialize_scores=materialize,
            _clean_qubits=clean_qubits,
            _max_effects=_max_effects,
        )

    def build_boolean() -> RegisterCandidate:
        return schedule_register_program(
            program,
            functions,
            n_qubits=budget.qubits,
            max_operations=budget.operations,
            boolean_values=True,
            _clean_qubits=clean_qubits,
            _max_effects=_max_effects,
        )

    return _select_candidates(
        build,
        identities,
        mapping,
        position,
        constraints,
        budget,
        target,
        objective,
        optional_boolean=build_boolean if include_boolean else None,
        materialized=(lambda: build("retain", materialize=True)) if has_score else None,
    )


def _select_candidates(
    build: Callable[[Schedule], ArithmeticCandidate | RegisterCandidate],
    identities: tuple[str, ...],
    mapping: Mapping[str, tuple[int, ...]],
    position: int,
    constraints: Constraints,
    budget: ConstructionBudget,
    target: Target,
    objective: Literal["width", "depth"],
    *,
    preparation: tuple[Instruction, ...] = (),
    optional_boolean: Callable[[], RegisterCandidate] | None = None,
    materialized: Callable[[], RegisterCandidate] | None = None,
) -> Selection:
    """Share target checks, final costs, ranking and recovery across both builders."""
    rows: list[CandidateRow] = []
    # All candidates share one target and operation budget. Reuse only
    # exact source content within this request; each row still checks identities,
    # resources and its own workspace constraints. Shared products remain sealed
    # by TargetProduct.validate(), including their nested mutable IR annotations.
    products: dict[str, TargetProduct] = {}
    complete = True
    builders: list[
        tuple[CandidateStrategy, Callable[[], ArithmeticCandidate | RegisterCandidate]]
    ] = [
        ("retain", lambda: build("retain")),
        ("recompute", lambda: build("recompute")),
    ]
    if optional_boolean is not None:
        builders.append(("boolean", optional_boolean))
    if materialized is not None:
        builders.append(("materialized", materialized))
    for index, (strategy, build_candidate) in enumerate(builders):
        start = perf_counter()
        arithmetic = None
        product = None
        resources = None
        stages: tuple[tuple[str, ResourceEstimate], ...] = ()
        diagnostics: tuple[Diagnostic, ...] = ()
        # Each optional lowering has a fixed slot after both legacy checks.
        checked_legacy = min(index, 1)
        if checked_legacy >= budget.candidate_checks or position > budget.qubits:
            diagnostics = (
                Diagnostic(
                    "selection.budget",
                    "candidate checks or input/output construction capacity exhausted",
                ),
            )
            complete = False
        else:
            try:
                arithmetic = build_candidate()
                construction_seconds = perf_counter() - start
                segments = (
                    arithmetic.segments
                    if isinstance(arithmetic, RegisterCandidate)
                    else (arithmetic,)
                )
                if (target.basis is not None or target.couplings) and any(
                    rule == "terminal_borrowed_fourier_sum"
                    for segment in segments
                    for _, rule in segment.implementation_rules
                ):
                    raise TargetError(
                        "target.unsupported",
                        "borrowed Fourier sums require a native logical "
                        "target; phase-preserving target conversion is not admitted",
                    )
                # Contiguous fresh pool: trim unused trailing capacity, not costs.
                circuit = replace(
                    arithmetic.circuit,
                    n_wires=position + arithmetic.peak_workspace,
                    shape=(),
                    dtype=target.config.complex_dtype,
                )
                arithmetic = replace(arithmetic, circuit=circuit)
                construction_seconds = perf_counter() - start
                source = replace(
                    circuit, instructions=(*preparation, *circuit.instructions)
                )
                source_identity = source.content_hash
                product = products.get(source_identity)
                if product is None:
                    product = compile_target(source, target, budget.operations)
                product.validate()
                products[source_identity] = product
                resources = estimate_resources(product.executable)
                stages = tuple(
                    (name, estimate_resources(program))
                    for name, program in product.stages
                )
                diagnostics = constraints.violations(
                    resources, arithmetic.peak_workspace
                )
            except BooleanCandidateError as error:
                code = (
                    "selection.budget"
                    if error.exhausted
                    else "selection.boolean.refused"
                )
                diagnostics = (Diagnostic(code, str(error)),)
                complete = complete and not error.exhausted
            except HybridVerificationError as error:
                diagnostics = error.diagnostics
                complete = False
            except TargetError as error:
                diagnostics = (Diagnostic(error.code, str(error)),)
                if error.code in {"target.budget", "target.identity"}:
                    complete = False
        elapsed = (
            construction_seconds if arithmetic is not None else perf_counter() - start
        )
        rows.append(
            CandidateRow(
                strategy,
                identities,
                arithmetic,
                product,
                resources,
                stages,
                diagnostics,
                elapsed,
            )
        )
    feasible = [row for row in rows if row.feasible]
    selected = (
        min(feasible, key=lambda row: _rank(row, objective))
        if complete and feasible
        else None
    )
    recoveries = (
        tuple(
            _recover(row, constraints)
            for row in rows
            if row.target is not None and row.diagnostics
        )
        if complete and selected is None
        else ()
    )
    diagnostics = (
        ()
        if selected is not None
        else (
            Diagnostic(
                (
                    (
                        "selection.infeasible"
                        if any(row.target is not None for row in rows)
                        else "selection.unsupported_target"
                    )
                    if complete
                    else "selection.budget"
                ),
                (
                    "no feasible checked candidate"
                    if complete
                    else "incomplete evaluation; no best-so-far program is authorized"
                ),
            ),
        )
    )
    if selected is not None:
        assert selected.resources is not None
        if materialized is not None:
            lowering = (
                "materialized" if selected.strategy == "materialized" else "direct"
            )
            diagnostics = (
                *diagnostics,
                Diagnostic(
                    "selection.computed_rotation",
                    f"{lowering} score rotation selected by {objective} ranking among "
                    f"feasible candidates ({selected.resources.n_qubits} qubits, "
                    f"depth {selected.resources.depth}, "
                    f"{selected.resources.n_operations} operations)",
                ),
            )
        for other in rows:
            if other.resources is None:
                continue
            if 0 < other.resources.n_qubits - selected.resources.n_qubits <= 1 and (
                selected.resources.depth >= 2 * max(1, other.resources.depth)
                or selected.resources.n_operations
                >= 2 * max(1, other.resources.n_operations)
            ):
                diagnostics = (
                    *diagnostics,
                    Diagnostic(
                        "selection.tradeoff",
                        f"{selected.strategy} saves at most one qubit but doubles depth/operations versus {other.strategy}; inspect both rows",
                    ),
                )
    return Selection(
        tuple(rows),
        selected,
        MappingProxyType(mapping),
        constraints,
        target,
        objective,
        complete,
        recoveries,
        diagnostics,
    )
