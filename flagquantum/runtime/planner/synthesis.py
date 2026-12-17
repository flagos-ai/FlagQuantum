"""Private CS06-A checks over the existing sealed Runtime execution plan."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

import torch

from flagquantum.compiler import ResourceEstimate, estimate_resources
from flagquantum.compiler.construction.verification.constraints import CircuitLimits
from flagquantum.compiler.lowering.basis_conversion import require_basis
from flagquantum.compiler.pipeline import schedule_layers
from flagquantum.compiler.topology.coupling import CouplingMap
from flagquantum.compiler.topology.layout import (
    Layout,
    _routing_swap_phases,
    final_layout,
)
from flagquantum.core.classical.control import (
    is_classical_control_instruction as instruction_is_dynamic,
)
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.operators.channels import amplitude_damping_channel
from flagquantum.core.operators.schema import get_operator_schema
from flagquantum.core.runtime_config import RuntimeConfig
from flagquantum.runtime.execution_plan import ExecutionPlan
from flagquantum.runtime.execution_plan_contract import (
    _canonical_program,
    _inspect_plan,
    canonical_json,
)
from flagquantum.runtime.results import ExecutionResult
from flagquantum.runtime.results.adapters import native_mps


class ExecutionContractError(ValueError):
    """A private execution check failed, with an actionable category."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


def _check_limits(limits: CircuitLimits, resources: ResourceEstimate) -> None:
    violations = limits.violations(resources)
    if violations:
        raise ExecutionContractError(
            "execution.constraints", "; ".join(d.message for d in violations)
        )


_UNBOUNDED_LIMITS = CircuitLimits()


@dataclass(frozen=True)
class _ValidatedProgram:
    """Keep device and precision with the IR for one inspection only."""

    circuit: CircuitIR
    device: str
    precision: str


def _program(plan: ExecutionPlan) -> tuple[_ValidatedProgram, str, str]:
    """Validate this call and return the canonical program and its checked identities."""
    if not isinstance(plan, ExecutionPlan):
        raise TypeError("inspection requires an existing ExecutionPlan from fq.plan")
    payload, sealed_program = _inspect_plan(plan)
    identity = str(payload["identity"])
    decision = payload["decision"]
    fingerprints = payload["fingerprints"]
    assert isinstance(decision, Mapping)
    assert isinstance(fingerprints, Mapping)
    if (
        plan.analysis is None
        or decision["method"] not in {"statevector", "density_matrix", "mps"}
        or plan.state_mode != decision["method"]
        or decision["backend"] not in {"torch", "pytorch"}
        or (
            decision["device"] != "cpu"
            and (
                decision["method"] != "statevector"
                or decision["device"] not in {"cuda:0", "flagos:0"}
            )
        )
        or type(plan.world_size) is not int
        or plan.world_size != 1
        or decision["world_size"] != 1
        or decision["batch_size"] != 1
        or decision["precision"] not in {"complex64", "complex128"}
        or decision["target"] not in {"auto", "state"}
        or decision["allow_approximate"]
        or decision["allow_backend_fallback"]
        or (
            decision["method"] in {"statevector", "mps"}
            and plan.noisy_execution_plan is not None
        )
        or payload["extensions"]
    ):
        raise ExecutionContractError(
            "execution.profile",
            "require exact local torch execution without fallback; accelerators require statevectors",
        )
    program_fingerprint = fingerprints["program"]
    # Decode this freshly validated snapshot once. Independent public calls
    # still validate their own payload and all live controls below.
    assert isinstance(program_fingerprint, str)
    del payload, fingerprints
    if plan.state_bytes != decision["state_bytes"]:
        raise ExecutionContractError(
            "execution.controls", "state allocation differs from the sealed decision"
        )
    if not isinstance(plan.runtime_config, Mapping):
        raise ExecutionContractError(
            "execution.controls", "missing execution RuntimeConfig"
        )
    try:
        config = RuntimeConfig.from_manifest(plan.runtime_config)
    except (TypeError, ValueError) as error:
        raise ExecutionContractError("execution.controls", str(error)) from error
    if (
        config.backend not in {"torch", "pytorch"}
        or config.device != decision["device"]
        or config.complex_dtype != decision["precision"]
    ):
        raise ExecutionContractError(
            "execution.controls",
            "RuntimeConfig differs from the sealed backend, device or precision",
        )
    for index, layer in enumerate(plan.layers):
        qubits = tuple(sorted({q for gate in layer.instructions for q in gate.wires}))
        if (
            type(layer.index) is not int
            or layer.index != index
            or layer.wires != qubits
        ):
            raise ExecutionContractError(
                "execution.layers",
                "layer order or qubit summary differs from the canonical program",
            )
    if decision["method"] == "density_matrix":
        noisy = plan.noisy_execution_plan
        if noisy is None or noisy.evolution != "exact_channel":
            raise ExecutionContractError(
                "execution.profile", "reset requires exact channel evolution"
            )
        actual = sealed_program
        scheduled = replace(
            actual,
            instructions=tuple(
                gate for layer in schedule_layers(actual) for gate in layer
            ),
        )
        applied = _canonical_program(sealed_program, plan)
        if (
            scheduled.instructions
            and scheduled.content_hash
            != replace(applied, metadata=actual.metadata).content_hash
        ):
            raise ExecutionContractError(
                "execution.layers", "reset schedule differs from the sealed sequence"
            )
    else:
        actual = _canonical_program(sealed_program, plan)
    if decision["method"] == "mps":
        from flagquantum.runtime.planner.estimates import (
            estimate_mps_bytes,
            exact_basis_mps_bond,
            exact_interval_mps_bond,
        )

        bounds = (
            exact_basis_mps_bond(
                actual,
                cpu_basis_controls=decision["device"] == "cpu"
                and decision["backend"] == "torch",
            ),
            exact_interval_mps_bond(tuple(gate.wires for gate in actual.instructions)),
        )
        if not any(
            bond is not None
            and plan.state_bytes
            == estimate_mps_bytes(
                actual.n_wires,
                max_bond=bond,
                complex_bytes=16 if decision["precision"] == "complex128" else 8,
            )
            for bond in bounds
        ):
            raise ExecutionContractError(
                "execution.profile",
                "exact MPS requires a checked basis-product or independent-interval rank bound",
            )
    # Runtime already recomputed this fingerprint from the sealed program. Keep
    # its authoritative layer reconstruction, without rebuilding the record again.
    if program_fingerprint != actual.content_hash:
        raise ExecutionContractError(
            "execution.layers",
            "actual instruction layers differ from the sealed program",
        )
    if plan.analysis.n_qubits != actual.n_wires or plan.analysis.n_instructions != len(
        actual.instructions
    ):
        raise ExecutionContractError(
            "execution.controls", "analysis dimensions differ from the executable"
        )
    if actual.measurements or actual.observables:
        raise ExecutionContractError(
            "execution.profile",
            "this contract checks a full state, without output projections",
        )
    expected_reset = (
        amplitude_damping_channel(1.0, dtype=torch.complex128, device="cpu").kraus
        if decision["method"] == "density_matrix"
        else ()
    )
    resets = 0
    for gate in actual.instructions:
        if (
            decision["method"] == "density_matrix"
            and gate.name == "amplitude_damping"
            and len(gate.wires) == 1
            and gate.params == {"gamma": 1.0}
            and gate.metadata == {"is_channel": True}
            and isinstance(gate.matrix, tuple)
            and len(gate.matrix) == 2
            and all(
                isinstance(matrix, torch.Tensor) and torch.equal(matrix, expected)
                for matrix, expected in zip(
                    gate.matrix,
                    expected_reset,
                    strict=True,
                )
            )
        ):
            resets += 1
            continue
        schema = get_operator_schema(gate.name)
        if (
            schema is None
            or schema.semantic_kind != "unitary"
            or gate.matrix is not None
            or instruction_is_dynamic(gate)
        ):
            raise ExecutionContractError(
                "execution.profile",
                "require registered static unitaries with explicit gate semantics",
            )
    if decision["method"] == "density_matrix" and resets == 0:
        raise ExecutionContractError(
            "execution.profile", "density execution needs a checked full reset"
        )
    return (
        _ValidatedProgram(actual, config.device, config.complex_dtype),
        identity,
        program_fingerprint,
    )


def _controls(plan: ExecutionPlan, program: CircuitIR) -> str:
    return canonical_json(
        {
            "runtime_config": plan.runtime_config,
            # The existing plan serializer retains routing in the canonical
            # program, but does not restore the optional diagnostic field.
            "routing_plan": (
                plan.routing_plan
                if plan.routing_plan is not None
                else program.metadata.get("routing", {})
            ),
            "state_mode": plan.state_mode,
            "world_size": plan.world_size,
            "state_bytes": plan.state_bytes,
        }
    )


def _placement(value: object, n: int) -> Layout:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != n
        or any(type(q) is not int for q in value)
    ):
        raise ExecutionContractError(
            "execution.layout",
            "routing must describe every logical qubit with plain integer slots",
        )
    return Layout(value)


def _layout(
    program: CircuitIR, plan: ExecutionPlan, coupling: CouplingMap | None
) -> Layout:
    n = program.n_wires
    if coupling is not None:
        if not isinstance(coupling, CouplingMap) or coupling.n_qubits != n:
            raise ExecutionContractError(
                "execution.topology",
                "provide an undirected CouplingMap with exactly the executable width",
            )
        edges = set(coupling.edges)
        for gate in program.instructions:
            if len(gate.wires) > 2 or (
                len(gate.wires) == 2 and tuple(sorted(gate.wires)) not in edges
            ):
                raise ExecutionContractError(
                    "execution.topology",
                    f"{gate.name}{gate.wires} has no admitted two-qubit coupling",
                )
    routing = program.metadata.get("routing")
    if not routing:
        if plan.routing_plan or any(
            g.metadata.get("routing_phase") is not None for g in program.instructions
        ):
            raise ExecutionContractError(
                "execution.layout",
                "Runtime routing controls have no corresponding program witness",
            )
        return Layout(range(n))
    if not isinstance(routing, dict) or coupling is None:
        raise ExecutionContractError(
            "execution.layout",
            "routed admission requires matching program evidence and an explicit topology",
        )
    if (
        routing.get("schema") != "flagquantum_routing_plan_v1"
        or routing.get("strategy") != "persistent_layout"
        or routing.get("direction_semantics") != "logical_wire_order_preserved"
        or routing.get("coupling_n_wires") != n
        or type(routing.get("mapping_restored")) is not bool
    ):
        raise ExecutionContractError(
            "execution.layout",
            "only intact v1 undirected persistent-layout routes are admitted",
        )
    if plan.routing_plan is not None and canonical_json(
        plan.routing_plan
    ) != canonical_json(routing):
        raise ExecutionContractError(
            "execution.layout",
            "Runtime routing controls differ from the executable routing witness",
        )
    if canonical_json(routing.get("coupling_edges")) != canonical_json(coupling.edges):
        raise ExecutionContractError(
            "execution.topology", "requested coupling differs from the routing witness"
        )
    try:
        initial = _placement(routing.get("initial_logical_to_physical"), n)
        before_restore = _placement(routing.get("pre_restore_logical_to_physical"), n)
        final = final_layout(program)
        marked = _routing_swap_phases(program)
    except ValueError as error:
        raise ExecutionContractError("execution.layout", str(error)) from error
    if initial != Layout(range(n)) or final.physical_slot_count != n:
        raise ExecutionContractError(
            "execution.layout",
            "initial placement and allocated physical slots are outside this contract",
        )
    for index, phase, _ in marked:
        source = program.instructions[index].metadata.get("source_instruction_index")
        if (
            type(source) is not int
            or source < 0
            or phase not in {"forward", "orientation", "final_restore"}
        ):
            raise ExecutionContractError(
                "execution.layout", "routed SWAP provenance is unsupported"
            )
    count = routing.get(
        "post_optimization_inserted_swap_count", routing.get("inserted_swap_count")
    )
    if type(count) is not int or count != len(marked):
        raise ExecutionContractError(
            "execution.layout", "routed SWAP count lacks complete instruction evidence"
        )
    if (
        initial.apply_swaps(tuple(pair for _, _, pair in marked)) != final
        or initial.apply_swaps(
            tuple(pair for _, phase, pair in marked if phase != "final_restore")
        )
        != before_restore
        or (routing["mapping_restored"] and final != initial)
        or (not routing["mapping_restored"] and final != before_restore)
    ):
        raise ExecutionContractError(
            "execution.layout",
            "replayed SWAPs disagree with the reported logical layout",
        )
    return final


@dataclass(frozen=True)
class CheckedExecution:
    """Private view of a checked plan; no execution or source-authentication role."""

    plan: ExecutionPlan
    limits: CircuitLimits
    basis: tuple[str, ...] | None
    coupling: CouplingMap | None
    registers: Mapping[str, tuple[int, ...]]
    _identity: str
    _program_hash: str
    _controls_json: str
    numeric_formats: tuple[tuple[str, bool, int], ...] = ()

    def _check(self, plan: ExecutionPlan) -> _ValidatedProgram:
        validated, identity, program_hash = _program(plan)
        program = validated.circuit
        if (
            identity != self._identity
            or program_hash != self._program_hash
            or _controls(plan, program) != self._controls_json
        ):
            raise ExecutionContractError(
                "execution.identity",
                "program, configuration or layout changed; inspect a new plan",
            )
        _check_basis(program, self.basis)
        _layout(program, plan, self.coupling)
        return validated

    @property
    def resources(self) -> ResourceEstimate:
        return self._inspect()[1]

    def _inspect(self) -> tuple[_ValidatedProgram, ResourceEstimate]:
        """Return one freshly checked executable and its measured resources."""
        validated = self._check(self.plan)
        resources = estimate_resources(validated.circuit)
        _check_limits(self.limits, resources)
        return validated, resources

    def verify_result(self, result: ExecutionResult) -> ResourceEstimate:
        """Verify association and actual executable costs without planning or running."""
        checked_program = self._check(self.plan).circuit
        if not isinstance(result.plan, ExecutionPlan):
            raise ExecutionContractError(
                "execution.identity", "result has no matching executable plan"
            )
        program = (
            checked_program
            if result.plan is self.plan
            else self._check(result.plan).circuit
        )
        state = result.state
        expected_dtype = (
            torch.complex128
            if result.plan.precision == "complex128"
            else torch.complex64
        )
        if result.plan.state_mode == "mps":
            native = native_mps(result)
            if (
                native is None
                or native.bsz != 1
                or native.n_qubits != program.n_wires
                or native.device.type != "cpu"
                or native.dtype != expected_dtype
                or native.truncation_records
                or sum(t.numel() * t.element_size() for t in native.tensors)
                > result.plan.state_bytes
            ):
                raise ExecutionContractError(
                    "execution.result",
                    "require the exact CPU MPS returned by the checked plan",
                )
            resources = estimate_resources(program)
            _check_limits(self.limits, resources)
            return resources
        dimension = 1 << program.n_wires
        valid_shapes = (
            {(dimension, dimension), (1, dimension, dimension)}
            if result.plan.state_mode == "density_matrix"
            else {(dimension,), (1, dimension)}
        )
        if (
            not isinstance(state, torch.Tensor)
            or str(state.device) != result.plan.device
            or state.dtype != expected_dtype
            or tuple(state.shape) not in valid_shapes
        ):
            raise ExecutionContractError(
                "execution.result",
                "require a materialized state matching the plan device, dimensions and precision",
            )
        resources = estimate_resources(program)
        _check_limits(self.limits, resources)
        return resources


def _check_basis(program: CircuitIR, gates: tuple[str, ...] | None) -> None:
    if gates is not None:
        outside = sorted({gate.name for gate in program.instructions} - set(gates))
        if outside:
            raise ExecutionContractError(
                "execution.basis",
                f"actual executable contains {outside} outside the requested basis; no conversion or substitution was performed",
            )


def inspect_execution(
    plan: ExecutionPlan,
    *,
    limits: CircuitLimits = _UNBOUNDED_LIMITS,
    basis: Iterable[str] | None = None,
    coupling: CouplingMap | None = None,
    registers: Mapping[str, Sequence[int]] | None = None,
) -> CheckedExecution:
    """Check a sealed plan before execution; perform no planning or conversion.

    Resource ceilings cover its entire executable. Logical named ports are caller
    declarations checked/projected through a replayed Compiler layout; source
    semantic ownership and workspace cleanup remain Compiler obligations.
    """
    checked, _ = _inspect_execution_with_resources(
        plan, limits=limits, basis=basis, coupling=coupling, registers=registers
    )
    return checked


def _inspect_execution_with_resources(
    plan: ExecutionPlan,
    *,
    limits: CircuitLimits = _UNBOUNDED_LIMITS,
    basis: Iterable[str] | None = None,
    coupling: CouplingMap | None = None,
    registers: Mapping[str, Sequence[int]] | None = None,
) -> tuple[CheckedExecution, ResourceEstimate]:
    """Return this inspection's costs for the immediate construction caller.

    Nothing is cached on the checked plan: later resource access and execution
    still revalidate the mutable payload and actual instruction layers.
    """
    if not isinstance(limits, CircuitLimits):
        raise TypeError("limits must be CircuitLimits")
    validated, identity, program_hash = _program(plan)
    program = validated.circuit
    gates = None if basis is None else require_basis(basis)
    _check_basis(program, gates)
    layout = _layout(program, plan, coupling)
    mapped: dict[str, tuple[int, ...]] = {}
    seen: set[int] = set()
    if registers is not None and not isinstance(registers, Mapping):
        raise TypeError("registers must map logical names to qubit sequences")
    for name, ports in (registers or {}).items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(ports, Sequence)
            or not ports
        ):
            raise ExecutionContractError(
                "execution.registers",
                "provide nonempty names and nonempty logical qubit sequences",
            )
        for q in ports:
            if type(q) is not int or not 0 <= q < layout.n_qubits or q in seen:
                raise ExecutionContractError(
                    "execution.registers",
                    "logical named ports must be bounded plain integers and disjoint",
                )
            seen.add(q)
        mapped[name] = tuple(layout.physical_of(q) for q in ports)
    resources = estimate_resources(program)
    _check_limits(limits, resources)
    checked = CheckedExecution(
        plan,
        limits,
        gates,
        coupling,
        MappingProxyType(mapped),
        identity,
        program_hash,
        _controls(plan, program),
    )
    return checked, resources
