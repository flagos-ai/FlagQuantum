"""Bind named scalar angles per attempt without retaining them in a plan."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from ctypes import c_float
from dataclasses import dataclass, replace
from functools import cached_property
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction, MeasurementNode
from flagquantum.core.operators.schema import get_operator_schema

from ..core.parameters import (
    Parameter,
    ParameterExpression,
    parameter_names_in_value,
)
from ..errors import CapabilityError, ValidationError
from ._initial_state import validate_input_options, validate_input_program
from .builder_compilation import _bind_named_instructions
from .options import ExecutionOptions
from .options_resolver import circuit_execution_constraints, resolve_execution_options

if TYPE_CHECKING:
    from .execution_plan import ExecutionPlan
    from .execution_plan_contract import _LocalStatevectorExecution
    from .executors.statevector.graphs.adaptive import NamedReplay


def parameter_names(program: CircuitIR) -> tuple[str, ...]:
    names = set()
    for gate in program:
        for value in gate.params.values():
            if type(value) is Parameter:
                names.add(value.name)
            elif type(value) not in (int, float):
                names.update(parameter_names_in_value(value))
    return tuple(sorted(names))


def _contains_tensor(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, ParameterExpression):
        return _contains_tensor(value.args)
    if isinstance(value, Mapping):
        return any(_contains_tensor(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_tensor(item) for item in value)
    return False


def _direct_names(program: CircuitIR) -> frozenset[str] | None:
    """Check plain scalar slots in one pass, leaving complex cases to the full validator."""
    if _contains_tensor(program.metadata):
        return None
    names = set()
    for gate in program:
        if gate.metadata or type(gate.params) is not dict:
            return None
        schema = get_operator_schema(gate.name)
        if schema is None or gate.params.keys() != set(schema.parameters):
            return None
        for value in gate.params.values():
            if type(value) is Parameter:
                names.add(value.name)
            elif type(value) not in (int, float):
                return None
    return frozenset(names) if names else None


def validate_runtime_program(program: CircuitIR) -> frozenset[str] | None:
    """Keep named binding within the existing static unitary input boundary."""
    try:
        validate_input_program(program)
    except CapabilityError as error:
        raise CapabilityError(
            "runtime inputs require ordinary static unitary gates and state/probability outputs"
        ) from error
    direct = _direct_names(program)
    if direct is not None:
        return direct
    if not parameter_names(program):
        raise ValidationError("runtime inputs require declared symbolic parameters")
    if _contains_tensor(
        (program.metadata, tuple(item.params for item in program.instructions))
    ) or any(_contains_tensor(item.metadata) for item in program.instructions):
        raise CapabilityError("runtime input templates cannot capture tensor literals")
    for instruction in program.instructions:
        schema = get_operator_schema(instruction.name)
        if schema is None or set(instruction.params) != set(schema.parameters):
            raise CapabilityError(
                "runtime inputs require exactly the declared gate parameters"
            )
        if any(not _scalar_expression(value) for value in instruction.params.values()):
            raise CapabilityError(
                "runtime input templates require scalar angle expressions"
            )
    return None


def _scalar_expression(value: object) -> bool:
    if isinstance(value, ParameterExpression):
        return all(_scalar_expression(item) for item in value.args)
    return isinstance(value, Parameter) or (
        isinstance(value, Real) and not isinstance(value, bool)
    )


def validate_runtime_decision(
    program: CircuitIR, decision: Mapping[str, object], resolved: Mapping[str, object]
) -> None:
    validate_runtime_program(program)
    backend = str(decision["backend"])
    device = str(decision["device"])
    allowed = {
        "torch": {"cpu", "cuda", "flagos"},
        "pytorch": {"cpu", "cuda", "flagos"},
        "jax": {"cpu", "cuda"},
        "triton": {"cuda", "flagos"},
    }
    if backend not in allowed or device.split(":", 1)[0] not in allowed[backend]:
        raise CapabilityError(
            "runtime input plan has an unsupported backend/device route"
        )
    requested_backend = resolved["backend"]
    if requested_backend not in ("auto", backend) and not (
        backend in {"torch", "pytorch"} and requested_backend in {"torch", "pytorch"}
    ):
        raise ValidationError(
            "runtime input backend decision disagrees with resolved backend"
        )
    if resolved["device"] not in ("auto", device):
        raise ValidationError(
            "runtime input device decision disagrees with resolved device"
        )
    tn = resolved["method"] == "tensor_network"
    if tn and (
        backend != "triton"
        or device.partition(":")[0] != "cuda"
        or requested_backend != "triton"
    ):
        raise CapabilityError("tensor network runtime inputs require Triton CUDA")
    try:
        validate_input_options(
            program,
            {**decision, "backend": "pytorch", "device": "cpu"},
            {**resolved, "backend": "pytorch", "device": "cpu"},
            method="tensor_network" if tn else "statevector",
        )
    except CapabilityError as error:
        raise CapabilityError(
            "runtime inputs require exact unbatched statevector or Triton CUDA tensor network execution"
        ) from error
    limit = decision["memory_limit_bytes"]
    state_bytes = decision["state_bytes"]
    if isinstance(limit, int) and isinstance(state_bytes, int) and state_bytes > limit:
        raise CapabilityError("runtime inputs exceed the state memory budget")


def _input_mapping(inputs: object) -> Mapping[str, object]:
    if inputs is None:
        raise ValidationError("this ExecutionPlan requires inputs on every execution")
    if not isinstance(inputs, Mapping) or any(type(key) is not str for key in inputs):
        raise TypeError("inputs must be a mapping with string keys")
    return inputs


def _checked_inputs(
    program: CircuitIR,
    inputs: object,
    *,
    precision: str,
    gradients: bool,
    names: frozenset[str] | None = None,
) -> dict[str, torch.Tensor]:
    values = _input_mapping(inputs)
    if set(values) != (
        names if names is not None else frozenset(parameter_names(program))
    ):
        raise ValidationError("inputs must exactly cover the symbolic parameter names")
    dtype = torch.float64 if precision == "complex128" else torch.float32
    checked: dict[str, torch.Tensor] = {}
    for name, value in values.items():
        if type(value) is float:
            if not isfinite(value):
                raise ValidationError("runtime angles must be finite")
            tensor = torch.tensor(value, dtype=dtype)
        elif isinstance(value, torch.Tensor) and type(value) in (
            torch.Tensor,
            torch.nn.Parameter,
        ):
            tensor = value
        else:
            raise TypeError("runtime angles must be Python floats or scalar tensors")
        if tensor.device.type != "cpu" or tensor.layout != torch.strided:
            raise CapabilityError("runtime angles require dense strided CPU storage")
        if tensor.shape != () or tensor.dtype != dtype:
            raise ValidationError(
                "runtime angle shape or precision does not match plan"
            )
        # This is already a dense CPU scalar. Check after conversion so a
        # finite Python float overflowing float32 is still rejected.
        if not isfinite(tensor.detach().item()):
            raise ValidationError("runtime angles must be finite")
        if tensor.requires_grad and not gradients:
            raise CapabilityError("gradient inputs require a gradient-capable plan")
        checked[name] = tensor
    return checked


@dataclass(frozen=True)
class _BindingTemplate:
    """Plan-owned symbolic structure. Input tensors belong to one call only."""

    names: frozenset[str]
    direct: bool
    dynamic: tuple[int, ...]
    guards: tuple[tuple[Instruction, tuple[tuple[str, object], ...]], ...]

    @cached_property
    def graph_structure(
        self,
    ) -> tuple[tuple[str, tuple[int, ...], tuple[str, ...]], ...]:
        """Reuse only validated wiring. Device and artifact selection stay live."""
        return tuple(
            (item.name, item.wires, tuple(sorted(item.params)))
            for item, _ in self.guards
        )

    @cached_property
    def named_replay(self) -> NamedReplay:
        from .executors.statevector.graphs.adaptive import NamedReplay

        return NamedReplay(self.graph_structure)

    @cached_property
    def rotation_slots(self) -> tuple[tuple[int, str], ...]:
        """Only direct scalar rotations can bypass instruction materialization."""
        if not self.direct or len(self.dynamic) < 4:
            return ()
        slots = []
        for i in self.dynamic:
            gate, _ = self.guards[i]
            theta = gate.params.get("theta")
            if (
                gate.name not in ("rx", "ry", "rz")
                or len(gate.params) != 1
                or type(theta) is not Parameter
            ):
                return ()
            slots.append((i, theta.name))
        return tuple(slots)

    def unchanged(self) -> bool:
        # Layer and instruction objects are frozen, their mappings are not.
        # Values are immutable scalar literals or frozen symbolic expressions.
        for item, params in self.guards:
            if item.metadata or len(item.params) != len(params):
                return False
            for name, value in params:
                if item.params.get(name) is not value:
                    return False
        return True

    def bind(
        self, program: CircuitIR, values: Mapping[str, torch.Tensor | float]
    ) -> CircuitIR:
        instructions = list(program.instructions)
        bound = _bind_named_instructions(
            (instructions[i] for i in self.dynamic), values
        )
        for index, instruction in zip(self.dynamic, bound, strict=True):
            instructions[index] = instruction
        return replace(program, instructions=tuple(instructions))


def _immutable_input(value: object) -> bool:
    if type(value) is ParameterExpression:
        return type(value.args) is tuple and all(
            _immutable_input(arg) for arg in value.args
        )
    return type(value) in (int, float, Parameter)


def prepare_binding_template(live: CircuitIR) -> _BindingTemplate | None:
    """Track edits without serializing a full immutable program per attempt."""
    guards = []
    dynamic = []
    for i, item in enumerate(live.instructions):
        if (
            type(item.params) is not dict
            or item.metadata
            or item.matrix is not None
            or not all(_immutable_input(v) for v in item.params.values())
        ):
            return None
        guards.append((item, tuple(item.params.items())))
        if any(
            isinstance(v, (Parameter, ParameterExpression))
            for v in item.params.values()
        ):
            dynamic.append(i)
    return _BindingTemplate(
        frozenset(parameter_names(live)),
        all(
            type(v) is not ParameterExpression
            for i in dynamic
            for v in live.instructions[i].params.values()
        ),
        tuple(dynamic),
        tuple(guards),
    )


def _bind_program(
    program: CircuitIR, values: Mapping[str, torch.Tensor | float]
) -> CircuitIR:
    return replace(
        program,
        instructions=_bind_named_instructions(program.instructions, values),
    )


def plan_runtime_inputs(
    circuit: object,
    inputs: object,
    *,
    options: ExecutionOptions | None,
    measurements: Sequence[MeasurementNode] | None,
) -> ExecutionPlan:
    """Prepare a symbolic plan once using the existing resolver and planner."""
    from ..circuit import Circuit
    from .distributed.backend_policy import resolve_distributed_backend_policy
    from .execution_plan_contract import (
        attach_execution_contract,
        runtime_inputs_extension,
    )
    from .planner import _validated_plan_program, plan_advanced

    if type(circuit) is not Circuit:
        raise CapabilityError(
            "runtime inputs currently accept ordinary Circuit sources only"
        )
    if circuit.circuit_param.get("inputs") is not None:
        raise CapabilityError(
            "runtime inputs cannot use Circuit construction initial states"
        )
    if options is not None and not isinstance(options, ExecutionOptions):
        raise TypeError("options must be an ExecutionOptions or None")
    source = _validated_plan_program(
        circuit, measurements=measurements, noise_model=None
    )
    direct = validate_runtime_program(source)
    values = _input_mapping(inputs)
    gradient_needed = any(
        isinstance(value, torch.Tensor) and value.requires_grad
        for value in values.values()
    )
    if gradient_needed and options is not None and options.require_gradients is False:
        raise ValidationError(
            "require_gradients=False conflicts with gradient-bearing inputs"
        )
    resolved = resolve_execution_options(
        options,
        policy_options=ExecutionOptions(require_gradients=gradient_needed),
        program_constraints=circuit_execution_constraints(circuit),
    )
    if (
        (
            resolved.method not in ("auto", "statevector")
            and not (
                resolved.backend == "triton" and resolved.method == "tensor_network"
            )
        )
        or resolved.backend not in ("auto", "pytorch", "torch", "jax", "triton")
        or resolved.device.split(":", 1)[0] not in ("auto", "cpu", "cuda", "flagos")
        or resolved.target not in ("auto", "state")
        or resolved.batch_size != 1
        or resolved.shots is not None
        or resolved.allow_approximate
        or resolved.allow_backend_fallback
        or resolve_distributed_backend_policy().effective_world_size != 1
    ):
        raise CapabilityError(
            "runtime inputs require exact unbatched statevector or Triton CUDA tensor network execution"
        )
    from .simulation_routes import validate_simulation_route

    validate_simulation_route(
        resolved.backend,
        resolved.device,
        program=source,
        options=resolved,
        world_size=1,
    )
    checked = _checked_inputs(
        source,
        values,
        precision=resolved.precision,
        gradients=resolved.require_gradients,
        names=direct,
    )
    # Plain placeholders are covered by _checked_inputs. Only expressions
    # can overflow when evaluated before planning.
    if (
        resolved.backend != "triton"
        or resolved.require_gradients
        or not resolved.device.startswith("cuda")
        or direct is None
    ):
        _bind_program(source, checked)
    minimum_bytes = (2**source.n_wires) * (
        16 if resolved.precision == "complex128" else 8
    )
    if (
        resolved.memory_limit_bytes is not None
        and minimum_bytes > resolved.memory_limit_bytes
    ):
        raise CapabilityError("runtime inputs exceed the state memory budget")
    internal = plan_advanced(
        source,
        complex_bytes=16 if resolved.precision == "complex128" else 8,
        memory_limit_bytes=resolved.memory_limit_bytes,
        state_mode=(
            "tensor_network" if resolved.method == "tensor_network" else "statevector"
        ),
        require_gradients=resolved.require_gradients,
        allow_approximate=False,
        optimize=False,
    )
    if internal.analysis is None or internal.analysis.n_qubits != source.n_wires:
        raise CapabilityError("runtime input planning cannot introduce work qubits")
    return attach_execution_contract(
        internal,
        program=source,
        requested_options=options or ExecutionOptions(),
        resolved_options=resolved,
        input_extension=runtime_inputs_extension(source),
    )


def bind_runtime_inputs(
    plan: ExecutionPlan,
    inputs: object,
    *,
    prepared: _LocalStatevectorExecution | None = None,
) -> CircuitIR:
    """Return one attempt's numerical IR, preserving tensors and the sealed plan."""
    from .execution_plan_contract import (
        ExecutionPlanContractError,
        _require_mapping,
        has_runtime_inputs_extension,
        plan_execution_program,
    )

    payload = prepared.payload if prepared is not None else plan.to_dict()
    if not has_runtime_inputs_extension(payload):
        raise CapabilityError("this plan does not accept runtime inputs")
    program = prepared.program if prepared is not None else plan_execution_program(plan)
    fingerprints = _require_mapping(
        "ExecutionPlan.fingerprints", payload["fingerprints"]
    )
    template = prepared.binding if prepared is not None else None
    if template is None and program.content_hash != fingerprints["program"]:
        raise ExecutionPlanContractError(
            "program_fingerprint_mismatch",
            "live layers differ from the sealed symbolic template",
        )
    checked = checked_runtime_values(
        plan,
        program,
        payload,
        inputs,
        template.names if template is not None else None,
        scalar=template is not None
        and template.direct
        and plan.state_mode == "tensor_network"
        and len(template.dynamic) >= 4,
    )
    if template is not None:
        return template.bind(program, checked)
    return _bind_program(program, checked)


def checked_runtime_values(
    plan: ExecutionPlan,
    program: CircuitIR,
    payload: Mapping[str, object],
    inputs: object,
    names: frozenset[str] | None,
    *,
    scalar: bool = False,
) -> Mapping[str, torch.Tensor | float]:
    """Validate each attempt before either graph replay or numeric binding."""
    decision = payload["decision"]
    if not isinstance(decision, Mapping):  # validated by the plan codec
        raise ValidationError("runtime input plan decision must be a mapping")
    if plan.state_bytes != decision["state_bytes"]:
        raise ValidationError(
            "runtime input plan state_bytes differs from its sealed decision"
        )
    scalar = (
        scalar
        and not decision["require_gradients"]
        and decision["precision"] in ("complex64", "complex128")
    )
    if (
        scalar
        and names is not None
        and type(inputs) is dict
        and inputs.keys() == names
        and all(type(k) is str and type(v) is float for k, v in inputs.items())
    ):
        # Match checked float32 rounding (including overflow) without a
        # short-lived CPU tensor for each plain Python angle.
        angles = (
            inputs.copy()
            if decision["precision"] == "complex128"
            else {name: c_float(value).value for name, value in inputs.items()}
        )
        if not all(map(isfinite, angles.values())):
            raise ValidationError("runtime angles must be finite")
        return angles
    checked = _checked_inputs(
        program,
        inputs,
        precision=str(decision["precision"]),
        gradients=bool(decision["require_gradients"]),
        names=names,
    )
    if scalar:
        return {name: float(value.item()) for name, value in checked.items()}
    return checked


@dataclass(frozen=True)
class RotationInputs:
    """One attempt's validated values. Never store these in the replay cache."""

    template: _BindingTemplate
    values: Mapping[str, torch.Tensor | float]

    def by_instruction(self) -> dict[int, torch.Tensor | float]:
        return {i: self.values[name] for i, name in self.template.rotation_slots}

    def materialize(self, program: CircuitIR) -> CircuitIR:
        return self.template.bind(program, self.values)


def checked_rotation_inputs(
    plan: ExecutionPlan, prepared: _LocalStatevectorExecution, inputs: object
) -> RotationInputs:
    """Validate a sealed direct-rotation plan, deferring the IR until a cache miss."""
    template = prepared.binding
    if template is None or not template.rotation_slots:
        raise ValueError("expected a direct rotation template")
    values = checked_runtime_values(
        plan, prepared.program, prepared.payload, inputs, template.names, scalar=True
    )
    return RotationInputs(template, values)
