"""Reusable builder-program state for ``Module`` compilation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING, Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction, ensure_circuit_ir
from flagquantum.core.operators.schema import get_operator_schema

from ..core.parameters import ParameterExpression, bind_parameter_value
from ..errors import ExecutionError

if TYPE_CHECKING:
    from flagquantum.runtime.training.module import Module

    from ..circuit import Circuit


def _reset_builder_capture(owner: Module) -> None:
    object.__setattr__(owner, "_builder_program", None)
    owner._builder_program_signature = None
    owner._captured_builder = None
    owner._training_program = None
    owner._jax_constant_snapshots.clear()
    owner._builder_bound_circuit = None
    owner._builder_bindings.clear()
    owner._builder_slots = ()


def _bind_named_instructions(
    instructions: Iterable[Instruction], values: Mapping[str, torch.Tensor | float]
) -> tuple[Instruction, ...]:
    """Materialize one call's named angles without copying or detaching tensors."""
    # Core validates evaluated expressions as well as their input leaves: finite
    # inputs can overflow. Admission rules belong to each public entry point.
    return tuple(
        Instruction(
            name=instruction.name,
            wires=instruction.wires,
            params=bind_parameter_value(instruction.params, values),
            matrix=instruction.matrix,
            metadata=instruction.metadata,
        )
        for instruction in instructions
    )


class BuilderBindings:
    """Task-local dynamic tensors consumed by one reusable circuit program."""

    def __init__(self) -> None:
        self._values: ContextVar[tuple[torch.Tensor, ...] | None] = ContextVar(
            "flagquantum_builder_bindings", default=None
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> "BuilderBindings":
        copied = type(self)()
        memo[id(self)] = copied
        return copied

    def bind(self, values: tuple[torch.Tensor, ...]) -> None:
        self._values.set(values)

    def clear(self) -> None:
        self._values.set(None)

    def value(self, index: int) -> torch.Tensor:
        values = self._values.get()
        if values is None:
            raise RuntimeError("compiled circuit parameter slots are not bound")
        return values[index]

    def values(self) -> tuple[torch.Tensor, ...]:
        values = self._values.get()
        if values is None:
            raise RuntimeError("compiled circuit parameter slots are not bound")
        return values


class SlotParameterMapping(Mapping[str, Any]):
    def __init__(
        self,
        constants: Mapping[str, Any],
        slots: Mapping[str, int],
        bindings: BuilderBindings,
    ) -> None:
        self._constants = dict(constants)
        self._slots = dict(slots)
        self._bindings = bindings
        self._keys = tuple(dict.fromkeys((*constants, *slots)))

    def __getitem__(self, key: str) -> Any:
        if key in self._slots:
            return self._bindings.value(self._slots[key])
        return self._constants[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def _snapshot_parameters(self, values: tuple[torch.Tensor, ...]) -> dict[str, Any]:
        return {
            key: (
                values[self._slots[key]] if key in self._slots else self._constants[key]
            )
            for key in self._keys
        }


def _snapshot_tensor(value: torch.Tensor) -> torch.Tensor:
    """Detach one tensor without tripping functorch's autograd restrictions."""

    copied = value.detach().clone()
    # Functorch transforms (for example torch.func.jvp) reject setting
    # requires_grad on a tensor created inside the transform.  The snapshot is
    # a value-independent diagnostic copy; keeping it detached there is
    # preferable to refusing the transformed call.
    if torch._C._are_functorch_transforms_active():
        return copied
    return copied.requires_grad_(value.requires_grad)


def _snapshot_value(value: Any) -> Any:
    """Copy IR value containers and detach their PyTorch tensor leaves."""

    if isinstance(value, torch.Tensor):
        return _snapshot_tensor(value)
    if isinstance(value, ParameterExpression):
        return replace(value, args=tuple(_snapshot_value(item) for item in value.args))
    if isinstance(value, Mapping):
        return {key: _snapshot_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_snapshot_value(item) for item in value)
    if isinstance(value, list):
        return [_snapshot_value(item) for item in value]
    return value


def detached_ir_snapshot(ir: CircuitIR) -> CircuitIR:
    """Materialize slots and detach tensors throughout supported IR values."""

    instructions = []
    for instruction in ir.instructions:
        instructions.append(
            replace(
                instruction,
                params=_snapshot_value(instruction.params),
                matrix=_snapshot_value(instruction.matrix),
                metadata=_snapshot_value(instruction.metadata),
            )
        )
    return replace(
        ir,
        instructions=tuple(instructions),
        observables=tuple(
            replace(
                observable,
                coefficient=_snapshot_value(observable.coefficient),
                metadata=_snapshot_value(observable.metadata),
            )
            for observable in ir.observables
        ),
        measurements=tuple(
            replace(measurement, metadata=_snapshot_value(measurement.metadata))
            for measurement in ir.measurements
        ),
        metadata=_snapshot_value(ir.metadata),
    )


def can_defer_ir_snapshot(program: Any, template: CircuitIR) -> bool:
    """Replay only pure parameter graphs without lifted mutable state."""
    if not isinstance(program, torch.fx.GraphModule):
        return False
    if template.observables or template.measurements:
        return False
    if any(
        instruction.matrix is not None
        or instruction.metadata
        or (
            isinstance(instruction.params, SlotParameterMapping)
            and any(
                type(value) not in (float, int, str, bool, complex, type(None))
                for value in instruction.params._constants.values()
            )
        )
        for instruction in template.instructions
    ):
        return False
    for node in program.graph.nodes:
        if node.op in {"placeholder", "output"}:
            continue
        if node.op != "call_function" or not isinstance(
            node.target, torch._ops.OpOverload
        ):
            return False
        if node.target._schema.is_mutable or any(
            tag in node.target.tags
            for tag in (
                torch.Tag.nondeterministic_seeded,
                torch.Tag.nondeterministic_bitwise,
            )
        ):
            return False
    return True


def ir_snapshot_input_budget(template: CircuitIR) -> int:
    """Bound retained inputs by the actual scalar or batched consumed slots."""
    slot_bytes = sum(
        value.numel() * value.element_size()
        for instruction in template.instructions
        for value in instruction.params.values()
        if isinstance(value, torch.Tensor)
    )
    return max(512, 4 * slot_bytes)


def deferred_ir_snapshot(
    program: Callable[..., Any],
    template: CircuitIR,
    inputs: tuple[torch.Tensor, ...],
    slot_count: int,
) -> Callable[[], CircuitIR]:
    """Freeze consumed inputs now and materialize diagnostic IR only when read."""
    frozen = tuple(_snapshot_tensor(value) for value in inputs)
    grad_enabled = torch.is_grad_enabled()
    inference_enabled = torch.is_inference_mode_enabled()

    def materialize() -> CircuitIR:
        with (
            torch.inference_mode(inference_enabled),
            torch.set_grad_enabled(grad_enabled),
        ):
            result = program(*frozen)
            values = (result,) if isinstance(result, torch.Tensor) else tuple(result)
            if len(values) != slot_count:
                raise RuntimeError("compiled builder parameter slot count changed")
            instructions = tuple(
                (
                    replace(
                        instruction,
                        params=instruction.params._snapshot_parameters(values),
                    )
                    if isinstance(instruction.params, SlotParameterMapping)
                    else instruction
                )
                for instruction in template.instructions
            )
            return detached_ir_snapshot(replace(template, instructions=instructions))

    return materialize


@dataclass(frozen=True)
class CompiledInstruction(Instruction):
    """Validated template instruction whose parameter slots remain live."""

    params: Mapping[str, Any] = field()
    matrix: Any | None = field()
    metadata: Mapping[str, Any] = field()
    parameter_slots: tuple[int, ...]
    parameter_constants: tuple[Any, ...]

    def __post_init__(self) -> None:
        """Keep validated template IR slots lazy until the builder binds them."""


__all__ = (
    "BuilderBindings",
    "CompiledInstruction",
    "SlotParameterMapping",
    "detached_ir_snapshot",
)


def _validate_module_inputs(inputs: Any) -> None:
    if inputs is not None and not isinstance(inputs, torch.Tensor):
        raise TypeError("fq.Module inputs must be a torch.Tensor or None")


def _validate_module_parameters(parameters: Any, *, allow_none: bool = True) -> None:
    if parameters is None:
        if allow_none:
            return
        raise TypeError(
            "fq.Module parameters must be a torch.Tensor or a mapping of tensors"
        )
    if isinstance(parameters, (Mapping, torch.nn.ParameterDict)):
        for name, tensor in parameters.items():
            if not isinstance(name, str):
                raise TypeError("fq.Module parameter mapping keys must be strings")
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    "fq.Module parameter mapping values must be torch.Tensor instances"
                )
        return
    if not isinstance(parameters, torch.Tensor):
        raise TypeError(
            "fq.Module parameters must be a torch.Tensor, a mapping of tensors, or None"
        )


def _validate_module_call_arguments(inputs: Any, parameters: Any) -> None:
    _validate_module_inputs(inputs)
    _validate_module_parameters(parameters)


def _builder_tensor_inputs(
    parameters: Any, inputs: torch.Tensor | None
) -> tuple[tuple[torch.Tensor, ...], tuple[str, ...], bool]:
    _validate_module_call_arguments(inputs, parameters)
    if isinstance(parameters, (Mapping, torch.nn.ParameterDict)):
        names = tuple(parameters)
        tensors = tuple(parameters[name] for name in names)
    else:
        names = ()
        tensors = (parameters,)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("compiled circuit builder parameters must be tensors")
    return (
        tensors + (() if inputs is None else (inputs,)),
        names,
        inputs is not None,
    )


def _refuse_non_finite_bound_parameters(circuit: Circuit) -> None:
    """Apply the canonical angle domain to the values this call just bound.

    A compiled builder is traced rather than executed, so its gates are
    constructed from tracers and :func:`flagquantum.core.ir._normalize_angle`
    defers the magnitude check: a tracer has no value yet. The values arrive
    here, and without this the program completes with ``tensor([nan])`` while
    the same circuit built directly refuses with ``IRValidationError``.

    The type and dtype rules are static, so they already ran at trace time and
    only the magnitude was deferred. This therefore asks one question -- is
    each bound value finite -- in the cheapest form the value allows: a
    scalar becomes a Python float, a batched angle asks its own tensor.
    Grouping every value into one tensor first was measured slower than
    either, because the grouping costs more than the check.

    Anything that is not a real tensor goes through the canonical rule
    unchanged, and every refusal is raised by that rule, so the domain and
    the error contract stay Core's rather than becoming a second finite check
    per simulator.
    """

    for instruction in circuit._instructions:
        for parameter, value in instruction.params.items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                detached = value.detach()
                finite = (
                    isfinite(float(detached))
                    if detached.numel() == 1
                    else bool(detached.isfinite().all())
                )
                if finite:
                    continue
            from flagquantum.core.ir.circuit import _normalize_angle

            _normalize_angle(value, opcode=instruction.name, parameter=parameter)


def _refuse_non_finite_dynamic_values(
    values: tuple[torch.Tensor, ...], circuit: Circuit
) -> None:
    """Check the values just computed by the reusable builder program.

    This is the hot path after the full circuit has been checked once for a
    compilation generation.  It asks the same finite question without walking
    every ``SlotParameterMapping`` again.  An unexpected non-tensor or
    non-floating value falls back to the full boundary so the canonical
    ``_normalize_angle`` error contract remains the only error source.
    """

    for value in values:
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if value.numel() == 1:
                if isfinite(value.item()):
                    continue
            elif bool(value.isfinite().all()):
                continue
        _refuse_non_finite_bound_parameters(circuit)
        return


def _remember_local_ir(
    owner: Module,
    circuit: Circuit,
    parameters: torch.Tensor | Mapping[str, torch.Tensor],
    inputs: torch.Tensor | None,
) -> None:
    """Freeze consumed values without eagerly serializing unused diagnostics."""
    ir = ensure_circuit_ir(circuit)
    program = owner._builder_program
    if (
        program is not None
        and circuit is owner._builder_bound_circuit
        and not owner.policy.correctness_debug
    ):
        generation, safe, budget = owner._local_snapshot_eligibility
        if generation != owner._builder_compile_count:
            safe = can_defer_ir_snapshot(program, ir)
            budget = ir_snapshot_input_budget(ir) if safe else 0
            owner._local_snapshot_eligibility = (
                owner._builder_compile_count,
                safe,
                budget,
            )
        tensors = getattr(owner, "_last_builder_tensor_inputs", None)
        if tensors is None:
            tensors, _, _ = _builder_tensor_inputs(parameters, inputs)
        if safe and sum(t.numel() * t.element_size() for t in tensors) <= budget:
            owner._checkpoint_source = owner._captured_builder
            owner._last_ir_snapshot = None
            owner._last_ir_factory = deferred_ir_snapshot(
                program, ir, tensors, len(owner._builder_slots)
            )
            return
    owner._last_ir = detached_ir_snapshot(ir)


def _install_captured_bindings(
    circuit: Circuit,
    template: CircuitIR,
    slots: tuple[tuple[int, str], ...],
    bindings: BuilderBindings,
) -> None:
    """Install canonical template slots at the existing Runtime binding boundary."""
    circuit._parameter_bindings = bindings
    positions = {slot: index for index, slot in enumerate(slots)}
    bound_count = 0
    for index, instruction in enumerate(template.instructions):
        parameter_slots = {
            key: positions[index, key]
            for key in instruction.params
            if (index, key) in positions
        }
        constants = {
            key: value
            for key, value in instruction.params.items()
            if key not in parameter_slots
        }
        names = getattr(get_operator_schema(instruction.name), "parameters", ())
        circuit._instructions.append(
            CompiledInstruction(
                name=instruction.name,
                wires=instruction.wires,
                params=SlotParameterMapping(constants, parameter_slots, bindings),
                matrix=instruction.matrix,
                metadata=instruction.metadata,
                parameter_slots=tuple(parameter_slots.get(name, -1) for name in names),
                parameter_constants=tuple(constants.get(name) for name in names),
            )
        )
        bound_count += len(parameter_slots)
    if bound_count != len(slots):
        raise ExecutionError("compiled builder parameter slot table is inconsistent")


def _tensor_constant_key(owner: Module, value: torch.Tensor) -> tuple[int, int, bool]:
    """Track static Tensor changes without treating them as dynamic inputs."""
    if not value.is_inference():
        return id(value), value._version, value.requires_grad
    key = id(value)
    previous = owner._jax_constant_snapshots.get(key)
    if previous is None or (
        previous[0].shape != value.shape
        or previous[0].dtype != value.dtype
        or previous[0].device != value.device
        or not torch.equal(previous[0], value)
    ):
        with torch.inference_mode(False), torch.no_grad():
            frozen = value.detach().clone()
        owner._jax_constant_snapshots[key] = (
            frozen,
            0 if previous is None else previous[1] + 1,
        )
    return key, owner._jax_constant_snapshots[key][1], value.requires_grad


def _bind_current_builder(
    owner: Module, tensor_inputs: tuple[torch.Tensor, ...]
) -> Circuit:
    """Bind and validate current values after the caller authenticated reuse."""
    assert owner._builder_program is not None
    assert owner._builder_bound_circuit is not None
    program = owner._builder_program
    dynamic_values = (
        program.forward(*tensor_inputs)
        if isinstance(program, torch.fx.GraphModule)
        else program(*tensor_inputs)
    )
    if isinstance(dynamic_values, torch.Tensor):
        dynamic_values = (dynamic_values,)
    else:
        dynamic_values = tuple(dynamic_values)
    if len(dynamic_values) != len(owner._builder_slots):
        raise ExecutionError("compiled builder parameter slot count changed")
    owner._builder_bindings.bind(dynamic_values)
    owner._last_builder_tensor_inputs = tensor_inputs
    if not owner.policy.correctness_debug:
        # Debug owns its documented NonFiniteTrainingError after execution.
        if owner._builder_validation_generation != owner._builder_compile_count:
            _refuse_non_finite_bound_parameters(owner._builder_bound_circuit)
            owner._builder_validation_generation = owner._builder_compile_count
        else:
            _refuse_non_finite_dynamic_values(
                dynamic_values, owner._builder_bound_circuit
            )
    owner._builder_bound_circuit._invalidate_execution_cache(instructions_changed=False)
    return owner._builder_bound_circuit


def _parameter_checkpoint_signature(owner: Module, *, prepare: bool) -> str | None:
    from ..circuit import Circuit

    description: dict[str, Any]
    if type(owner.circuit_builder) is Circuit:
        source = owner.circuit_builder
        ir = source.to_ir()

        def contains_tensor(value: Any) -> bool:
            if isinstance(value, torch.Tensor):
                return True
            if isinstance(value, Mapping):
                return any(contains_tensor(item) for item in value.values())
            if isinstance(value, (tuple, list)):
                return any(contains_tensor(item) for item in value)
            return False

        if (
            not source.parameter_names
            or source.circuit_param.get("inputs") is not None
            or any(
                contains_tensor((item.params, item.matrix, item.metadata))
                for item in ir.instructions
            )
            or contains_tensor(ir.metadata)
        ):
            return None
        if not prepare and (
            not isinstance(owner._checkpoint_source, CircuitIR)
            or owner._checkpoint_source.to_dict() != ir.to_dict()
        ):
            raise ValueError("symbolic checkpoint template changed since execution")
        description = {
            "kind": "symbolic_circuit",
            "encoding": 1,
            "ir": ir.to_dict(),
        }
    else:
        if not prepare and owner._checkpoint_source is not owner._captured_builder:
            raise ValueError("checkpoint capture has not consumed the current program")
        digest = owner._checkpoint_signature(prepare=prepare)
        if (
            not prepare
            and owner._captured_builder is not None
            and digest != owner._captured_checkpoint_digest
        ):
            raise ValueError("captured checkpoint program changed since capture")
        if digest is None:
            return None
        description = {"kind": "captured_builder", "encoding": 2, "digest": digest}
    encoded = json.dumps(
        description, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
