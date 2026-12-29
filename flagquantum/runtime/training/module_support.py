"""Runtime-local support methods for the PyTorch-native Module.

The methods are kept in a mixin so the public Module file stays within the
repository's module-size boundary.  They cover value-independent topology
accounting used by existing program caches and the opt-in auto-backend
selection state.  The mixin owns no public API and no parameters.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast

import torch

from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir
from flagquantum.errors import (
    CapabilityError,
    ExecutionError,
    FlagQuantumError,
    ValidationError,
)

from ...circuit import Circuit
from .._env import env_int
from ..builder_compilation import BuilderBindings, _builder_tensor_inputs
from ..results import ExecutionResult
from .selection import (
    AutoBackendSelection,
    ModuleAutoBackendRequest,
    select_auto_backend,
)

CircuitBuilder = Callable[..., Circuit | CircuitIR]


def _jax_backend_available(device_type: str) -> bool:
    from flagquantum.runtime.executors.jax.runtime_environment import (
        jax_backend_available,
    )

    return jax_backend_available(device_type)


def _triton_backend_available(device_type: str) -> bool:
    if device_type != "cuda":
        return False
    try:
        from flagquantum.compute.local import get_platform_runtime

        return (
            importlib.util.find_spec("triton") is not None
            and get_platform_runtime("cuda").is_available()
        )
    except Exception:
        return False


class _ModuleRuntimeSupport:
    _compiled_topology_signature: str | None
    _auto_route_signature: tuple[Any, ...] | None
    _auto_route_selection: AutoBackendSelection | None
    _auto_call_count: int
    _auto_expected_calls: int | None
    _auto_method_signature: tuple[Any, ...] | None
    _auto_method_selection: Any | None
    _last_builder_tensor_inputs: tuple[torch.Tensor, ...] | None

    def _require_policy_precision(self: Any, policy: Any, complex_dtype: str) -> None:
        requested = policy.options.precision
        if requested is not None and requested != complex_dtype:
            from ..checkpointing import PrecisionPolicyError

            raise PrecisionPolicyError(
                "runtime policy precision conflicts with Module precision: "
                f"{requested!r} != {complex_dtype!r}"
            )

    def _reject_functorch_backend(self: Any, backend: str) -> None:
        if torch._C._are_functorch_transforms_active():
            raise CapabilityError(
                f"torch.func transforms cannot run the {backend} backend through "
                "functorch-wrapped tensors; use fq.jvp(program, parameters, "
                "tangents) or torch.autograd.forward_ad.dual_level()"
            )

    def __getstate__(self: Any) -> dict[str, Any]:
        state = cast(dict[str, Any], super().__getstate__())
        state.update(
            {
                "_last_ir_snapshot": None,
                "_last_ir_factory": None,
                "_checkpoint_source": None,
                "_compiled_topology_signature": None,
                "_compile_count": 0,
                "_program_cache_hits": 0,
                "_builder_program": None,
                "_builder_program_signature": None,
                "_captured_builder": None,
                "_builder_bound_circuit": None,
                "_builder_bindings": BuilderBindings(),
                "_builder_slots": (),
                "_builder_compile_count": 0,
                "_builder_validation_generation": -1,
                "_builder_cache_hits": 0,
                "_training_program": None,
                "_local_snapshot_eligibility": (-1, False, 0),
                "_jax_kernel": None,
                "_jax_kernel_build_count": 0,
                "_jax_kernel_signature": None,
                "_jax_ir_template": None,
                "_builder_lowering": "torch_fx_bindings",
                "_builder_lowering_reason": "",
                "_jax_constant_snapshots": {},
                "_jax_snapshot_replay_safe": False,
                "_jax_snapshot_budget": 512,
                "_auto_route_signature": None,
                "_auto_route_selection": None,
                "_auto_call_count": 0,
                "_auto_expected_calls": None,
                "_auto_method_signature": None,
                "_auto_method_selection": None,
            }
        )
        return state

    def _reset_auto_selection(self: Any) -> None:
        self._auto_route_signature = None
        self._auto_route_selection = None
        self._auto_call_count = 0
        self._auto_method_signature = None
        self._auto_method_selection = None

    def _execute_spin(
        self: Any, inputs: torch.Tensor | None, parameters: Any
    ) -> ExecutionResult:
        """Rebuild the differentiable product-space circuit for every training step."""
        from ...core.measurement import expectation

        if self.policy.observable != "hamiltonian" or not callable(
            self.circuit_builder
        ):
            raise ValidationError(
                "Local spin training needs a builder and observable='hamiltonian'"
            )
        selected = self._owned_parameters() if parameters is None else parameters
        self._require_policy_device(selected, inputs)
        circuit = self._invoke_circuit_builder(selected, inputs)
        if not isinstance(circuit, Circuit) or circuit.is_qubit:
            raise ValidationError("Spin training requires a mixed-dimensional Circuit")
        self._require_program_precision(circuit)
        return circuit.run(
            options=self.policy.options, outputs=expectation(self.hamiltonian)
        )

    def _require_policy_device(
        self: Any,
        parameters: torch.Tensor | Mapping[str, torch.Tensor],
        inputs: torch.Tensor | None,
    ) -> None:
        requested = self.policy.options.device
        if requested is None or requested == "auto":
            return
        values = (
            tuple(parameters.values())
            if isinstance(parameters, Mapping)
            else (parameters,)
        )
        if inputs is not None:
            values += (inputs,)
        requested_type, _, requested_index = str(requested).partition(":")
        for tensor in values:
            if not isinstance(tensor, torch.Tensor):
                continue
            actual = tensor.device
            if actual.type != requested_type or (
                requested_index
                and actual.index is not None
                and str(actual.index) != requested_index
            ):
                raise CapabilityError(
                    f"fq.Module device {requested!r} does not match tensor device "
                    f"{str(actual)!r}; move the module and inputs explicitly with "
                    "Module.to(...) instead"
                )

    @contextmanager
    def _auto_selection_horizon(self: Any, expected_calls: int) -> Any:
        """Hold one expected-call horizon for a whole training invocation."""

        previous = self._auto_expected_calls
        self._auto_expected_calls = expected_calls
        self._auto_route_signature = None
        self._auto_route_selection = None
        self._auto_call_count = 0
        try:
            yield
        finally:
            self._auto_expected_calls = previous
            self._auto_route_signature = None
            self._auto_route_selection = None
            self._auto_call_count = 0

    @staticmethod
    def _builder_accepts_inputs(builder: CircuitBuilder) -> bool:
        return (
            sum(
                parameter.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
                for parameter in inspect.signature(builder).parameters.values()
            )
            >= 2
        )

    def _observe_topology(self: Any, ir: CircuitIR) -> dict[str, Any]:
        """Track a value-independent circuit topology for backend program caches."""

        structure = (
            ir.n_wires,
            tuple(
                (
                    instruction.name,
                    instruction.wires,
                    tuple(sorted(instruction.params)),
                    instruction.matrix is not None,
                    tuple(getattr(instruction.matrix, "shape", ())),
                    bool(instruction.metadata.get("is_channel")),
                )
                for instruction in ir.instructions
            ),
            self.policy.method,
            self.policy.observable,
            self.policy.observable_qubits,
        )
        signature = hashlib.sha256(repr(structure).encode("utf-8")).hexdigest()
        if signature == self._compiled_topology_signature:
            self._program_cache_hits += 1
        else:
            self._compiled_topology_signature = signature
            self._compile_count += 1
        return {
            "compiled": True,
            "topology_hash": signature,
            "compile_count": self._compile_count,
            "program_cache_hits": self._program_cache_hits,
            "builder_compiled": self._builder_program is not None,
            "builder_compile_count": self._builder_compile_count,
            "builder_cache_hits": self._builder_cache_hits,
            "builder_lowering": self._builder_lowering,
            "builder_lowering_reason": self._builder_lowering_reason,
            "jax_kernel_build_count": self._jax_kernel_build_count,
            "static_program_reused": self._builder_bound_circuit is not None,
        }

    def _auto_derivative_demand(
        self: Any,
        inputs: torch.Tensor | None,
        parameters: torch.Tensor | Mapping[str, torch.Tensor],
    ) -> str:
        if not torch.is_grad_enabled():
            return "inference" if torch.is_inference_mode_enabled() else "no_grad"
        if isinstance(parameters, Mapping):
            values = tuple(parameters.values())
        else:
            values = (parameters,)
        parameter_requires_grad = any(
            isinstance(value, torch.Tensor) and value.requires_grad for value in values
        )
        input_requires_grad = inputs is not None and inputs.requires_grad
        if parameter_requires_grad and input_requires_grad:
            return "both"
        if parameter_requires_grad:
            return "parameters"
        if input_requires_grad:
            return "inputs"
        return "no_grad"

    def _auto_backend_request(
        self: Any,
        circuit: Circuit | CircuitIR,
        ir: CircuitIR,
        inputs: torch.Tensor | None,
        parameters: torch.Tensor | Mapping[str, torch.Tensor],
    ) -> ModuleAutoBackendRequest:
        from flagquantum.runtime.planner import analyze

        analysis = analyze(ir)
        tensors, _, _ = _builder_tensor_inputs(parameters, inputs)
        captured = self._captured_builder
        constants = () if captured is None else captured.tensor_constants
        coefficients: tuple[Any, ...] = ()
        if self.hamiltonian is not None and self.policy.observable == "hamiltonian":
            coefficients = tuple(term.coefficient for term in self.hamiltonian.terms)
        trainable_constants = any(
            isinstance(value, torch.Tensor) and value.requires_grad
            for value in (*constants, *coefficients)
        )
        if isinstance(circuit, Circuit):
            batch_size = int(circuit.bsz)
        else:
            batch_size = int(ir.metadata.get("batch_size", 1) or 1)
        distributed = self._parallel_plan is not None
        if not distributed and torch.distributed.is_available():
            distributed = torch.distributed.is_initialized()
        distributed = distributed or env_int("WORLD_SIZE", 1) > 1
        device_types = {tensor.device.type for tensor in tensors}
        device_type = next(iter(device_types)) if len(device_types) == 1 else "mixed"
        jax_available = _jax_backend_available(device_type)
        triton_available = _triton_backend_available(device_type)
        return ModuleAutoBackendRequest(
            demand=self._auto_derivative_demand(inputs, parameters),
            expected_calls=(
                self._auto_expected_calls
                if self._auto_expected_calls is not None
                else self._auto_call_count + 1
            ),
            method=self.policy.method,
            observable=self.policy.observable,
            observable_qubits=tuple(self.policy.observable_qubits),
            n_qubits=analysis.n_wires,
            n_instructions=analysis.n_instructions,
            depth=analysis.depth,
            two_qubit_gates=analysis.two_qubit_gates,
            precision=self.precision.complex_dtype,
            batch_size=batch_size,
            jax_available=jax_available,
            cpu_only=all(tensor.device.type == "cpu" for tensor in tensors),
            named_parameters=self.named_parameter_groups is not None,
            trainable_constants=trainable_constants,
            correctness_debug=bool(self.policy.correctness_debug),
            distributed=distributed,
            callable_builder=callable(self.circuit_builder),
            has_captured_builder=captured is not None,
            device_type=device_type,
            triton_available=triton_available,
        )

    def _select_auto_backend(
        self: Any,
        circuit: Circuit | CircuitIR,
        ir: CircuitIR,
        inputs: torch.Tensor | None,
        parameters: torch.Tensor | Mapping[str, torch.Tensor],
    ) -> AutoBackendSelection:
        """Return the cached auto-backend decision for this request.

        The cached decision is keyed by value-independent data.  Only a
        signature change or the evidence break-even threshold causes another
        lookup; parameter values and the remaining step count do not.
        """

        horizon = self._auto_expected_calls
        signature = (
            self._builder_program_signature,
            self._auto_derivative_demand(inputs, parameters),
            horizon,
            self.policy.method,
            self.policy.observable,
            tuple(self.policy.observable_qubits),
        )
        if signature != self._auto_route_signature:
            self._auto_route_signature = signature
            self._auto_route_selection = None
            self._auto_call_count = 0
        expected_calls = horizon if horizon is not None else self._auto_call_count + 1
        selection = self._auto_route_selection
        needs_lookup = selection is None or (
            horizon is None
            and selection.recheck_at is not None
            and expected_calls >= selection.recheck_at
        )
        if needs_lookup:
            request = self._auto_backend_request(circuit, ir, inputs, parameters)
            selection = select_auto_backend(request)
            self._auto_route_selection = selection
        self._auto_call_count += 1
        return cast(AutoBackendSelection, selection)

    @contextmanager
    def _auto_resolved_method(self: Any, method: str) -> Any:
        if self.policy.method != "auto":
            yield
            return
        original = self.policy
        self.policy = replace(
            original, options=replace(original.options, method=method)
        )
        try:
            yield
        finally:
            self.policy = original

    def _select_auto_method(
        self: Any,
        circuit: Circuit,
        ir: CircuitIR,
        inputs: torch.Tensor | None,
        parameters: torch.Tensor | Mapping[str, torch.Tensor],
    ) -> Any:
        """Choose a PyTorch representation via the shared cost planner."""

        demand = self._auto_derivative_demand(inputs, parameters)
        signature = (self._builder_program_signature, demand)
        if (
            signature == self._auto_method_signature
            and self._auto_method_selection is not None
        ):
            return self._auto_method_selection

        from flagquantum.runtime.distributed.backend_policy import (
            resolve_distributed_backend_policy,
        )
        from flagquantum.runtime.planner.backend_selection import (
            select_backend_by_cost,
        )

        if self.policy.observable == "hamiltonian" and self.hamiltonian is not None:
            target_count = self.hamiltonian.n_terms
        elif self.policy.observable == "z_sum":
            target_count = 1
        else:
            target_count = len(self.policy.observable_qubits) or 1
        selection = select_backend_by_cost(
            ir,
            target="expectation",
            require_gradients=demand not in {"no_grad", "inference"},
            world_size=resolve_distributed_backend_policy().effective_world_size,
            bsz=int(circuit.bsz),
            complex_bytes=(16 if self.precision.complex_dtype == "complex128" else 8),
            memory_limit_bytes=self.policy.options.memory_limit_bytes,
            allow_approximate=bool(self.policy.options.allow_approximate),
            requested_backend="auto",
            target_count=target_count,
        )
        self._auto_method_signature = signature
        self._auto_method_selection = selection
        return selection

    def _execute_auto_method(
        self: Any,
        inputs: torch.Tensor | None,
        parameters: torch.Tensor | Mapping[str, torch.Tensor] | None,
    ) -> Any:
        selected_parameters = (
            self._owned_parameters() if parameters is None else parameters
        )
        try:
            circuit = self._build(inputs, selected_parameters)
            if not isinstance(circuit, Circuit):
                raise ValidationError(
                    "auto-method fq.Module execution requires a Circuit builder result"
                )
            ir = ensure_circuit_ir(circuit)
            method_selection = self._select_auto_method(
                circuit, ir, inputs, selected_parameters
            )
            with self._auto_resolved_method(method_selection.selected_backend):
                result = self._execute_impl(
                    inputs, selected_parameters, _program=circuit
                )
            return replace(
                result,
                runtime={
                    **result.runtime,
                    "method_selection": method_selection.summary(),
                },
                compatibility={
                    **result.compatibility,
                    "requested_method": "auto",
                    "selected_method": method_selection.selected_backend,
                },
            )
        finally:
            self._builder_bindings.clear()

    def _forward_auto_tensor(
        self: Any,
        inputs: torch.Tensor | None,
        parameters: torch.Tensor | Mapping[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Select and use the requested backend without building the circuit twice."""

        selected_parameters = (
            self._owned_parameters() if parameters is None else parameters
        )
        try:
            circuit = self._build(inputs, selected_parameters)
            if not isinstance(circuit, Circuit):
                raise ValidationError(
                    "auto fq.Module execution requires a Circuit builder result"
                )
            ir = ensure_circuit_ir(circuit)
            if self.policy.method == "auto":
                method_selection = self._select_auto_method(
                    circuit, ir, inputs, selected_parameters
                )
                method = method_selection.selected_backend
            else:
                method = self.policy.method
            with self._auto_resolved_method(method):
                selection = (
                    self._select_auto_backend(circuit, ir, inputs, selected_parameters)
                    if self.policy.backend == "auto"
                    else None
                )
                selected_backend = (
                    selection.selected_backend
                    if selection is not None
                    else self.policy.backend
                )
                if selected_backend == "torch":
                    selected_backend = "pytorch"
                if selected_backend == "jax" and not (
                    self.policy.allow_backend_fallback or self.policy.correctness_debug
                ):
                    return cast(
                        torch.Tensor,
                        self._forward_jax_tensor(
                            inputs, selected_parameters, _circuit=circuit
                        ),
                    )
                if selected_backend == "pytorch" and self.policy.method in {
                    "statevector",
                    "mps",
                    "tensor_network",
                }:
                    return cast(
                        torch.Tensor,
                        self._forward_local_tensor(
                            inputs, selected_parameters, _circuit=circuit
                        ),
                    )
                result = self._execute_impl(
                    inputs,
                    selected_parameters,
                    _program=circuit,
                    _auto_selection=selection,
                )
                return cast(torch.Tensor, result.require_value())
        finally:
            self._builder_bindings.clear()

    def _runtime_options(self: Any, parameters: torch.Tensor) -> Any:
        options = replace(
            self.policy.options,
            precision=self.precision.complex_dtype,
        )
        if options.device in (None, "auto"):
            options = replace(options, device=str(parameters.device))
        return options

    def _runtime_value(
        self: Any,
        circuit: Circuit | CircuitIR,
        options: Any,
    ) -> tuple[torch.Tensor, Any]:
        """Evaluate one Module observable through the unified Runtime."""
        from ..._api import run as run_program
        from ...core.measurement import expectation as expectation_request
        from ...core.operators.observable import Z

        qubits = self.policy.observable_qubits or (0,)
        if self.policy.observable == "hamiltonian":
            if self.hamiltonian is None:
                raise ValidationError("hamiltonian observable requires a Hamiltonian")
            result = run_program(circuit, options=options)
            return self.hamiltonian.expectation(result.statevector()), result
        requests = [expectation_request(Z(qubit)) for qubit in qubits]
        result = run_program(circuit, options=options, outputs=requests)
        expectations = list(result.expectations)
        if self.policy.observable == "z_sum":
            value: torch.Tensor = expectations[0]
            for expectation_value in expectations[1:]:
                value = value + expectation_value
        elif len(qubits) > 1:
            value = torch.stack(expectations, dim=-1)
        else:
            value = expectations[0]
        return value, result

    def _triton_value(
        self: Any,
        circuit: Circuit | CircuitIR,
        parameters: torch.Tensor | Mapping[str, torch.Tensor],
        inputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, Any]:
        """Execute a Triton Module call through the unified Runtime."""
        self._reject_functorch_backend("Triton")
        if isinstance(parameters, Mapping):
            raise CapabilityError(
                "Triton Module execution of named parameter groups requires an "
                "explicit flattening policy"
            )
        options = replace(self._runtime_options(parameters), backend="triton")
        return cast(tuple[torch.Tensor, Any], self._runtime_value(circuit, options))

    def _density_matrix_value(
        self: Any,
        circuit: Circuit | CircuitIR,
        parameters: torch.Tensor | Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, Any]:
        if self.policy.backend == "jax":
            self._reject_functorch_backend("JAX")
        if isinstance(parameters, Mapping):
            raise CapabilityError(
                "Density-matrix Module execution of named parameter groups "
                "requires an explicit flattening policy"
            )
        return cast(
            tuple[torch.Tensor, Any],
            self._runtime_value(circuit, self._runtime_options(parameters)),
        )

    def _runtime_module_result(
        self: Any,
        inputs: torch.Tensor | None,
        ir: CircuitIR,
        selected_parameters: torch.Tensor | Mapping[str, torch.Tensor],
        program_runtime: Mapping[str, Any],
        *,
        value: torch.Tensor,
        run_result: Any,
        backend: str,
        executor: str,
    ) -> Any:
        from ..results.adapters import _module_execution_result

        runtime = {
            **program_runtime,
            **run_result.runtime,
            "executor": run_result.runtime.get("executor", executor),
            "backend": backend,
            "mode": self.policy.method,
            "distribution_semantics": "single_device_fast_path",
            "world_size": 1,
            "local_world_size": 1,
            "node_count": 1,
            "builder_lowering": "torch_fx_bindings",
            "builder_lowering_reason": "",
        }
        if self.policy.backend == "auto":
            selection = getattr(self, "_auto_route_selection", None)
            if selection is not None:
                runtime = {**runtime, "execution_selection": selection.summary()}
        result = _module_execution_result(
            self,
            ir,
            value=value,
            state=None,
            inputs=inputs,
            parameters=selected_parameters,
            qubits=self.policy.observable_qubits or (0,),
            runtime=runtime,
            compatibility={
                "fallback_used": False,
                "requested_backend": self.policy.backend,
                "selected_backend": backend,
            },
        )
        if self.policy.correctness_debug:
            from ..checkpointing import assert_finite_training

            assert_finite_training(self, value=result.value, include_gradients=False)
        return result

    def _execute_triton(
        self: Any,
        inputs: torch.Tensor | None,
        circuit: Circuit | CircuitIR,
        ir: CircuitIR,
        selected_parameters: torch.Tensor | Mapping[str, torch.Tensor],
        program_runtime: Mapping[str, Any],
    ) -> Any:
        """Return the Module result for one successful Triton Runtime call."""
        try:
            value, run_result = self._triton_value(circuit, selected_parameters, inputs)
        except FlagQuantumError as error:
            if not self.policy.allow_backend_fallback:
                raise
            return self._fallback_triton_module(
                inputs, circuit, selected_parameters, error
            )
        except Exception as error:
            if not self.policy.allow_backend_fallback:
                raise ExecutionError("Triton module execution failed") from error
            return self._fallback_triton_module(
                inputs, circuit, selected_parameters, error
            )
        return self._runtime_module_result(
            inputs,
            ir,
            selected_parameters,
            program_runtime,
            value=value,
            run_result=run_result,
            backend="triton",
            executor="triton_cuda_module_v1",
        )

    def _fallback_triton_module(
        self: Any,
        inputs: torch.Tensor | None,
        circuit: Circuit | CircuitIR,
        selected_parameters: torch.Tensor | Mapping[str, torch.Tensor],
        error: Exception,
    ) -> Any:
        original_policy = self.policy
        self.policy = replace(
            original_policy,
            options=replace(original_policy.options, backend="pytorch"),
        )
        try:
            result = self._execute_impl(inputs, selected_parameters, _program=circuit)
        finally:
            self.policy = original_policy
        return replace(
            result,
            compatibility={
                **result.compatibility,
                "fallback_used": True,
                "requested_backend": "triton",
                "selected_backend": "pytorch",
                "reason": f"triton_module_unavailable:{type(error).__name__}",
            },
        )

    def _execute_density_matrix(
        self: Any,
        inputs: torch.Tensor | None,
        circuit: Circuit | CircuitIR,
        ir: CircuitIR,
        selected_parameters: torch.Tensor | Mapping[str, torch.Tensor],
        program_runtime: Mapping[str, Any],
    ) -> Any:
        """Return the Module result for one density-matrix Runtime call."""
        try:
            value, run_result = self._density_matrix_value(circuit, selected_parameters)
        except FlagQuantumError:
            raise
        except Exception as error:
            raise ExecutionError("density-matrix module execution failed") from error
        backend = run_result.runtime.get("backend", "pytorch")
        return self._runtime_module_result(
            inputs,
            ir,
            selected_parameters,
            program_runtime,
            value=value,
            run_result=run_result,
            backend=backend,
            executor="pytorch_density_matrix_module_v1",
        )
