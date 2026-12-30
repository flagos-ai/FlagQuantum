"""Implementation of workflows composed by the stable root facade."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast, overload

from torch import Tensor

if TYPE_CHECKING:
    from torch import Generator

    from flagquantum.core.ir.circuit import CircuitIR
    from flagquantum.core.measurement import OutputRequest
    from flagquantum.core.noise import NoiseModel
    from flagquantum.core.operators.observable import Observable
    from flagquantum.runtime.evolution import LindbladPlan
    from flagquantum.runtime.results import ExecutionResult

    from .circuit import Circuit
    from .core.dynamics import DQME, Lindblad, OpenQuantumSystem
    from .core.ising import IsingBraidProgram
    from .gradients import GradientResult
    from .runtime.evolution.dqme import DQMEPlan, DQMEResult
    from .runtime.execution_plan import ExecutionPlan
    from .runtime.options import ExecutionOptions
    from .simulation.dynamics.dqme.checkpoint import HierarchyState
    from .synth import Program as SynthesisProgram


def _projected_view(ir: CircuitIR) -> str | None:
    from .core.ir.circuit import (
        _is_projected_feedback_view,
        _is_projected_sampling_view,
        _is_projected_unitary_view,
    )

    detected = [
        view
        for view, flagged in (
            ("feedback", _is_projected_feedback_view(ir)),
            ("sampling", _is_projected_sampling_view(ir)),
            ("unitary", _is_projected_unitary_view(ir)),
        )
        if flagged
    ]
    if len(detected) > 1:
        from .errors import CapabilityError

        raise CapabilityError(
            "compiled circuit has conflicting projected target evidence"
        )
    return detected[0] if detected else None


def _require_qualified_projected_target(
    *,
    view: str,
    compiler: str | None,
    target: str | Mapping[str, Any] | None,
) -> tuple[Any, Any]:
    from .errors import CapabilityError

    if compiler not in (None, "flagquantum"):
        raise CapabilityError(
            f"compiled {view} circuit requires the native FlagQuantum compiler"
        )
    if not isinstance(target, str):
        raise CapabilityError(f"compiled {view} circuit requires its qualified target")

    module_name = (
        "flagquantum.runtime.dynamic.projected_execution"
        if view == "feedback"
        else "flagquantum.runtime.projected_static_execution"
    )
    projected = sys.modules.get(module_name)
    if projected is None:
        raise CapabilityError(f"compiled {view} circuit requires its qualified target")
    qualified = (
        projected._resolve_qualified_projected_target(target)
        if view == "feedback"
        else projected._resolve_qualified_projected_static_target(target)
    )
    if qualified is None:
        raise CapabilityError(f"compiled {view} circuit requires its qualified target")
    return projected, qualified


def compile(
    program: Any,
    *,
    compiler: str | None = None,
    target: str | Mapping[str, Any] | None = None,
    target_qubits: Sequence[int] | None = None,
) -> Any:
    """Compile a circuit with FlagQuantum or one named installed compiler.

    For an offline FlagQuantum target, supply a mapping with a ``coupling_map``
    and ``basis_gates``. A ``LinkErrorRates`` coupling map supplies calibrated
    errors for native layout scoring. Optional ``target_qubits`` fixes the
    routing layout. The returned circuit restores the original logical qubit
    order. If supplying an initial state, initialize any additional physical
    qubits to zero.

    Examples:
        >>> import flagquantum as fq
        >>> fq.compile(fq.Circuit(2).h(0).cx(0, 1)).n_wires
        2
    """

    circuit_ir = import_module(".core.ir.circuit", __package__)
    ir = circuit_ir.ensure_circuit_ir(program)
    view = _projected_view(ir)
    if view is not None:
        projected, qualified = _require_qualified_projected_target(
            view=view, compiler=compiler, target=target
        )
        if view == "feedback":
            if getattr(program, "_inputs", None) is not None:
                raise ValueError(
                    "dynamic hardware deployment requires the default |0...0> initial state"
                )
            return projected._compile_projected_dynamic(ir, qualified, target_qubits)
        return projected._compile_projected_static(ir, qualified, target_qubits)

    if compiler is None or compiler == "flagquantum":
        dynamic = sys.modules.get("flagquantum.runtime.dynamic.projected_execution")
        if dynamic is not None and isinstance(target, str):
            prepared = dynamic._resolve_qualified_projected_target(target)
            if prepared is not None:
                from .core.classical.control import is_classical_control_instruction

                if any(
                    instruction.metadata
                    and is_classical_control_instruction(instruction)
                    for instruction in ir.instructions
                ):
                    if getattr(program, "_inputs", None) is not None:
                        raise ValueError(
                            "dynamic hardware deployment requires the default |0...0> initial state"
                        )
                    return dynamic._compile_projected_dynamic(
                        ir, prepared, target_qubits
                    )
        projected = sys.modules.get("flagquantum.runtime.projected_static_execution")
        qualified = (
            None
            if projected is None
            else projected._resolve_qualified_projected_static_target(target)
        )
        if projected is not None and qualified is not None:
            return projected._compile_projected_static(ir, qualified, target_qubits)
        if (
            isinstance(target, Mapping)
            and {"coupling_map", "basis_gates"} <= target.keys()
        ):
            from .compiler._native_target import compile_native_target

            return compile_native_target(ir, target, target_qubits)
        if target is not None or target_qubits is not None:
            raise ValueError(
                "fq.compile target selection requires a named external compiler; "
                "use flagquantum.compiler.compile for manual topology compilation"
            )
        return import_module(".compiler", __package__).compile(ir)
    if not isinstance(compiler, str) or not compiler.strip():
        raise TypeError("compiler must be a non-empty installed compiler name")

    resolved_target: dict[str, Any] | None
    if isinstance(target, str):
        provider_name, separator, backend = target.partition(":")
        if separator != ":" or not provider_name or not backend:
            raise ValueError("target must use the form 'provider:backend'")
        if provider_name.lower() != "quafu":
            raise ValueError(f"unsupported compiler target provider {provider_name!r}")
        provider = import_module(".compute.remote", __package__).QuafuProvider()
        resolved_target = {
            "provider": "quafu",
            "backend": backend,
            "chip_info": provider._qsteed_chip_info(backend),
        }
        if target_qubits is not None:
            resolved_target["target_qubits"] = target_qubits
    elif target is None:
        if target_qubits is not None:
            raise ValueError("target_qubits requires a compiler target")
        resolved_target = None
    elif isinstance(target, Mapping):
        resolved_target = dict(target)
        if target_qubits is not None:
            if "target_qubits" in resolved_target:
                raise ValueError("target_qubits was specified twice")
            resolved_target["target_qubits"] = target_qubits
    else:
        raise TypeError("target must be 'provider:backend', a mapping, or None")

    extensions = import_module(".ecosystem.extensions", __package__)
    return extensions.compile_with_extension(
        ir,
        extension=compiler.strip(),
        target=resolved_target,
    )


@overload
def run(
    program_or_plan: OpenQuantumSystem,
    *,
    solver: DQME | Lindblad,
    initial_state: Tensor | str | tuple[int, ...] | Mapping[Any, Any] | HierarchyState,
    times: Any,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    options: ExecutionOptions | None = None,
    noise_model: NoiseModel | None = None,
) -> DQMEResult: ...


@overload
def run(program_or_plan: DQMEPlan) -> DQMEResult: ...


@overload
def run(
    program_or_plan: (
        Circuit
        | CircuitIR
        | ExecutionPlan
        | IsingBraidProgram
        | LindbladPlan
        | SynthesisProgram
    ),
    *,
    options: ExecutionOptions | None = None,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    noise_model: NoiseModel | None = None,
    compiler: str | None = None,
    target: str | None = None,
    target_qubits: Sequence[int] | None = None,
    shots: int | None = None,
    name: str | None = None,
    initial_state: Tensor | None = None,
    inputs: Mapping[str, float | Tensor] | None = None,
) -> ExecutionResult: ...


def run(
    program_or_plan: (
        Circuit
        | CircuitIR
        | ExecutionPlan
        | IsingBraidProgram
        | LindbladPlan
        | SynthesisProgram
        | DQMEPlan
        | OpenQuantumSystem
    ),
    *,
    options: ExecutionOptions | None = None,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    noise_model: NoiseModel | None = None,
    compiler: str | None = None,
    target: str | None = None,
    target_qubits: Sequence[int] | None = None,
    shots: int | None = None,
    name: str | None = None,
    initial_state: (
        Tensor | str | tuple[int, ...] | Mapping[Any, Any] | HierarchyState | None
    ) = None,
    inputs: Mapping[str, float | Tensor] | None = None,
    solver: DQME | Lindblad | None = None,
    times: Any = None,
) -> ExecutionResult | DQMEResult:
    """Execute locally, or compile and execute on one named remote target.

    For an OpenQuantumSystem, supply a DQME or Lindblad solver, initial_state and times.
    This plans and executes once. Inspect the bound plan on the result.
    Pass a DQMEPlan with no overrides to return a DQMEResult. Its initial
    state and time grid are already bound by plan.

    Args:
        solver: Dynamics configuration for an OpenQuantumSystem.
        times: Output grid for an OpenQuantumSystem.
        initial_state: A bit string or state tensor for an OpenQuantumSystem.
            Per-execution normalized CPU statevector for an ordinary
            static Circuit or an input-compatible ExecutionPlan. Shape and
            precision must match the program. Plans retain the requirement,
            not the input amplitudes; supply an input again on replay.
        inputs: Named real scalar angles declared with ``fq.Parameter``. This
            CPU statevector route preserves PyTorch gradients. Supply all names
            on every execution; external initial states cannot be combined yet.

    Examples:
        >>> import flagquantum as fq
        >>> circuit = fq.Circuit(2).h(0).cx(0, 1)
        >>> fq.run(circuit, outputs=fq.probabilities()).probabilities.shape
        torch.Size([1, 4])

        Run a dynamic circuit through the same stable entry point:

        >>> dynamic = fq.Circuit(2).h(0).measure(0, classical_bit=0)
        >>> _ = dynamic.conditional("x", 1, classical_bit=0)
        >>> fq.run(dynamic, shots=8).samples.shape
        torch.Size([8, 2])

        Reuse an external-input plan with a fresh state:

        >>> import torch
        >>> initial = torch.tensor([0, 1], dtype=torch.complex64)
        >>> circuit = fq.Circuit(1, dtype=torch.complex64).x(0)
        >>> result = fq.run(circuit, initial_state=initial)
        >>> fq.run(result.plan, initial_state=initial).statevector().shape
        torch.Size([1, 2])

        Bind fresh angles without replanning the accepted symbolic plan:

        >>> program = fq.Circuit(1).ry(0, fq.Parameter("theta"))
        >>> first = fq.run(program, inputs={"theta": 0.4})
        >>> fq.run(first.plan, inputs={"theta": 0.8}).statevector().shape
        torch.Size([1, 2])
    """

    # A prepared hierarchy already owns its physical initial state and grid.
    dqme = sys.modules.get("flagquantum.runtime.evolution.dqme")
    if dqme is not None and isinstance(program_or_plan, dqme.DQMEPlan):
        if any(
            value is not None
            for value in (
                options,
                outputs,
                noise_model,
                compiler,
                target,
                target_qubits,
                shots,
                name,
                initial_state,
                inputs,
                solver,
                times,
            )
        ):
            raise TypeError("a DQMEPlan does not accept execution overrides")
        return cast("DQMEResult", dqme.run(program_or_plan))

    # A system instance implies that its Core module is already loaded.
    dynamics_model = sys.modules.get("flagquantum.core.dynamics")
    if dynamics_model is not None and isinstance(
        program_or_plan, dynamics_model.OpenQuantumSystem
    ):
        if not isinstance(solver, (dynamics_model.DQME, dynamics_model.Lindblad)):
            raise TypeError(
                "OpenQuantumSystem requires solver=fq.dynamics.DQME(max_tier=...) or fq.dynamics.Lindblad()"
            )
        for key, value in (
            ("compiler", compiler),
            ("target", target),
            ("target_qubits", target_qubits),
            ("shots", shots),
            ("name", name),
            ("inputs", inputs),
        ):
            if value is not None:
                raise TypeError(f"OpenQuantumSystem does not accept {key}")
        prepared = plan(
            program_or_plan,
            solver=solver,
            initial_state=initial_state,
            times=times,
            options=options,
            outputs=outputs,
            noise_model=noise_model,
        )
        return run(prepared)
    if solver is not None or times is not None:
        raise TypeError("solver and times in run require an OpenQuantumSystem")

    from .circuit import Circuit
    from .core.ir.mixed import MixedCircuitIR

    if isinstance(program_or_plan, Circuit) and outputs is not None:
        from .core._register_outputs import bind_outputs

        outputs = bind_outputs(program_or_plan, outputs)
    if isinstance(program_or_plan, MixedCircuitIR):
        program_or_plan = Circuit.from_ir(program_or_plan)
    if isinstance(program_or_plan, Circuit) and program_or_plan._qudit is not None:
        from .errors import CapabilityError
        from .runtime._qudit import run_qudit

        if any(
            value is not None
            for value in (
                compiler,
                target,
                target_qubits,
                name,
                inputs,
            )
        ):
            raise CapabilityError(
                "Qudit execution supports local state simulation and tensor gate parameters only"
            )
        mixed = program_or_plan._qudit
        if noise_model is not None:
            from .runtime._qudit_noise import attach_noise
            from .simulation.qudit import QuditCircuit

            mixed = QuditCircuit.from_ir(
                attach_noise(mixed.to_ir(program_or_plan._layout_specs()), noise_model)
            )
        if initial_state is not None and not isinstance(initial_state, Tensor):
            raise TypeError("Qudit initial_state must be a torch.Tensor")
        return run_qudit(
            mixed,
            options=options,
            outputs=outputs,
            shots=shots,
            initial_state=initial_state,
        )

    if options is not None:
        from .runtime.qudit_options import QuditOptions

        if isinstance(options, QuditOptions):
            from .errors import CapabilityError

            raise CapabilityError("QuditOptions requires a mixed-dimensional circuit")

    if inputs is not None:
        from .circuit import Circuit
        from .errors import CapabilityError
        from .runtime.execution_plan import ExecutionPlan

        if initial_state is not None:
            raise CapabilityError("inputs and initial_state cannot be combined yet")
        if type(program_or_plan) is not Circuit and not isinstance(
            program_or_plan, ExecutionPlan
        ):
            raise CapabilityError(
                "runtime inputs accept ordinary Circuit sources or compatible ExecutionPlans only"
            )
        if any(
            value is not None
            for value in (noise_model, compiler, target, target_qubits, shots, name)
        ):
            raise CapabilityError(
                "runtime inputs have no noise, shots or remote execution route"
            )

        if (
            type(program_or_plan) is ExecutionPlan
            and program_or_plan.analysis is not None
        ):
            if outputs is not None:
                raise TypeError("outputs must be None when executing an ExecutionPlan")
            from .runtime._run import run as run_local

            return run_local(program_or_plan, options=options, inputs=inputs)

    if initial_state is not None:
        from .circuit import Circuit
        from .errors import CapabilityError
        from .runtime.execution_plan import ExecutionPlan

        if not isinstance(initial_state, Tensor):
            raise TypeError(
                "initial_state must be a torch.Tensor or torch.nn.Parameter"
            )
        if type(program_or_plan) is not Circuit and not isinstance(
            program_or_plan, ExecutionPlan
        ):
            raise CapabilityError(
                "external initial_state accepts ordinary Circuit sources or compatible ExecutionPlans only"
            )
        if any(
            value is not None
            for value in (noise_model, compiler, target, target_qubits, shots, name)
        ):
            raise CapabilityError(
                "external initial_state has no noise, shots or remote execution route"
            )

    # A synthesis product has already loaded its canonical owner. Ordinary
    # circuit execution must not import application services to identify it.
    synthesis = sys.modules.get("flagquantum.synth._workflow")
    if synthesis is not None and isinstance(program_or_plan, synthesis.Program):
        if type(program_or_plan) is not synthesis.Program:
            raise TypeError(
                "only the canonical factory-created synthesis Program is admitted"
            )
        if any(
            value is not None
            for value in (
                options,
                outputs,
                noise_model,
                compiler,
                target,
                target_qubits,
                shots,
                name,
            )
        ):
            raise TypeError(
                "a synthesis Program does not accept execution overrides; synthesize again for changed constraints or targets"
            )
        program_or_plan = cast("SynthesisProgram", program_or_plan).execution

    # A created LindbladPlan has already loaded its module. Keep ordinary
    # circuit execution free of an eager dynamics import.
    dynamics = sys.modules.get("flagquantum.runtime.evolution._plan")
    if dynamics is not None and isinstance(program_or_plan, dynamics.LindbladPlan):
        if any(
            value is not None
            for value in (
                options,
                outputs,
                noise_model,
                compiler,
                target,
                target_qubits,
                shots,
                name,
            )
        ):
            raise TypeError("a sealed LindbladPlan does not accept execution overrides")
        from .runtime._rydberg_presence import execute_presence_plan

        return execute_presence_plan(program_or_plan)

    from .core.ising import IsingBraidProgram
    from .runtime.execution_plan import ExecutionPlan

    if isinstance(program_or_plan, IsingBraidProgram) or (
        isinstance(program_or_plan, ExecutionPlan) and program_or_plan.analysis is None
    ):
        from .errors import CapabilityError
        from .runtime.execution import run as run_local

        if any(
            value is not None
            for value in (compiler, target, target_qubits, shots, name)
        ):
            raise CapabilityError(
                "Native plan execution has no remote or direct-shot route"
                if isinstance(program_or_plan, ExecutionPlan)
                else "native Ising execution has no remote or direct-shot route"
            )
        if isinstance(program_or_plan, ExecutionPlan):
            if initial_state is not None and program_or_plan.schema_version == "2.0":
                raise CapabilityError(
                    "Mixed plans freeze the initial state. Run the circuit with initial_state instead."
                )
            if outputs is not None:
                raise TypeError("outputs must be None when executing an ExecutionPlan")
            if inputs is not None:
                return run_local(
                    program_or_plan,
                    options=options,
                    noise_model=noise_model,
                    inputs=inputs,
                )
            return run_local(program_or_plan, options=options, noise_model=noise_model)
        if noise_model is not None:
            raise CapabilityError("native Ising execution has no noise-model route")
        from .runtime._ising_plan import plan_ising

        return run_local(plan_ising(program_or_plan, options=options, outputs=outputs))
    # The module-presence test above excludes every LindbladPlan without importing
    # dynamics on the ordinary circuit path; express that lazy narrowing for typing.
    program_or_plan = cast("Circuit | CircuitIR | ExecutionPlan", program_or_plan)
    circuit_ir = import_module(".core.ir.circuit", __package__)
    circuit_ir._reject_native_circuit_input(program_or_plan)
    feedback_view = False
    sampling_view = False
    unitary_view = False
    if not isinstance(program_or_plan, ExecutionPlan):
        guarded_ir = circuit_ir.ensure_circuit_ir(program_or_plan)
        view = _projected_view(guarded_ir)
        feedback_view = view == "feedback"
        sampling_view = view == "sampling"
        unitary_view = view == "unitary"
        if view is not None:
            _require_qualified_projected_target(
                view=view, compiler=compiler, target=target
            )

    remote_requested = (
        compiler is not None or target is not None or target_qubits is not None
    )
    if not remote_requested:
        if name is not None:
            raise TypeError("name is a direct fq.run keyword only for remote execution")
        if isinstance(program_or_plan, ExecutionPlan) and outputs is not None:
            raise TypeError("outputs must be None when executing an ExecutionPlan")
        if shots is not None and options is not None and options.shots is not None:
            raise TypeError("shots was specified both directly and in ExecutionOptions")
        selected_shots = shots if shots is not None else getattr(options, "shots", None)
        selected_seed = getattr(options, "seed", None)
        measurements = None
        if outputs is not None:
            ir = import_module(".core.ir.circuit", __package__).ensure_circuit_ir(
                program_or_plan
            )
            measurements = import_module(
                ".core.measurement", __package__
            ).lower_outputs(
                outputs,
                # ``lower_outputs`` took the qubit spelling; ``CircuitIR.n_wires``
                # keeps the old one because it is a frozen payload key.
                n_qubits=ir.n_wires,
                shots=selected_shots,
                seed=selected_seed,
            )
            import_module(".runtime.measurements", __package__).validate_measurements(
                measurements,
                n_qubits=ir.n_wires,
            )
        elif shots is not None:
            if isinstance(program_or_plan, ExecutionPlan):
                raise TypeError(
                    "shots must be None when executing an ExecutionPlan; the plan "
                    "already fixes its shot count"
                )
            ir = import_module(".core.ir.circuit", __package__).ensure_circuit_ir(
                program_or_plan
            )
            classical_control = import_module(".core.classical.control", __package__)
            is_dynamic = any(
                classical_control.is_classical_control_instruction(instruction)
                for instruction in ir.instructions
            )
            if not is_dynamic:
                raise TypeError(
                    "local shots requires fq.samples(...) or fq.counts(...) output"
                )
            options_type = import_module(
                ".runtime.options", __package__
            ).ExecutionOptions
            if options is not None and not isinstance(options, options_type):
                raise TypeError("options must be an ExecutionOptions or None")
            options = (
                options_type(shots=shots)
                if options is None
                else replace(options, shots=shots)
            )
        # Enter the same run coordinator exported by runtime.execution before
        # importing the planner, so explicit CUDA setup can overlap its imports.
        from .runtime._run import run as run_local

        if inputs is not None:
            return run_local(
                program_or_plan,
                options=options,
                measurements=measurements,
                noise_model=noise_model,
                inputs=inputs,
            )
        if initial_state is not None:
            return run_local(
                program_or_plan,
                options=options,
                measurements=measurements,
                noise_model=noise_model,
                initial_state=initial_state,
            )
        return run_local(
            program_or_plan,
            options=options,
            measurements=measurements,
            noise_model=noise_model,
        )

    from .circuit import Circuit
    from .core.classical.control import is_classical_control_instruction
    from .core.ir.circuit import CircuitIR
    from .dynamic import DynamicCircuit

    provider_name, separator, _ = (target or "").partition(":")
    terminal_measurement: Any | None = None
    projected = sys.modules.get("flagquantum.runtime.dynamic.projected_execution")
    qualified_target = (
        None
        if projected is None or not isinstance(target, str)
        else projected._resolve_qualified_projected_target(target)
    )
    if feedback_view and qualified_target is None:
        from .errors import CapabilityError

        raise CapabilityError("compiled feedback circuit requires its qualified target")
    if isinstance(program_or_plan, Circuit):
        dynamic_ir = program_or_plan.to_ir()
    elif qualified_target is not None and isinstance(program_or_plan, CircuitIR):
        dynamic_ir = program_or_plan
    else:
        dynamic_ir = None
    if dynamic_ir is not None:
        if feedback_view or any(
            map(is_classical_control_instruction, dynamic_ir.instructions)
        ):
            if (
                separator == ":"
                and provider_name.lower() == "quafu"
                and compiler is None
            ):
                terminal_module = import_module(
                    ".runtime.dynamic.terminal_measurement", __package__
                )
                terminal_measurement = terminal_module.normalize_terminal_measurements(
                    dynamic_ir,
                    outputs=outputs,
                )
            if terminal_measurement is None:
                dynamic_program: DynamicCircuit | CircuitIR
                if isinstance(program_or_plan, Circuit) and not isinstance(
                    program_or_plan, DynamicCircuit
                ):
                    dynamic_program = cast(
                        DynamicCircuit,
                        DynamicCircuit.from_ir(
                            dynamic_ir, **dict(program_or_plan.circuit_param)
                        ),
                    )
                else:
                    dynamic_program = cast(
                        "DynamicCircuit | CircuitIR", program_or_plan
                    )
                if projected is not None and qualified_target is not None:
                    if compiler not in (None, "flagquantum"):
                        raise TypeError(
                            "qualified dynamic execution selects the native compiler"
                        )
                    if options is not None or noise_model is not None:
                        raise TypeError(
                            "options and noise_model are local execution inputs"
                        )
                    return cast(
                        "ExecutionResult",
                        projected._execute_projected_dynamic(
                            dynamic_program,
                            qualified_target,
                            outputs=outputs,
                            shots=shots,
                            name=name,
                            target_qubits=target_qubits,
                        ),
                    )
                preflight = import_module(
                    ".runtime.dynamic.remote_preflight", __package__
                )
                assert isinstance(dynamic_program, DynamicCircuit)
                preflight.require_dynamic_remote_preflight(
                    dynamic_program, target=target
                )
            else:
                program_or_plan = terminal_measurement.unitary_ir

    remote_program = cast("Circuit | CircuitIR | ExecutionPlan", program_or_plan)

    static_projected = sys.modules.get("flagquantum.runtime.projected_static_execution")
    if (
        static_projected is not None
        and terminal_measurement is None
        and compiler in (None, "flagquantum")
    ):
        qualified = static_projected._resolve_qualified_projected_static_target(target)
        if qualified is not None:
            if options is not None or noise_model is not None:
                raise TypeError("options and noise_model are local execution inputs")
            if isinstance(remote_program, ExecutionPlan):
                raise TypeError(
                    "qualified static execution requires an uncompiled circuit"
                )
            source = import_module(".core.ir.circuit", __package__).ensure_circuit_ir(
                remote_program
            )
            return cast(
                "ExecutionResult",
                static_projected._execute_projected_static(
                    source,
                    qualified,
                    outputs=outputs,
                    shots=shots,
                    name=name,
                    target_qubits=target_qubits,
                ),
            )

    if sampling_view:
        from .errors import CapabilityError

        raise CapabilityError("compiled sampling circuit requires its qualified target")
    if unitary_view:
        from .errors import CapabilityError

        raise CapabilityError("compiled unitary circuit requires its qualified target")

    if target is not None and separator == ":" and provider_name.lower() == "jiuding":
        from flagquantum.compute.remote.compute.execution import execute_jiuding

        return execute_jiuding(
            program_or_plan,
            target=target,
            outputs=outputs,
            shots=shots,
            options=options,
            noise_model=noise_model,
            compiler=compiler,
            target_qubits=target_qubits,
            name=name,
        )

    if target is not None and separator == ":" and provider_name.lower() == "azure":
        if compiler is not None:
            raise TypeError(
                "Azure Quantum fq.run does not accept compiler; "
                "the provider route compiles OpenQASM 3 to QIR with QDK"
            )
        if options is not None or noise_model is not None:
            raise TypeError(
                "options and noise_model are local execution inputs; "
                "Azure Quantum provider controls are environment-owned"
            )
        if type(shots) is not int or shots <= 0:
            raise ValueError("remote execution shots must be a positive integer")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("remote execution name must be a non-empty string")
        if target_qubits is not None:
            raise TypeError(
                "Azure Quantum fq.run does not accept target_qubits; "
                "the QIR target compiler owns physical mapping"
            )
        from flagquantum.compute.remote.qpu.execution import (
            execute_azure,
            validate_azure_output,
        )

        output = validate_azure_output(remote_program, outputs)
        source = import_module(".core.ir.circuit", __package__).ensure_circuit_ir(
            program_or_plan
        )
        return execute_azure(
            source,
            output=output,
            target=target,
            shots=shots,
            name=name,
        )

    if target is None or (
        compiler is None and not (separator == ":" and provider_name.lower() == "quafu")
    ):
        raise TypeError("remote execution requires both compiler and target")
    if options is not None or noise_model is not None:
        raise TypeError(
            "options and noise_model are local execution inputs; "
            "compile the remote circuit before requesting provider-specific behavior"
        )
    if type(shots) is not int or shots <= 0:
        raise ValueError("remote execution shots must be a positive integer")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("remote execution name must be a non-empty string")

    if separator != ":" or provider_name.lower() != "quafu":
        raise ValueError(
            "remote fq.run supports target='quafu:<backend>' or "
            "target='azure:<target-id>'"
        )

    from flagquantum.compute.remote.qpu.execution import (
        execute_quafu,
        validate_quafu_output,
    )
    from flagquantum.compute.remote.qpu.quafu import _validate_quafu_shots

    output = validate_quafu_output(remote_program, outputs)
    _validate_quafu_shots(target, shots)
    if compiler is None:
        return execute_quafu(
            import_module(".core.ir.circuit", __package__).ensure_circuit_ir(
                program_or_plan
            ),
            output=output,
            compiler=None,
            target=target,
            shots=shots,
            name=name,
            target_qubits=target_qubits,
            terminal_measurement=terminal_measurement,
        )
    compiled = compile(
        program_or_plan,
        compiler=compiler,
        target=target,
        target_qubits=target_qubits,
    )
    return execute_quafu(
        compiled,
        output=output,
        compiler=compiler,
        target=target,
        shots=shots,
        name=name,
        terminal_measurement=terminal_measurement,
    )


def gradient(
    program: Callable[[Tensor], Any] | Circuit,
    parameters: Tensor,
    loss: Callable[[Any], Tensor] | Observable | None = None,
    *,
    method: str = "auto",
    step: float | None = None,
    directions: int = 1,
    generator: Generator | None = None,
) -> GradientResult:
    """Differentiate one scalar loss with respect to circuit parameters.

    ``method="auto"`` measures the program rather than trusting a declaration: it
    uses reverse-mode PyTorch autograd when the loss at ``parameters`` carries a
    graph, the exact per-opcode parameter-shift rule when a circuit is available,
    and central finite differences otherwise. The resolved method is reported on
    the result, so a fallback is never silent.

    For a named static CPU circuit pass an Observable as the third argument.
    This analytic form supports "adjoint", "autograd" and "auto". Auto tries
    a reversible sweep first and records any unsupported gate or observable
    in fallback_reason before using autograd.

    Examples:
        >>> import torch
        >>> import flagquantum as fq
        >>> theta = torch.tensor([0.3], dtype=torch.float64)
        >>> result = fq.gradient(
        ...     lambda p: fq.Circuit(1).rx(0, theta=p[0]).expectation_z(0), theta
        ... )
        >>> result.method
        'autograd'
    """

    from .gradients import gradient as differentiate

    return differentiate(
        program,
        parameters,
        loss,
        method=method,
        step=step,
        directions=directions,
        generator=generator,
    )


def jacobian(
    program: Callable[[Tensor], Tensor],
    parameters: Tensor,
) -> Tensor:
    """Differentiate every element of a vector-valued program.

    Use this when a program returns several values -- the probabilities of a
    register, one expectation per qubit, a batch of losses -- so that no single
    gradient exists. The result is shaped
    ``(*program_output.shape, *parameters.shape)``. For one scalar loss use
    :func:`gradient`, which can also choose an approximate method.

    Args:
        program: Maps a parameter tensor to a real tensor.
        parameters: Real, finite, non-empty parameter tensor.

    Returns:
        A detached tensor of shape ``(*program_output.shape, *parameters.shape)``
        in the dtype and on the device of ``parameters``.

    Raises:
        CapabilityError: If the program's output does not depend on
            ``parameters`` through PyTorch autograd.
        ValidationError: If ``parameters`` is empty, complex, or non-finite, or
            if the program returns a non-tensor, an empty tensor, or a complex
            tensor.
        TypeError: If ``parameters`` is not a tensor.

    Examples:
        >>> import torch
        >>> import flagquantum as fq
        >>> theta = torch.tensor([0.3], dtype=torch.float64)
        >>> fq.jacobian(
        ...     lambda p: fq.Circuit(1).ry(0, theta=p[0]).probabilities(), theta
        ... ).shape
        torch.Size([1, 2, 1])
    """

    from .gradients import jacobian as differentiate_each

    return differentiate_each(program, parameters)


def jvp(
    program: Callable[[Tensor], Tensor],
    parameters: Tensor,
    tangents: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply the derivative of a vector-valued program to a parameter direction.

    This is the forward-mode action ``J v``: how the whole output moves when the
    ``parameters`` tensor moves along ``tangents``. It runs one forward-mode
    pass with PyTorch dual tensors on the PyTorch routes, ``jax.jvp`` when the
    program selects the JAX backend, or Triton kernel tangents on the Triton
    backend, whatever the output size, so it stays affordable where
    :func:`jacobian` would need one sweep per output element.
    ``tangents`` must be shaped exactly like ``parameters``; a direction that
    merely broadcasts is refused, because broadcasting would silently
    differentiate along a different parameterization.

    Args:
        program: Maps a parameter tensor to a real tensor.
        parameters: Real, finite, non-empty parameter tensor.
        tangents: Real floating-point tensor shaped exactly like ``parameters``.

    Returns:
        A ``(value, product)`` pair: the detached program output at
        ``parameters`` and its detached directional derivative ``Jv`` shaped
        like that output. ``product`` has the dtype and device of ``parameters``;
        ``value`` keeps the program's own dtype and device. The order matches
        ``torch.func.jvp`` and ``jax.jvp``.

    Raises:
        CapabilityError: If the program's output does not depend on
            ``parameters``, or if its executor cannot propagate forward-mode AD.
        ValidationError: If ``parameters`` or ``tangents`` is empty, complex, or
            non-finite, if ``tangents`` is not shaped like ``parameters``, or if
            the program returns a non-tensor, an empty tensor, or a complex
            tensor.
        TypeError: If ``parameters`` or ``tangents`` is not a tensor.

    Examples:
        >>> import torch
        >>> import flagquantum as fq
        >>> theta = torch.tensor([0.3], dtype=torch.float64)
        >>> one = torch.ones(1, dtype=torch.float64)
        >>> value, product = fq.jvp(
        ...     lambda p: fq.Circuit(1).ry(0, theta=p[0]).probabilities(), theta, one
        ... )
        >>> value.shape, product.shape
        (torch.Size([1, 2]), torch.Size([1, 2]))
    """

    from .gradients import jvp as push_forward

    return push_forward(program, parameters, tangents)


def vjp(
    program: Callable[[Tensor], Tensor],
    parameters: Tensor,
    cotangents: Tensor,
) -> Tensor:
    """Apply the derivative of a vector-valued program to an output direction.

    This is the reverse-mode action ``c^T J``: how one scalar built from the
    program's output, ``<cotangents, program(parameters)>``, moves with the
    ``parameters`` tensor. It costs one reverse sweep whatever the parameter
    count, which is the shape a training step wants when a scalar objective is
    assembled from several measured values. ``cotangents`` must be shaped exactly
    like the program's output; weight every value equally with
    ``torch.ones_like(output)``.

    Args:
        program: Maps a parameter tensor to a real tensor.
        parameters: Real, finite, non-empty parameter tensor.
        cotangents: Real floating-point tensor shaped exactly like the program's
            output.

    Returns:
        A detached tensor shaped like ``parameters``, in the dtype and on the
        device of ``parameters``.

    Raises:
        CapabilityError: If the program's output does not depend on
            ``parameters`` through PyTorch autograd.
        ValidationError: If ``parameters`` or ``cotangents`` is empty, complex,
            or non-finite, if ``cotangents`` is not shaped like the program's
            output, or if the program returns a non-tensor, an empty tensor, or a
            complex tensor.
        TypeError: If ``parameters`` or ``cotangents`` is not a tensor.

    Examples:
        >>> import torch
        >>> import flagquantum as fq
        >>> theta = torch.tensor([0.3], dtype=torch.float64)
        >>> weights = torch.ones(1, 2, dtype=torch.float64)
        >>> fq.vjp(
        ...     lambda p: fq.Circuit(1).ry(0, theta=p[0]).probabilities(),
        ...     theta,
        ...     weights,
        ... ).shape
        torch.Size([1])
    """

    from .gradients import vjp as pull_back

    return pull_back(program, parameters, cotangents)


@overload
def plan(
    program: OpenQuantumSystem,
    *,
    initial_state: Any,
    times: Any,
    options: ExecutionOptions | None = None,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    noise_model: NoiseModel | None = None,
    solver: DQME | Lindblad,
    method: str | None = None,
    solve_tolerance: float | None = None,
) -> DQMEPlan: ...


@overload
def plan(
    program: DQME,
    *,
    initial_state: Any,
    times: Any,
    options: ExecutionOptions | None = None,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    noise_model: NoiseModel | None = None,
    solver: str = "direct",
    method: str | None = None,
    solve_tolerance: float | None = None,
) -> DQMEPlan: ...


@overload
def plan(
    program: Circuit | CircuitIR | IsingBraidProgram,
    *,
    options: ExecutionOptions | None = None,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    noise_model: NoiseModel | None = None,
) -> ExecutionPlan: ...


def plan(
    program: Circuit | CircuitIR | IsingBraidProgram | DQME | OpenQuantumSystem,
    *,
    options: ExecutionOptions | None = None,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    noise_model: NoiseModel | None = None,
    initial_state: Any = None,
    times: Any = None,
    solver: str | DQME | Lindblad = "direct",
    method: str | None = None,
    solve_tolerance: float | None = None,
) -> ExecutionPlan | DQMEPlan:
    """Build a circuit execution plan or bind a DQME model to a time grid.

    OpenQuantumSystem requires a DQME or Lindblad solver object. Legacy DQME programs use a string path.
    DQME requires initial_state and times. Its optional method and
    solve_tolerance use the continuous-time integrator conventions. Choose
    solver="circuit" for native Pauli products and select a representation
    with ExecutionOptions.method.

    Examples:
        >>> import flagquantum as fq
        >>> fq.plan(fq.Circuit(1).h(0)).state_mode
        'statevector'
        >>> bath = fq.dynamics.BosonicBath([0.1], [1.])
        >>> model = fq.dynamics.DQME(hamiltonian=fq.X(0), coupling=fq.Z(0), bath=bath, max_tier=3)
        >>> fq.run(fq.plan(model, initial_state="0", times=[0., .01])).probabilities.shape
        torch.Size([2, 2])
    """

    from .core.dynamics import DQME, OpenQuantumSystem
    from .core.ising import IsingBraidProgram

    if isinstance(program, (DQME, OpenQuantumSystem)):
        from .runtime.evolution.dqme import plan_model

        return plan_model(
            program,
            initial_state=initial_state,
            times=times,
            outputs=outputs,
            options=options,
            noise_model=noise_model,
            solver=solver,
            method=method,
            solve_tolerance=solve_tolerance,
        )
    if solver != "direct" or any(
        value is not None for value in (initial_state, times, method, solve_tolerance)
    ):
        raise TypeError(
            "initial_state, times, solver, method and solve_tolerance in plan require DQME"
        )

    from .circuit import Circuit
    from .core.ir.mixed import MixedCircuitIR

    if isinstance(program, Circuit) and outputs is not None:
        from .core._register_outputs import bind_outputs

        outputs = bind_outputs(program, outputs)
    if isinstance(program, Circuit) and program._qudit is not None:
        program = program.to_ir()
    if isinstance(program, MixedCircuitIR):
        from .runtime._qudit_plan import plan_qudit

        if noise_model is not None:
            from .runtime._qudit_noise import attach_noise

            program = attach_noise(program, noise_model)
        return plan_qudit(program, options, outputs)

    if options is not None:
        from .runtime.qudit_options import QuditOptions

        if isinstance(options, QuditOptions):
            from .errors import CapabilityError

            raise CapabilityError("QuditOptions requires a mixed-dimensional circuit")

    if isinstance(program, IsingBraidProgram):
        if noise_model is not None:
            from .errors import CapabilityError

            raise CapabilityError("native Ising planning has no noise-model route")
        from .runtime._ising_plan import plan_ising

        return plan_ising(program, options=options, outputs=outputs)
    circuit_ir_module = import_module(".core.ir.circuit", __package__)
    ir = circuit_ir_module.ensure_circuit_ir(program)
    if (
        circuit_ir_module._is_projected_sampling_view(ir)
        or circuit_ir_module._is_projected_unitary_view(ir)
        or circuit_ir_module._is_projected_feedback_view(ir)
    ):
        from .errors import CapabilityError

        raise CapabilityError(
            "compiled target-specific circuit requires its qualified target and cannot be replanned"
        )
    measurements = import_module(".core.measurement", __package__).lower_outputs(
        outputs,
        n_qubits=ir.n_wires,
        shots=getattr(options, "shots", None),
        seed=getattr(options, "seed", None),
    )
    if measurements is not None:
        import_module(".runtime.measurements", __package__).validate_measurements(
            measurements,
            n_qubits=ir.n_wires,
        )
    from .runtime.planner import plan as plan_execution

    return plan_execution(
        program,
        options=options,
        measurements=measurements,
        noise_model=noise_model,
    )


def from_openqasm(source: str) -> Any:
    """Import OpenQASM 2 or OpenQASM 3 text as a FlagQuantum program.

    This is the inverse of ``emit_openqasm``: it reads the canonical subset
    FlagQuantum writes and refuses everything else with an issue code, so an
    imported program is never an approximation of the text.

    Args:
        source: The complete text of one OpenQASM program.

    Returns:
        An :class:`~flagquantum.compiler.openqasm_import.OpenQASMImport`, which
        exposes the imported instructions, the declared register width, the
        qubit behind each classical bit, and ``to_circuit``.

    Examples:
        >>> import flagquantum as fq
        >>> program = fq.from_openqasm("OPENQASM 2.0;\\ninclude \\"qelib1.inc\\";\\n"
        ...     "qreg q[2];\\ncreg c[2];\\nh q[0];\\ncx q[0], q[1];\\n"
        ...     "measure q[0] -> c[0];\\nmeasure q[1] -> c[1];")
        >>> [instruction.name for instruction in program.instructions]
        ['h', 'cx']
    """

    return import_module(".compiler.openqasm_import", __package__).import_openqasm(
        source
    )


__all__: tuple[str, ...] = ()
