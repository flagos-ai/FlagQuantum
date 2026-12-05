"""Local statevector trajectory execution for dynamic circuits."""

from collections import Counter
from time import perf_counter

import torch

from flagquantum.core.classical.dataflow import parse_classical_xor
from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.noise import NoiseModel
from flagquantum.dynamic import DynamicCircuit
from flagquantum.simulation.statevector import instruction as _statevector_instruction
from flagquantum.simulation.statevector import (
    measurement_ops as _statevector_measurements,
)

from ...core.classical.control import validate_classical_control
from ...errors import ValidationError
from ._conditions import classical_width, instruction_condition_clauses
from ._feedback import (
    DynamicFeedbackAction,
    DynamicFeedbackDecision,
    DynamicFeedbackObservation,
    DynamicFeedbackPlan,
    DynamicFeedbackPoint,
    DynamicFeedbackTrace,
)
from ._noise import (
    apply_noise_after_instruction as _apply_noise_after_instruction,
)
from ._noise import apply_readout_error as _apply_readout_error
from ._noise import validate_dynamic_noise as _validate_dynamic_noise
from .result import DynamicExecutionResult


def _random_generator(device: torch.device | str, seed: int | None) -> torch.Generator:
    """Create the device-local generator shared by dynamic execution modes."""

    generator = torch.Generator(device=torch.device(device).type)
    if seed is not None:
        generator.manual_seed(int(seed))
    return generator


def _validate_feedback_plan(
    circuit: DynamicCircuit, feedback_plan: DynamicFeedbackPlan
) -> None:
    measurement_positions = {
        int(instruction.metadata["classical_bit"]): instruction_index
        for instruction_index, instruction in enumerate(circuit._instructions)
        if instruction.name == "measure"
    }
    for point in feedback_plan.points:
        if point.trigger_classical_bit not in measurement_positions:
            raise ValueError("feedback trigger does not name a measured bit")
        trigger_position = measurement_positions[point.trigger_classical_bit]
        if any(bit not in measurement_positions for bit in point.classical_bits):
            raise ValueError("feedback point references an unmeasured bit")
        if any(
            measurement_positions[bit] > trigger_position
            for bit in point.classical_bits
        ):
            raise ValueError("feedback point reads a measurement after its trigger")
    if any(wire >= circuit.n_qubits for wire in feedback_plan.allowed_wires):
        raise ValueError("feedback allowed wire is outside the circuit")


def _apply_noisy_instruction(
    state: torch.Tensor,
    instruction: Instruction,
    n_wires: int,
    noise_model: NoiseModel | None,
    generator: torch.Generator,
) -> tuple[torch.Tensor, int, int]:
    """Apply one instruction followed by its configured gate noise."""

    state = _statevector_instruction._apply_instruction(
        state, instruction, n_wires=n_wires
    )
    next_state: torch.Tensor
    applications: int
    events: int
    next_state, applications, events = _apply_noise_after_instruction(
        state,
        instruction,
        noise_model,
        n_wires=n_wires,
        generator=generator,
    )
    return next_state, applications, events


def _apply_feedback_action(
    action: DynamicFeedbackAction,
    feedback_plan: DynamicFeedbackPlan,
    circuit: DynamicCircuit,
    state: torch.Tensor,
    frame_x_wires: set[int],
    noise_model: NoiseModel | None,
    generator: torch.Generator,
) -> tuple[torch.Tensor, int, int]:
    """Apply one validated feedback action and return its noise accounting."""

    if action.mode == "none":
        return state, 0, 0
    if action.mode not in feedback_plan.allowed_action_modes:
        raise ValueError("feedback action mode is outside the plan")
    if action.wire is None or action.wire not in feedback_plan.allowed_wires:
        raise ValueError("feedback wire is outside the plan")
    if action.wire >= circuit.n_qubits:
        raise ValueError("feedback wire is outside the circuit")
    if action.mode == "physical_x":
        return _apply_noisy_instruction(
            state,
            Instruction("x", (action.wire,)),
            circuit.n_qubits,
            noise_model,
            generator,
        )

    if action.wire in frame_x_wires:
        frame_x_wires.remove(action.wire)
    else:
        frame_x_wires.add(action.wire)
    return state, 0, 0


def _decide_feedback(
    point: DynamicFeedbackPoint,
    feedback_plan: DynamicFeedbackPlan,
    classical: list[int],
    true_classical: list[int],
    prior_observations: list[DynamicFeedbackObservation],
    frame_x_wires: set[int],
) -> tuple[DynamicFeedbackObservation, DynamicFeedbackAction]:
    """Build one feedback observation and obtain its controller action."""

    if any(classical[item] < 0 for item in point.classical_bits):
        raise RuntimeError(f"feedback point {point.name!r} reads an unmeasured bit")
    observation = DynamicFeedbackObservation(
        point_name=point.name,
        decision_index=len(prior_observations),
        classical_bits=point.classical_bits,
        true_bits=tuple(true_classical[item] for item in point.classical_bits),
        observed_bits=tuple(classical[item] for item in point.classical_bits),
        frame_x_wires_before=tuple(sorted(frame_x_wires)),
    )
    action = feedback_plan.controller.decide((*prior_observations, observation))
    if not isinstance(action, DynamicFeedbackAction):
        raise TypeError("feedback controller must return DynamicFeedbackAction")
    return observation, action


def _measure_instruction(
    state: torch.Tensor,
    instruction: Instruction,
    n_wires: int,
    noise_model: NoiseModel | None,
    generator: torch.Generator,
) -> tuple[torch.Tensor, int, int, int, int]:
    """Measure one qubit and apply its configured readout noise."""

    state, true_bit = _statevector_measurements._measure_wire(
        state,
        instruction.wires[0],
        n_wires,
        generator=generator,
    )
    observed, readout_errors = _apply_readout_error(
        torch.tensor([true_bit], dtype=torch.int64, device=state.device),
        instruction.wires[0],
        noise_model,
        generator=generator,
    )
    classical_bit = int(instruction.metadata["classical_bit"])
    return state, true_bit, int(observed.item()), classical_bit, readout_errors


def _sample_trajectory(
    state: torch.Tensor,
    n_wires: int,
    noise_model: NoiseModel | None,
    frame_x_wires: set[int],
    generator: torch.Generator,
) -> tuple[torch.Tensor, int]:
    """Sample a final state with readout noise and Pauli-frame corrections."""

    sample = _statevector_measurements._sample_trajectory_state(
        state, n_wires, generator=generator
    )
    readout_errors = 0
    for wire in range(n_wires):
        observed, count = _apply_readout_error(
            sample[wire : wire + 1],
            wire,
            noise_model,
            generator=generator,
        )
        sample[wire] = observed[0]
        readout_errors += count
    for wire in frame_x_wires:
        sample[wire] ^= 1
    return sample, readout_errors


def _reset_instruction(
    state: torch.Tensor,
    instruction: Instruction,
    n_wires: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, int]:
    """Measure and return one qubit to the zero state."""

    state, bit = _statevector_measurements._measure_wire(
        state,
        instruction.wires[0],
        n_wires,
        generator=generator,
    )
    if bit:
        state = _statevector_instruction._apply_instruction(
            state, Instruction("x", instruction.wires), n_wires=n_wires
        )
    return state, bit


def _active_trajectory(
    instruction: Instruction, classical: list[int]
) -> tuple[bool, bool]:
    """Return whether one trajectory executes an instruction and is conditional."""

    clauses = instruction_condition_clauses(instruction)
    for bit_index in {bit for clause in clauses for bit, _ in clause}:
        if classical[bit_index] < 0:
            raise ValidationError(
                f"classical bit {bit_index} was read before measurement"
            )
    if not clauses:
        return True, False
    return (
        any(
            all(classical[bit] == expected for bit, expected in clause)
            for clause in clauses
        ),
        True,
    )


def _run_dynamic_trajectory(
    circuit: DynamicCircuit,
    *,
    shots: int,
    seed: int | None = None,
    noise_model: NoiseModel | None = None,
    feedback_plan: DynamicFeedbackPlan | None = None,
) -> DynamicExecutionResult:
    """Execute independent statevector trajectories with classical feedback."""

    width = classical_width(circuit)
    started = perf_counter()
    branch_counts: Counter[str] = Counter()
    measurement_count = 0
    reset_count = 0
    conditional_applied = 0
    conditional_skipped = 0
    noise_channel_applications = 0
    bit_flip_events = 0
    readout_errors = 0
    generator = _random_generator(circuit.device, seed)
    initial_states = circuit.initial_state()
    batched_states = []
    batched_samples = []
    batched_classical = []
    feedback_traces = []
    points_by_trigger = (
        {}
        if feedback_plan is None
        else {point.trigger_classical_bit: point for point in feedback_plan.points}
    )
    for batch_index in range(circuit.bsz):
        final_states = []
        final_samples = []
        classical_rows = []
        for _ in range(int(shots)):
            state = initial_states[batch_index : batch_index + 1]
            classical = [-1] * width
            true_classical = [-1] * width
            branch_trace = []
            feedback_observations: list[DynamicFeedbackObservation] = []
            feedback_decisions = []
            frame_x_wires: set[int] = set()
            for instruction_index, instruction in enumerate(circuit._instructions):
                active, conditional = _active_trajectory(instruction, classical)
                if not active:
                    conditional_skipped += 1
                    continue
                conditional_applied += int(conditional)
                if instruction.name == "classical_xor":
                    operation = parse_classical_xor(instruction)
                    classical[operation.target] = operation.evaluate(classical)
                    true_classical[operation.target] = operation.evaluate(
                        true_classical
                    )
                elif instruction.name == "measure":
                    state, true_bit, bit, classical_bit, count = _measure_instruction(
                        state,
                        instruction,
                        circuit.n_qubits,
                        noise_model,
                        generator,
                    )
                    readout_errors += count
                    classical[classical_bit] = bit
                    true_classical[classical_bit] = true_bit
                    measurement_count += 1
                    branch_trace.append((instruction_index, bit))
                    point = points_by_trigger.get(classical_bit)
                    if feedback_plan is not None and point is not None:
                        observation, action = _decide_feedback(
                            point,
                            feedback_plan,
                            classical,
                            true_classical,
                            feedback_observations,
                            frame_x_wires,
                        )
                        feedback_observations.append(observation)
                        state, applications, events = _apply_feedback_action(
                            action,
                            feedback_plan,
                            circuit,
                            state,
                            frame_x_wires,
                            noise_model,
                            generator,
                        )
                        noise_channel_applications += applications
                        bit_flip_events += events
                        feedback_decisions.append(
                            DynamicFeedbackDecision(
                                observation=observation,
                                action=action,
                                frame_x_wires_after=tuple(sorted(frame_x_wires)),
                            )
                        )
                elif instruction.name == "reset":
                    state, bit = _reset_instruction(
                        state,
                        instruction,
                        circuit.n_qubits,
                        generator,
                    )
                    reset_count += 1
                    branch_trace.append((instruction_index, bit))
                else:
                    state, applications, events = _apply_noisy_instruction(
                        state,
                        instruction,
                        circuit.n_qubits,
                        noise_model,
                        generator,
                    )
                    noise_channel_applications += applications
                    bit_flip_events += events
            final_states.append(state.reshape(-1))
            sample, count = _sample_trajectory(
                state,
                circuit.n_qubits,
                noise_model,
                frame_x_wires,
                generator,
            )
            readout_errors += count
            final_samples.append(sample.tolist())
            classical_rows.append(classical)
            if feedback_plan is not None:
                feedback_traces.append(DynamicFeedbackTrace(tuple(feedback_decisions)))
            branch_counts[
                ",".join(f"{index}:{bit}" for index, bit in branch_trace)
            ] += 1
        batched_states.append(torch.stack(final_states))
        batched_samples.append(
            torch.tensor(final_samples, dtype=torch.int64, device=circuit.device)
        )
        batched_classical.append(
            torch.tensor(classical_rows, dtype=torch.int64, device=circuit.device)
        )
    states_tensor = torch.stack(batched_states)
    samples_tensor = torch.stack(batched_samples)
    classical_tensor = torch.stack(batched_classical)
    if circuit.bsz == 1:
        states_tensor = states_tensor[0]
        samples_tensor = samples_tensor[0]
        classical_tensor = classical_tensor[0]
    return DynamicExecutionResult(
        samples=samples_tensor,
        classical_bits=classical_tensor,
        final_states=states_tensor,
        shots=int(shots),
        seed=seed,
        provider_metadata={
            "provider": "flagquantum",
            "device": str(circuit.device),
        },
        statistics={
            "batch_size": circuit.bsz,
            "trajectory_count": circuit.bsz * int(shots),
            "measurement_count": measurement_count,
            "reset_count": reset_count,
            "conditional_applied_count": conditional_applied,
            "conditional_skipped_count": conditional_skipped,
            "branch_count": len(branch_counts),
            "branch_shots": dict(sorted(branch_counts.items())),
            "elapsed_seconds": perf_counter() - started,
            "gate_execution_strategy": "trajectory_direct_statevector_kernel",
            "device": str(circuit.device),
            "seed": seed,
            "noise_model_identity": (
                None if noise_model is None else noise_model.identity
            ),
            "noise_channel_application_count": noise_channel_applications,
            "bit_flip_event_count": bit_flip_events,
            "readout_error_count": readout_errors,
            "feedback_decision_count": sum(
                len(trace.decisions) for trace in feedback_traces
            ),
        },
        feedback_traces=tuple(feedback_traces),
    )


def _apply_masked_instruction(
    state: torch.Tensor,
    active: torch.Tensor,
    instruction: Instruction,
    *,
    n_wires: int,
) -> torch.Tensor:
    if bool(torch.all(active)):
        return _statevector_instruction._apply_instruction(
            state, instruction, n_wires=n_wires
        )
    indices = torch.nonzero(active, as_tuple=False).reshape(-1)
    if indices.numel() == 0:
        return state
    selected = state.index_select(0, indices)
    updated = _statevector_instruction._apply_instruction(
        selected, instruction, n_wires=n_wires
    )
    return state.index_copy(0, indices, updated)


def _active_shot_mask(
    instruction: Instruction, classical: torch.Tensor
) -> tuple[torch.Tensor, bool]:
    clauses = instruction_condition_clauses(instruction)
    for bit_index in {bit for clause in clauses for bit, _ in clause}:
        if bool(torch.any(classical[:, bit_index] < 0)):
            raise ValidationError(
                f"classical bit {bit_index} was read before measurement"
            )
    if not clauses:
        return (
            torch.ones(classical.shape[0], dtype=torch.bool, device=classical.device),
            False,
        )

    active = torch.zeros(classical.shape[0], dtype=torch.bool, device=classical.device)
    for clause in clauses:
        clause_active = torch.ones_like(active)
        for bit_index, expected in clause:
            clause_active &= classical[:, bit_index] == expected
        active |= clause_active
    return active, True


def _measure_or_reset_active_shots(
    state: torch.Tensor,
    active: torch.Tensor,
    instruction: Instruction,
    n_wires: int,
    noise_model: NoiseModel | None,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Measure active shots, applying readout noise or reset correction."""

    indices = torch.nonzero(active, as_tuple=False).reshape(-1)
    selected, bits = _statevector_measurements._measure_wires_batched(
        state.index_select(0, indices),
        instruction.wires[0],
        n_wires,
        generator=generator,
    )
    state = state.index_copy(0, indices, selected)
    if instruction.name == "measure":
        recorded, readout_errors = _apply_readout_error(
            bits,
            instruction.wires[0],
            noise_model,
            generator=generator,
        )
        return state, indices, recorded, readout_errors

    one_indices = indices[bits == 1]
    if one_indices.numel():
        reset_mask = torch.zeros(state.shape[0], dtype=torch.bool, device=state.device)
        reset_mask[one_indices] = True
        state = _apply_masked_instruction(
            state,
            reset_mask,
            Instruction("x", instruction.wires),
            n_wires=n_wires,
        )
    return state, indices, bits, 0


def _run_dynamic_batched(
    circuit: DynamicCircuit,
    *,
    shots: int,
    seed: int | None,
    noise_model: NoiseModel | None,
) -> DynamicExecutionResult:
    width = classical_width(circuit)
    started = perf_counter()
    generator = _random_generator(circuit.device, seed)

    state = circuit.initial_state().repeat_interleave(int(shots), dim=0)
    classical = torch.full(
        (int(shots), width),
        -1,
        dtype=torch.int64,
        device=circuit.device,
    )
    branch_values: list[tuple[int, torch.Tensor]] = []
    measurement_count = 0
    reset_count = 0
    conditional_applied = 0
    conditional_skipped = 0
    noise_channel_applications = 0
    bit_flip_events = 0
    readout_errors = 0

    for instruction_index, instruction in enumerate(circuit._instructions):
        active, conditional = _active_shot_mask(instruction, classical)
        active_count = int(torch.count_nonzero(active).item())
        if conditional:
            conditional_applied += active_count
            conditional_skipped += int(shots) - active_count
        if active_count == 0:
            continue

        if instruction.name == "classical_xor":
            operation = parse_classical_xor(instruction)
            rows = active if conditional else slice(None)
            values = classical[rows][:, list(operation.sources)]
            if bool(torch.any(values < 0)):
                raise ValidationError("Classical XOR reads an undefined classical bit")
            classical[rows, operation.target] = (
                values.sum(dim=1) + int(operation.constant)
            ).remainder(2)
        elif instruction.name in {"measure", "reset"}:
            state, indices, recorded, count = _measure_or_reset_active_shots(
                state,
                active,
                instruction,
                circuit.n_qubits,
                noise_model,
                generator,
            )
            readout_errors += count
            recorded_bits = torch.full(
                (int(shots),), -1, dtype=torch.int64, device=circuit.device
            )
            recorded_bits[indices] = recorded
            branch_values.append((instruction_index, recorded_bits))
            if instruction.name == "measure":
                classical[indices, int(instruction.metadata["classical_bit"])] = (
                    recorded
                )
                measurement_count += active_count
            else:
                reset_count += active_count
        else:
            state = _apply_masked_instruction(
                state,
                active,
                instruction,
                n_wires=circuit.n_qubits,
            )
            indices = torch.nonzero(active, as_tuple=False).reshape(-1)
            selected, applications, events = _apply_noise_after_instruction(
                state.index_select(0, indices),
                instruction,
                noise_model,
                n_wires=circuit.n_qubits,
                generator=generator,
            )
            state = state.index_copy(0, indices, selected)
            noise_channel_applications += applications
            bit_flip_events += events

    samples = _statevector_measurements._sample_batched_trajectory_states(
        state, circuit.n_qubits, generator=generator
    )
    for wire in range(circuit.n_qubits):
        observed, count = _apply_readout_error(
            samples[:, wire],
            wire,
            noise_model,
            generator=generator,
        )
        samples[:, wire] = observed
        readout_errors += count
    branch_counts: Counter[str] = Counter()
    branch_rows = tuple((index, values.tolist()) for index, values in branch_values)
    for shot_index in range(int(shots)):
        branch_counts[
            ",".join(
                f"{index}:{values[shot_index]}"
                for index, values in branch_rows
                if values[shot_index] >= 0
            )
        ] += 1
    return DynamicExecutionResult(
        samples=samples,
        classical_bits=classical,
        final_states=state,
        shots=int(shots),
        seed=seed,
        provider_metadata={
            "provider": "flagquantum",
            "device": str(circuit.device),
        },
        statistics={
            "batch_size": 1,
            "trajectory_count": int(shots),
            "measurement_count": measurement_count,
            "reset_count": reset_count,
            "conditional_applied_count": conditional_applied,
            "conditional_skipped_count": conditional_skipped,
            "branch_count": len(branch_counts),
            "branch_shots": dict(sorted(branch_counts.items())),
            "elapsed_seconds": perf_counter() - started,
            "gate_execution_strategy": "batched_statevector_kernel",
            "device": str(circuit.device),
            "seed": seed,
            "noise_model_identity": (
                None if noise_model is None else noise_model.identity
            ),
            "noise_channel_application_count": noise_channel_applications,
            "bit_flip_event_count": bit_flip_events,
            "readout_error_count": readout_errors,
        },
    )


def _require_nondifferentiable_parameters(circuit: DynamicCircuit) -> None:
    for instruction in circuit._instructions:
        if any(
            isinstance(value, torch.Tensor) and value.requires_grad
            for value in instruction.params.values()
        ):
            raise RuntimeError("dynamic trajectory execution is not differentiable")


def _use_batched_execution(
    circuit: DynamicCircuit,
    *,
    shots: int,
    strategy: str,
    max_batched_bytes: int,
    feedback_plan: DynamicFeedbackPlan | None,
) -> bool:
    element_size = torch.empty((), dtype=circuit.dtype).element_size()
    estimated_bytes = shots * (2**circuit.n_qubits) * element_size * 3
    batched_compatible = circuit.bsz == 1 and estimated_bytes <= max_batched_bytes
    if strategy == "batched" and not batched_compatible:
        reason = (
            "batch size must be one" if circuit.bsz != 1 else "memory budget exceeded"
        )
        raise ValueError(f"batched dynamic execution unavailable: {reason}")
    if feedback_plan is not None:
        return False
    return strategy == "batched" or (
        strategy == "auto" and shots >= 32 and batched_compatible
    )


def run_dynamic(
    circuit: DynamicCircuit,
    *,
    shots: int,
    seed: int | None = None,
    strategy: str = "auto",
    max_batched_bytes: int = 256 * 1024**2,
    noise_model: NoiseModel | None = None,
    _feedback_plan: DynamicFeedbackPlan | None = None,
) -> DynamicExecutionResult:
    """Execute dynamic shots using a reference or vectorized trajectory path."""

    if strategy not in {"auto", "trajectory", "batched"}:
        raise ValueError("strategy must be 'auto', 'trajectory', or 'batched'")
    if int(max_batched_bytes) <= 0:
        raise ValueError("max_batched_bytes must be positive")
    if not isinstance(circuit, DynamicCircuit):
        raise TypeError("run_dynamic requires an experimental DynamicCircuit")
    if int(shots) <= 0:
        raise ValueError("shots must be a positive integer")
    validate_classical_control(
        circuit._instructions,
        n_qubits=circuit.n_qubits,
    )
    _require_nondifferentiable_parameters(circuit)
    _validate_dynamic_noise(circuit, noise_model)
    if _feedback_plan is not None:
        if not isinstance(_feedback_plan, DynamicFeedbackPlan):
            raise TypeError("_feedback_plan must be a DynamicFeedbackPlan or None")
        if strategy == "batched":
            raise ValueError(
                "decoder feedback is available only with trajectory execution"
            )
        _validate_feedback_plan(circuit, _feedback_plan)

    if _use_batched_execution(
        circuit,
        shots=int(shots),
        strategy=strategy,
        max_batched_bytes=max_batched_bytes,
        feedback_plan=_feedback_plan,
    ):
        return _run_dynamic_batched(
            circuit,
            shots=int(shots),
            seed=seed,
            noise_model=noise_model,
        )
    return _run_dynamic_trajectory(
        circuit,
        shots=int(shots),
        seed=seed,
        noise_model=noise_model,
        feedback_plan=_feedback_plan,
    )


__all__ = ("run_dynamic",)
