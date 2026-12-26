"""Native forward tangents for sharded statevector expectations.

The sharded reverse executor already provides exact JVP values by contracting
reverse-mode gradient factors with an incoming parameter tangent.  This module
implements the forward-mode computation itself.

One local auxiliary qubit stores the infinitesimal part of every amplitude.
For a gate matrix ``U`` and its directional derivative ``U'``, the lifted gate

    [[U, 0],
     [U', U]]

acts on ``|0>|psi> + |1>|dpsi>``.  A final Hadamard on the auxiliary qubit
turns the required expectation ``2 Re <psi|O|dpsi>`` into a diagonal Z/ZZ
expectation.  The existing distributed forward sweep therefore performs the
entire primal/tangent pass without calling the reverse engine.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.schema import canonical_opcode
from flagquantum.core.runtime_config import get_runtime_config, runtime_config
from flagquantum.runtime.distributed.scope_state import (
    _collective_enabled,
    _collective_world_size,
)
from flagquantum.simulation.statevector.operations import _instruction_matrix

from .forward import _unwrapped_functorch_tensor
from .forward_executor import execute_torch_distributed_statevector
from .reverse_adjoint import _local_expectation_z_hamiltonian_and_weights
from .reverse_support import _bind_parameters


@contextmanager
def _plain_forward_tangent_dispatch() -> Iterator[None]:
    """Run the native engine below a first-order functorch JVP transform.

    ``autograd.Function.jvp`` executes with the JVP interpreter active, so
    ordinary tensor allocation produces wrapper tensors without storage.
    Triton launchers require real storages. Lowering the sole JVP interpreter
    computes the already-linear tangent as an ordinary eager execution; the
    custom Function wrapper restores the transform on return.
    """

    if not torch._C._are_functorch_transforms_active():
        yield
        return

    from torch._functorch.pyfunctorch import retrieve_current_functorch_interpreter

    interpreter = retrieve_current_functorch_interpreter()
    if getattr(interpreter.key(), "name", "") != "Jvp":
        raise NotImplementedError(
            "native statevector forward AD supports torch.func.jvp as its "
            "single active transform"
        )
    with interpreter.lower():
        if torch._C._are_functorch_transforms_active():
            raise NotImplementedError(
                "native statevector forward AD does not support nested "
                "functorch transforms"
            )
        yield


def _native_distributed_forward_tangent_enabled() -> bool:
    """Select the native forward sweep, retaining an explicit fallback."""

    value = os.getenv(
        "FQ_STATEVECTOR_FORWARD_TANGENT_ENGINE", "native"
    ).strip().lower()
    if value in {"adjoint", "adjoint_contraction", "reverse", "legacy"}:
        return False
    if value in {"native", "forward", "forward_sweep", ""}:
        return True
    raise ValueError(
        "FQ_STATEVECTOR_FORWARD_TANGENT_ENGINE must be one of "
        "'native', 'forward_sweep', 'adjoint', or 'adjoint_contraction'"
    )


def _dual_gate_matrix(
    matrix: torch.Tensor,
    tangent: torch.Tensor | None,
    *,
    zero: torch.Tensor,
) -> torch.Tensor:
    """Build ``[[U, 0], [U', U]]`` in auxiliary-first tensor order."""

    derivative = zero if tangent is None else tangent
    return torch.cat(
        (
            torch.cat((matrix, zero), dim=1),
            torch.cat((derivative, matrix), dim=1),
        ),
        dim=0,
    )


def _scalar_parameter(
    instruction: Instruction,
    name: str,
    *,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    value = instruction.params[name]
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=real_dtype).reshape(())
    return torch.tensor(value, dtype=real_dtype, device=device)


def _unit_phase(angle: torch.Tensor) -> torch.Tensor:
    complex_dtype = (
        torch.complex128 if angle.dtype == torch.float64 else torch.complex64
    )
    return torch.complex(torch.cos(angle), torch.sin(angle)).to(dtype=complex_dtype)


def _parameterized_gate_derivative(
    instruction: Instruction,
    primal: torch.Tensor,
    parameter_name: str,
) -> torch.Tensor:
    """Return the exact partial matrix derivative for one standard gate."""

    # A carried unitary is already concrete. Parameter slots on such an
    # instruction do not change the matrix applied by the runtime.
    if instruction.matrix is not None:
        return torch.zeros_like(primal)

    name = canonical_opcode(instruction.name)
    real_dtype = primal.real.dtype
    device = primal.device
    generators: dict[str, tuple[tuple[complex, ...], ...]] = {
        "rx": ((0, 1), (1, 0)),
        "ry": ((0, -1j), (1j, 0)),
        "rz": ((1, 0), (0, -1)),
        "rxx": (
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (0, 1, 0, 0),
            (1, 0, 0, 0),
        ),
        "ryy": (
            (0, 0, 0, -1),
            (0, 0, 1, 0),
            (0, 1, 0, 0),
            (-1, 0, 0, 0),
        ),
        "rzz": (
            (1, 0, 0, 0),
            (0, -1, 0, 0),
            (0, 0, -1, 0),
            (0, 0, 0, 1),
        ),
    }
    generator = generators.get(name)
    if generator is not None:
        if parameter_name != "theta":
            raise NotImplementedError(
                f"forward AD for {name!r} expected parameter 'theta', "
                f"received {parameter_name!r}"
            )
        tensor = torch.tensor(generator, dtype=primal.dtype, device=device)
        return (-0.5j) * (tensor @ primal)

    derivative = torch.zeros_like(primal)
    if name in {"phase", "u1"}:
        if parameter_name != "theta":
            raise NotImplementedError(
                f"forward AD for {name!r} expected parameter 'theta', "
                f"received {parameter_name!r}"
            )
        derivative[1, 1] = 1j * primal[1, 1]
        return derivative
    if name == "u2":
        if parameter_name == "phi":
            derivative[1, 0] = 1j * primal[1, 0]
            derivative[1, 1] = 1j * primal[1, 1]
            return derivative
        if parameter_name == "lbd":
            derivative[0, 1] = 1j * primal[0, 1]
            derivative[1, 1] = 1j * primal[1, 1]
            return derivative
        raise NotImplementedError(
            f"forward AD for 'u2' received unknown parameter {parameter_name!r}"
        )
    if name == "u3":
        if parameter_name == "phi":
            derivative[1, 0] = 1j * primal[1, 0]
            derivative[1, 1] = 1j * primal[1, 1]
            return derivative
        if parameter_name == "lbd":
            derivative[0, 1] = 1j * primal[0, 1]
            derivative[1, 1] = 1j * primal[1, 1]
            return derivative
        if parameter_name == "theta":
            theta = _scalar_parameter(
                instruction, "theta", real_dtype=real_dtype, device=device
            )
            phi = _scalar_parameter(
                instruction, "phi", real_dtype=real_dtype, device=device
            )
            lbd = _scalar_parameter(
                instruction, "lbd", real_dtype=real_dtype, device=device
            )
            cos_half = torch.cos(theta / 2)
            sin_half = torch.sin(theta / 2)
            phase_phi = _unit_phase(phi)
            phase_lbd = _unit_phase(lbd)
            derivative[0, 0] = -0.5 * sin_half
            derivative[0, 1] = -0.5 * phase_lbd * cos_half
            derivative[1, 0] = 0.5 * phase_phi * cos_half
            derivative[1, 1] = -0.5 * phase_phi * phase_lbd * sin_half
            return derivative
        raise NotImplementedError(
            f"forward AD for 'u3' received unknown parameter {parameter_name!r}"
        )
    controlled_generators = {
        "crx": ((0, 1), (1, 0)),
        "cry": ((0, -1j), (1j, 0)),
        "crz": ((1, 0), (0, -1)),
    }
    controlled_generator = controlled_generators.get(name)
    if controlled_generator is not None:
        if parameter_name != "theta":
            raise NotImplementedError(
                f"forward AD for {name!r} expected parameter 'theta', "
                f"received {parameter_name!r}"
            )
        tensor = torch.tensor(
            controlled_generator,
            dtype=primal.dtype,
            device=device,
        )
        derivative[2:, 2:] = (-0.5j) * (tensor @ primal[2:, 2:])
        return derivative
    if name == "cphase":
        if parameter_name != "theta":
            raise NotImplementedError(
                "forward AD for 'cphase' expected parameter 'theta', "
                f"received {parameter_name!r}"
            )
        derivative[3, 3] = 1j * primal[3, 3]
        return derivative
    raise NotImplementedError(
        f"sharded statevector forward AD does not define a matrix derivative "
        f"for gate {name!r} parameter {parameter_name!r}"
    )


def _lifted_parameter_circuit(
    ir: CircuitIR,
    slots: Sequence[tuple[int, str, int]],
    parameters: Sequence[torch.Tensor],
    tangents: Sequence[torch.Tensor | None],
    *,
    device: torch.device,
    state_dtype: torch.dtype,
) -> CircuitIR:
    """Lift every gate and its parameter tangent onto an auxiliary qubit."""

    if len(parameters) != len(tangents):
        raise RuntimeError(
            "sharded statevector forward tangent received an unexpected tangent "
            f"count: {len(tangents)} for {len(parameters)} parameters"
        )
    for parameter, tangent in zip(parameters, tangents, strict=True):
        if tangent is None:
            continue
        if parameter.is_complex() or tangent.is_complex():
            raise NotImplementedError(
                "sharded statevector forward AD currently requires real parameters"
            )

    slots_by_instruction: dict[int, list[tuple[str, int]]] = {}
    for instruction_index, parameter_name, parameter_index in slots:
        slots_by_instruction.setdefault(instruction_index, []).append(
            (parameter_name, parameter_index)
        )

    bound = _bind_parameters(
        ir,
        slots,
        tuple(parameter.detach() for parameter in parameters),
        validate=False,
    )
    precision = get_runtime_config().with_overrides(
        complex_dtype=str(state_dtype).removeprefix("torch.")
    )
    instructions: list[Instruction] = []
    with runtime_config(precision):
        for index, instruction in enumerate(bound.instructions):
            active_slots = [
                (parameter_name, parameter_index)
                for parameter_name, parameter_index in slots_by_instruction.get(
                    index, ()
                )
                if tangents[parameter_index] is not None
            ]
            shifted_wires = tuple(int(wire) + 1 for wire in instruction.wires)
            if not active_slots:
                instructions.append(
                    replace(instruction, wires=shifted_wires)
                )
                continue
            primal = _instruction_matrix(
                instruction,
                device=device,
                dtype=state_dtype,
            )
            zero = torch.zeros_like(primal)
            tangent = torch.zeros_like(primal)
            active_indices = {parameter_index for _, parameter_index in active_slots}
            if len(active_indices) != 0:
                for parameter_index in active_indices:
                    if parameters[parameter_index].numel() != 1:
                        raise ValueError(
                            "sharded statevector forward AD currently expects scalar "
                            "gate parameters"
                        )
            for parameter_name, parameter_index in active_slots:
                parameter_tangent = tangents[parameter_index]
                assert parameter_tangent is not None
                derivative = _parameterized_gate_derivative(
                    instruction,
                    primal,
                    parameter_name,
                )
                tangent = tangent + derivative * parameter_tangent.detach().to(
                    device=device,
                    dtype=primal.real.dtype,
                )
            tangent = tangent.to(device=device, dtype=state_dtype).contiguous()
            dual = _dual_gate_matrix(primal, tangent, zero=zero)
            instructions.append(
                Instruction(
                    name="forward_tangent_gate",
                    wires=(0,) + shifted_wires,
                    matrix=dual,
                    metadata={
                        "source_instruction": index,
                        "source_opcode": instruction.name,
                    },
                )
            )

    hadamard = torch.tensor(
        [[1, 1], [1, -1]],
        dtype=state_dtype,
        device=device,
    ) / math.sqrt(2.0)
    instructions.append(
        Instruction(
            name="forward_tangent_auxiliary_h",
            wires=(0,),
            matrix=hadamard,
        )
    )
    return replace(
        ir,
        n_wires=ir.n_wires + 1,
        instructions=tuple(instructions),
        observables=(),
        measurements=(),
        metadata={
            **ir.metadata,
            "statevector_forward_tangent": "axis_auxiliary_duals_v1",
        },
    )


def execute_torch_distributed_statevector_forward_tangent(
    ir: CircuitIR,
    slots: Sequence[tuple[int, str, int]],
    parameters: Sequence[torch.Tensor],
    tangents: Sequence[torch.Tensor | None],
    *,
    observable_terms: Sequence[tuple[float, Sequence[int]]],
    device: torch.device,
    state_dtype: torch.dtype,
    process_group: Any | None,
) -> torch.Tensor:
    """Return the exact first-order JVP of a sharded Z/ZZ expectation."""

    with _plain_forward_tangent_dispatch():
        parameters = tuple(
            _unwrapped_functorch_tensor(parameter) for parameter in parameters
        )
        tangents = tuple(
            None
            if tangent is None
            else _unwrapped_functorch_tensor(tangent)
            for tangent in tangents
        )
        return _execute_torch_distributed_statevector_forward_tangent(
            ir,
            slots,
            parameters,
            tangents,
            observable_terms=observable_terms,
            device=device,
            state_dtype=state_dtype,
            process_group=process_group,
        )


def _execute_torch_distributed_statevector_forward_tangent(
    ir: CircuitIR,
    slots: Sequence[tuple[int, str, int]],
    parameters: Sequence[torch.Tensor],
    tangents: Sequence[torch.Tensor | None],
    *,
    observable_terms: Sequence[tuple[float, Sequence[int]]],
    device: torch.device,
    state_dtype: torch.dtype,
    process_group: Any | None,
) -> torch.Tensor:
    """Run the native forward tangent after leaving functorch dispatch."""

    real_dtype = (
        torch.float64 if state_dtype == torch.complex128 else torch.float32
    )
    present_tangents = [tangent for tangent in tangents if tangent is not None]
    if not present_tangents or not any(
        bool(torch.count_nonzero(tangent).item()) for tangent in present_tangents
    ):
        return torch.zeros((), dtype=real_dtype, device=device)

    lifted = _lifted_parameter_circuit(
        ir,
        slots,
        parameters,
        tangents,
        device=device,
        state_dtype=state_dtype,
    )
    result = execute_torch_distributed_statevector(
        lifted,
        device=device,
        dtype=state_dtype,
        process_group=process_group,
        fuse_cross_shard_gates=False,
        persistent_qubit_layout=False,
    )
    mapping = result.logical_to_physical_qubits
    auxiliary = mapping[0]
    lifted_terms = tuple(
        (
            float(coefficient),
            (auxiliary, *(mapping[int(qubit) + 1] for qubit in qubits)),
        )
        for coefficient, qubits in observable_terms
    )
    value, _ = _local_expectation_z_hamiltonian_and_weights(
        result.shard_state,
        plan=result.plan,
        n_wires=lifted.n_wires,
        terms=lifted_terms,
    )
    if (
        _collective_enabled(process_group)
        and _collective_world_size(process_group) > 1
    ):
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=process_group)
    return value


__all__ = (
    "_native_distributed_forward_tangent_enabled",
    "execute_torch_distributed_statevector_forward_tangent",
)
