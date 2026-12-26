"""Generic batched forward-tangent QNG driver on the Triton statevector path."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

from benchmarks.qng_ansatz_suite import AnsatzWorkload, _qaoa_edges, _random_recipe

_STATIC = ("h", "x", "z", "cx")
_ROTATIONS = ("rx", "ry", "rz", "rxx", "ryy", "rzz")


@dataclass(frozen=True)
class GateSpec:
    name: str
    wires: tuple[int, ...]
    parameter: int | None = None
    scale: float = 1.0
    angle: float | None = None


def gate_plan(workload: AnsatzWorkload) -> tuple[GateSpec, ...]:
    """Enumerate the suite circuit as parameter-aware gate calls."""

    n = workload.qubits
    plan: list[GateSpec] = []
    if workload.family == "hva":
        for left in range(0, n - 1, 2):
            plan.extend(
                (
                    GateSpec("x", (left + 1,)),
                    GateSpec("h", (left,)),
                    GateSpec("cx", (left, left + 1)),
                    GateSpec("z", (left,)),
                )
            )
        variant = workload.variant or "bond_resolved_phase"
        if variant == "shared_parity":
            for layer in range(workload.depth):
                offset = 6 * layer
                for axis, name in enumerate(("rxx", "ryy", "rzz")):
                    for parity in (0, 1):
                        parameter = offset + 2 * axis + parity
                        for left in range(parity, n - 1, 2):
                            plan.append(GateSpec(name, (left, left + 1), parameter))
            return tuple(plan)
        if variant != "bond_resolved_phase":
            raise ValueError(f"unknown HVA parameterization {variant!r}")
        per_layer = 3 * (n - 1) + n
        for layer in range(workload.depth):
            offset = layer * per_layer
            for axis, name in enumerate(("rxx", "ryy", "rzz")):
                for left in range(n - 1):
                    plan.append(
                        GateSpec(
                            name,
                            (left, left + 1),
                            offset + axis * (n - 1) + left,
                        )
                    )
            for qubit in range(n):
                plan.append(GateSpec("rz", (qubit,), offset + 3 * (n - 1) + qubit))
        return tuple(plan)
    if workload.family == "hea":
        cursor = 0
        for _layer in range(workload.depth):
            for qubit in range(n):
                for rotation in ("ry", "rz"):
                    plan.append(GateSpec(rotation, (qubit,), cursor))
                    cursor += 1
            for qubit in range(n - 1):
                plan.append(GateSpec("cx", (qubit, qubit + 1)))
            if (workload.variant or "linear") == "circular" and n > 2:
                plan.append(GateSpec("cx", (n - 1, 0)))
        return tuple(plan)
    if workload.family == "qaoa":
        for qubit in range(n):
            plan.append(GateSpec("h", (qubit,)))
        for layer in range(workload.depth):
            for src, dst in _qaoa_edges(n, workload.variant):
                plan.append(GateSpec("rzz", (src, dst), layer, 2.0))
            for qubit in range(n):
                plan.append(GateSpec("rx", (qubit,), workload.depth + layer, 2.0))
        return tuple(plan)
    if workload.family == "random":
        recipe, _count = _random_recipe(n, workload.depth)
        for name, wires, index in recipe:
            plan.append(GateSpec(name, wires, index))
        return tuple(plan)
    if workload.family == "uccsd":
        from flagquantum.algorithms.chemistry import (
            _double_excitation_sequence,
            _single_excitation_sequence,
            uccsd_excitations,
        )

        excitations = uccsd_excitations(workload.n_electrons, n)
        for orbital in excitations.reference_occupation:
            plan.append(GateSpec("x", (orbital,)))
        for factor_index, factor in enumerate(excitations.factors):
            if len(factor) == 2:
                sequence = _single_excitation_sequence(factor[0], factor[1])
                scale = 0.5
            else:
                occupied, virtual = factor[:2], factor[2:]
                sign = (
                    1.0
                    if (occupied[0] < occupied[1]) == (virtual[0] < virtual[1])
                    else -1.0
                )
                sequence = _double_excitation_sequence(
                    *sorted(occupied), *sorted(virtual)
                )
                scale = 0.125 * sign
            for opcode, wire, argument in sequence:
                if opcode == "h":
                    plan.append(GateSpec("h", (wire,)))
                elif opcode == "cx":
                    plan.append(GateSpec("cx", (wire, int(argument))))
                elif opcode == "rx":
                    plan.append(GateSpec("rx", (wire,), angle=float(argument)))
                elif opcode == "rz":
                    plan.append(GateSpec("rz", (wire,), factor_index, scale * argument))
                else:
                    raise ValueError(f"unsupported UCCSD sequence opcode {opcode!r}")
        return tuple(plan)
    raise ValueError(f"unknown ansatz family {workload.family!r}")


@lru_cache(maxsize=None)
def _rotation_pauli(name: str) -> torch.Tensor:
    """Return P with U(theta) = cos(theta/2) I - i sin(theta/2) P."""

    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.gate_matrix import gate_matrix

    theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    wires = (0,) if name in ("rx", "ry", "rz") else (0, 1)

    def unit(value: torch.Tensor) -> torch.Tensor:
        instruction = Instruction(name, wires, {"theta": value})
        return gate_matrix(instruction, bsz=1, device="cpu", dtype=torch.complex128)[0]

    base = unit(theta)
    real = torch.autograd.functional.jacobian(
        lambda value: unit(value).real.reshape(-1), theta, vectorize=True
    )
    imag = torch.autograd.functional.jacobian(
        lambda value: unit(value).imag.reshape(-1), theta, vectorize=True
    )
    derivative = torch.complex(real, imag).reshape(base.shape)
    return (2 * (1j * derivative)).detach()


@lru_cache(maxsize=None)
def _rotation_combo(
    name: str, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return -i P so that U = cos(theta/2) I + sin(theta/2) (-i P)."""

    return (-1j * _rotation_pauli(name)).to(device=device, dtype=dtype)


@lru_cache(maxsize=None)
def _identity_matrix(
    width: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    return torch.eye(width, dtype=dtype, device=device)


@lru_cache(maxsize=None)
def _static_rotation_matrix(
    name: str, angle: float, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    width = 2 if name in ("rx", "ry", "rz") else 4
    identity = _identity_matrix(width, dtype, device)
    combo = _rotation_combo(name, dtype, device)
    return math.cos(angle * 0.5) * identity + math.sin(angle * 0.5) * combo


@lru_cache(maxsize=None)
def _static_matrix(name: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.gate_matrix import gate_matrix

    wires = (0, 1) if name == "cx" else (0,)
    matrix = gate_matrix(Instruction(name, wires), bsz=1, device=device, dtype=dtype)
    return matrix[0] if matrix.ndim == 3 else matrix


def _identity_for(name: str) -> torch.Tensor:
    return torch.eye(2 if name in ("rx", "ry", "rz", "h", "x", "z") else 4)


def batched_forward_tangent(
    workload: AnsatzWorkload, parameters: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one state and all parameter-row tangents via batched Triton lanes."""

    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import (
        apply as batched_apply,
    )

    if not parameters.is_cuda or workload.device != "cuda":
        raise ValueError("batched forward tangents require CUDA")
    parameters = parameters.detach()
    dtype = torch.complex128 if workload.precision == "complex128" else torch.complex64
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    device = parameters.device
    plan = gate_plan(workload)
    count = workload.count
    dimension = 1 << workload.qubits
    state = torch.zeros((count + 1, dimension), dtype=dtype, device=device)
    state[0, 0] = torch.ones((), dtype=dtype, device=device)
    real_parameters = parameters.to(dtype=real_dtype)
    scales = {entry.scale for entry in plan if entry.parameter is not None}
    cos_by_scale = {scale: torch.cos(real_parameters * scale * 0.5) for scale in scales}
    sin_by_scale = {scale: torch.sin(real_parameters * scale * 0.5) for scale in scales}

    for entry in plan:
        bits = tuple(workload.qubits - 1 - wire for wire in entry.wires)
        width = 1 << len(entry.wires)
        if entry.parameter is None:
            if entry.name in _ROTATIONS:
                if entry.angle is None:
                    raise ValueError(f"static rotation {entry.name!r} needs an angle")
                matrix = _static_rotation_matrix(
                    entry.name, float(entry.angle), dtype, device
                )
            else:
                matrix = _static_matrix(entry.name, dtype, device).to(device=device)
            if dtype == torch.complex64:
                from benchmarks.qng_batched_triton_kernels import static_1q, static_2q

                if len(entry.wires) == 1:
                    state = static_1q(state, matrix, bits[0])
                else:
                    state = static_2q(state, matrix, bits[0], bits[1])
                continue
            matrices = matrix.unsqueeze(0).expand(count + 1, width, width).contiguous()
            state = batched_apply(state, matrices, bit_positions=bits)
            continue

        identity = _identity_matrix(width, dtype, device)
        combo = _rotation_combo(entry.name, dtype, device)
        cosine = cos_by_scale[entry.scale][entry.parameter]
        sine = sin_by_scale[entry.scale][entry.parameter]
        if dtype == torch.complex64:
            from benchmarks.qng_batched_triton_kernels import fused_1q, fused_2q

            if len(entry.wires) == 1:
                state = fused_1q(
                    state,
                    cosine,
                    sine,
                    combo,
                    entry.parameter + 1,
                    entry.scale,
                    bits[0],
                )
            else:
                state = fused_2q(
                    state,
                    cosine,
                    sine,
                    combo,
                    entry.parameter + 1,
                    entry.scale,
                    bits[0],
                    bits[1],
                )
            continue
        unitary = cosine * identity + sine * combo
        derivative = (-0.5 * sine) * identity + (0.5 * cosine) * combo
        if entry.scale != 1.0:
            derivative = derivative * entry.scale
        matrices = unitary.unsqueeze(0).expand(count + 1, width, width).contiguous()
        primal = state[0:1]
        updated = batched_apply(state, matrices, bit_positions=bits)
        differential = batched_apply(
            primal, derivative.unsqueeze(0), bit_positions=bits
        )[0]
        updated[entry.parameter + 1] = updated[entry.parameter + 1] + differential
        state = updated

    return state[0], state[1:]


__all__ = ("GateSpec", "batched_forward_tangent", "gate_plan")
