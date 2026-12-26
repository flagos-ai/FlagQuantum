"""Opt-in CUDA-graph-cached Triton quantum natural-gradient plan."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, cast

import torch

from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.gradients import _validated_parameter_tensor

from .qng import (
    CircuitBuilder,
    QuantumNaturalGradientResult,
    _validated_gradient,
)

_ROTATIONS = ("rx", "ry", "rz", "rxx", "ryy", "rzz")
_STATIC_GATES = ("h", "x", "z", "cx")


@dataclass(frozen=True)
class GateSpec:
    name: str
    qubits: tuple[int, ...]
    parameter: int | None = None
    scale: float = 1.0
    angle: float | None = None


def _rotation_pauli(name: str) -> torch.Tensor:
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.gate_matrix import gate_matrix

    theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    wires = (0,) if name in ("rx", "ry", "rz") else (0, 1)

    def unit(value: torch.Tensor) -> torch.Tensor:
        instruction = Instruction(name, wires, {"theta": value})
        return gate_matrix(instruction, bsz=1, device="cpu", dtype=torch.complex128)[0]

    base = unit(theta)
    real = torch.autograd.functional.jacobian(  # type: ignore[no-untyped-call]
        lambda value: unit(value).real.reshape(-1), theta, vectorize=True
    )
    imag = torch.autograd.functional.jacobian(  # type: ignore[no-untyped-call]
        lambda value: unit(value).imag.reshape(-1), theta, vectorize=True
    )
    derivative = torch.complex(real, imag).reshape(base.shape)
    return (2 * (1j * derivative)).detach()


@lru_cache(maxsize=None)
def _rotation_combo(
    name: str, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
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
    return math.cos(angle * 0.5) * _identity_matrix(width, dtype, device) + math.sin(
        angle * 0.5
    ) * _rotation_combo(name, dtype, device)


@lru_cache(maxsize=None)
def _static_matrix(name: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.gate_matrix import gate_matrix

    wires = (0, 1) if name == "cx" else (0,)
    matrix = gate_matrix(Instruction(name, wires), bsz=1, device=device, dtype=dtype)
    return matrix[0] if matrix.ndim == 3 else matrix


def _derive_gate_plan(
    circuit_builder: CircuitBuilder, parameters: torch.Tensor
) -> tuple[tuple[GateSpec, ...], int, torch.dtype]:
    """Derive a parameter-aware gate plan by autograd-tracing circuit angles."""

    from flagquantum.errors import CapabilityError

    with torch.enable_grad():
        template = parameters.detach().clone().requires_grad_(True)
        circuit = circuit_builder(template)
        instructions = tuple(circuit.to_ir())
        count = parameters.numel()
        plan: list[GateSpec] = []
        theta0: list[float | None] = []
        used: set[int] = set()
        for instruction in instructions:
            theta = instruction.params.get("theta") if instruction.params else None
            if theta is None:
                if instruction.name not in _STATIC_GATES:
                    raise CapabilityError(
                        f"QNG cannot execute static gate {instruction.name!r}"
                    )
                plan.append(GateSpec(instruction.name, tuple(instruction.wires)))
                theta0.append(None)
                continue
            if isinstance(theta, torch.Tensor) and theta.requires_grad:
                if instruction.name not in _ROTATIONS:
                    raise CapabilityError(
                        "QNG supports only rx/ry/rz/rxx/ryy/rzz rotations"
                    )
                gradient = torch.autograd.grad(
                    theta, template, retain_graph=True, allow_unused=True
                )[0]
                if gradient is None:
                    raise CapabilityError("gate angle is disconnected from parameters")
                flat = gradient.reshape(-1)
                indices = (flat != 0).nonzero().flatten()
                if indices.numel() != 1:
                    raise CapabilityError(
                        "QNG requires each gate angle to depend on exactly one parameter"
                    )
                index = int(indices[0])
                used.add(index)
                plan.append(
                    GateSpec(
                        instruction.name,
                        tuple(instruction.wires),
                        parameter=index,
                        scale=float(flat[index]),
                    )
                )
                theta0.append(float(theta.detach()))
            else:
                if instruction.name in _ROTATIONS:
                    angle = float(
                        theta.detach() if isinstance(theta, torch.Tensor) else theta
                    )
                    plan.append(
                        GateSpec(
                            instruction.name, tuple(instruction.wires), angle=angle
                        )
                    )
                    theta0.append(angle)
                elif instruction.name in _STATIC_GATES:
                    plan.append(GateSpec(instruction.name, tuple(instruction.wires)))
                    theta0.append(None)
                else:
                    raise CapabilityError(
                        f"QNG cannot execute gate {instruction.name!r}"
                    )
        missing = sorted(set(range(count)) - used)
        if missing:
            raise CapabilityError(
                f"QNG found no parameterized gate for parameter(s) {missing}"
            )

        # Reject nonlinear angle maps: the derived scale is only valid if the
        # gate angle changes affinely with the original parameter.
        delta = 0.137
        shifted = template.detach() + delta
        with torch.no_grad():
            shifted_instructions = tuple(circuit_builder(shifted).to_ir())
        if len(shifted_instructions) != len(instructions):
            raise CapabilityError(
                "QNG requires a circuit structure independent of parameter values"
            )
        for index, (spec, before, after) in enumerate(
            zip(plan, instructions, shifted_instructions, strict=True)
        ):
            if before.name != after.name or tuple(before.wires) != tuple(after.wires):
                raise CapabilityError(
                    "QNG requires a parameter-static circuit structure"
                )
            theta_after = after.params.get("theta") if after.params else None
            if spec.parameter is not None:
                if theta_after is None:
                    raise CapabilityError(
                        "QNG requires gate angles to remain present when shifted"
                    )
                after_value = float(
                    theta_after.detach()
                    if isinstance(theta_after, torch.Tensor)
                    else theta_after
                )
                base_angle = theta0[index]
                if base_angle is None:
                    raise CapabilityError(
                        "QNG lost the base angle for a parameterized gate"
                    )
                actual = after_value - base_angle
                expected = spec.scale * delta
                if not math.isclose(actual, expected, rel_tol=1e-4, abs_tol=1e-5):
                    raise CapabilityError(
                        "QNG requires affine gate angles; nonlinear angle dependence is unsupported"
                    )
            elif spec.angle is not None:
                if theta_after is None:
                    raise CapabilityError(
                        "QNG requires gate angles to remain present when shifted"
                    )
                actual = float(
                    theta_after.detach()
                    if isinstance(theta_after, torch.Tensor)
                    else theta_after
                )
                if not math.isclose(actual, spec.angle, rel_tol=1e-5, abs_tol=1e-6):
                    raise CapabilityError(
                        "static rotation angle changed with parameters"
                    )

        dtype = circuit.dtype
        if dtype not in (torch.complex64, torch.complex128):
            raise CapabilityError("QNG requires a complex64 or complex128 circuit")
        return tuple(plan), int(circuit.n_qubits), dtype


def _block_metric(
    state: torch.Tensor, tangents: torch.Tensor, block: int
) -> torch.Tensor:
    connection = state.conj() @ tangents.T
    metric = (
        tangents.conj() @ tangents.T - torch.outer(connection.conj(), connection)
    ).real
    metric = 0.5 * (metric + metric.T)
    if block < metric.shape[0]:
        groups = torch.arange(metric.shape[0], device=metric.device) // block
        metric = metric * (groups[:, None] == groups[None, :])
    return metric


class QNG:
    """Stateful, opt-in fused Triton QNG plan with CUDA-graph replay.

    Construct once for a fixed-shape pure-state circuit; call :meth:`metric` or
    :meth:`step` repeatedly with the same parameter shape and device. The gate
    plan is derived by autograd-tracing gate angles at construction time; every
    parameterized gate angle must depend affinely on exactly one parameter.
    """

    def __init__(
        self,
        circuit_builder: CircuitBuilder,
        parameters: torch.Tensor,
        *,
        damping: float = 1e-3,
        block_size: int | None = None,
        use_cuda_graph: bool = True,
    ):
        if not callable(circuit_builder):
            raise TypeError("circuit_builder must be callable")
        validated = _validated_parameter_tensor(parameters)
        if not validated.is_cuda:
            raise CapabilityError("QNG requires CUDA parameters")
        if validated.dtype not in (torch.float32, torch.float64):
            raise CapabilityError("QNG requires float32 or float64 parameters")
        if isinstance(damping, bool) or not isinstance(damping, (int, float)):
            raise TypeError("damping must be a finite non-negative number")
        if not math.isfinite(float(damping)) or damping < 0:
            raise ValueError("damping must be a finite non-negative number")
        if block_size is not None and (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer or None")
        try:
            import triton  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise CapabilityError(f"optional Triton is unavailable: {exc}") from exc
        self.circuit_builder = circuit_builder
        self._shape = tuple(validated.shape)
        self._count = validated.numel()
        self._device = validated.device
        self.damping = float(damping)
        self.block_size = block_size
        self._gates, self.qubits, self.dtype = _derive_gate_plan(
            circuit_builder, validated
        )
        self._use_cuda_graph = bool(use_cuda_graph)
        self._graph: Any | None = None
        self._graph_parameters: torch.Tensor | None = None
        self._graph_warmed = False

    def _forward_tangent(
        self, parameters: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from flagquantum.simulation.kernels.triton.statevector._qng_forward_tangent import (
            fused_1q,
            fused_2q,
            static_1q,
            static_2q,
        )
        from flagquantum.simulation.kernels.triton.statevector.batched_matrix import (
            apply as batched_apply,
        )

        parameters = parameters.detach()
        dtype = self.dtype
        real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        device = self._device
        count = self._count
        dimension = 1 << self.qubits
        state = torch.zeros((count + 1, dimension), dtype=dtype, device=device)
        state[0, 0] = torch.ones((), dtype=dtype, device=device)
        real_parameters = parameters.to(dtype=real_dtype).reshape(-1)
        scales = {entry.scale for entry in self._gates if entry.parameter is not None}
        cos_by_scale = {
            scale: torch.cos(real_parameters * scale * 0.5) for scale in scales
        }
        sin_by_scale = {
            scale: torch.sin(real_parameters * scale * 0.5) for scale in scales
        }
        for entry in self._gates:
            bits = tuple(self.qubits - 1 - wire for wire in entry.qubits)
            width = 1 << len(entry.qubits)
            if entry.parameter is None:
                matrix = (
                    _static_rotation_matrix(
                        entry.name, float(entry.angle), dtype, device
                    )
                    if entry.angle is not None
                    else _static_matrix(entry.name, dtype, device).to(device=device)
                )
                if dtype == torch.complex64:
                    if len(entry.qubits) == 1:
                        state = static_1q(state, matrix, bits[0])
                    else:
                        state = static_2q(state, matrix, bits[0], bits[1])
                else:
                    matrices = (
                        matrix.unsqueeze(0).expand(count + 1, width, width).contiguous()
                    )
                    state = cast(
                        torch.Tensor,
                        batched_apply(state, matrices, bit_positions=bits),
                    )
                continue
            identity = _identity_matrix(width, dtype, device)
            combo = _rotation_combo(entry.name, dtype, device)
            cosine = cos_by_scale[entry.scale][entry.parameter]
            sine = sin_by_scale[entry.scale][entry.parameter]
            if dtype == torch.complex64:
                if len(entry.qubits) == 1:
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
            updated = cast(
                torch.Tensor,
                batched_apply(state, matrices, bit_positions=bits),
            )
            differential = cast(
                torch.Tensor,
                batched_apply(primal, derivative.unsqueeze(0), bit_positions=bits),
            )[0]
            updated[entry.parameter + 1] = updated[entry.parameter + 1] + differential
            state = updated
        return state[0], state[1:]

    def _triton_tangent(
        self, parameters: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._use_cuda_graph:
            return self._forward_tangent(parameters)

        def execute() -> torch.Tensor:
            assert self._graph_parameters is not None
            state, tangents = self._forward_tangent(self._graph_parameters)
            return torch.cat((state.unsqueeze(0), tangents), dim=0)

        if self._graph is None:
            value = self._forward_tangent(parameters)
            if not self._graph_warmed:
                self._graph_warmed = True
                self._graph_parameters = parameters.detach().clone()
                return value
            assert self._graph_parameters is not None
            self._graph_parameters.copy_(parameters.detach())
            from flagquantum.compute.local.pytorch import capture_cuda_graph

            graph = capture_cuda_graph(
                self._device, (self._graph_parameters,), execute, warmed=True
            )
            if graph is None:
                self._use_cuda_graph = False
                return self._forward_tangent(parameters)
            self._graph = graph
            output = graph.replay(upload=(self._graph_parameters, parameters.detach()))
            return output[0], output[1:]
        assert self._graph_parameters is not None
        output = self._graph.replay(
            upload=(self._graph_parameters, parameters.detach())
        )
        return output[0], output[1:]

    def _metric_flat(self, parameters: torch.Tensor) -> torch.Tensor:
        state, tangents = self._triton_tangent(parameters)
        block = self.block_size if self.block_size is not None else self._count
        return _block_metric(state, tangents, block)

    def metric(self, parameters: torch.Tensor) -> torch.Tensor:
        """Return the Fubini-Study metric at ``parameters`` (shape ``*shape,*shape``)."""

        validated = _validated_parameter_tensor(parameters)
        if tuple(validated.shape) != self._shape or validated.device != self._device:
            raise ValidationError(
                "QNG parameters must keep the construction shape and device"
            )
        metric = self._metric_flat(validated)
        return metric.reshape(*self._shape, *self._shape)

    def direction(
        self, parameters: torch.Tensor, gradient: torch.Tensor
    ) -> QuantumNaturalGradientResult:
        """Return the metric and damped natural-gradient direction at ``parameters``."""

        validated = _validated_parameter_tensor(parameters)
        if tuple(validated.shape) != self._shape or validated.device != self._device:
            raise ValidationError(
                "QNG parameters must keep the construction shape and device"
            )
        validated_gradient = _validated_gradient(gradient, validated)
        metric = self._metric_flat(validated)
        width = self._count
        gradient_flat = validated_gradient.reshape(-1).to(
            device=metric.device, dtype=metric.dtype
        )
        system = metric + self.damping * torch.eye(
            width, dtype=metric.dtype, device=metric.device
        )
        direction = torch.linalg.solve(system, gradient_flat).to(
            device=validated_gradient.device, dtype=validated_gradient.dtype
        )
        return QuantumNaturalGradientResult(
            metric=metric.reshape(*self._shape, *self._shape),
            direction=direction.reshape(self._shape),
            gradient=validated_gradient,
            damping=self.damping,
            block_size=self.block_size,
        )


__all__ = ("GateSpec", "QNG")
