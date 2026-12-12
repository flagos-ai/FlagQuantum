"""Exact double-precision RY derivatives in the interleaved complex layout."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol, cast

import torch

from flagquantum.core.operators.schema import canonical_opcode
from flagquantum.simulation.kernels.catalog import (
    KERNEL_DEVICES,
    KernelImplementation,
    KernelRequest,
    match_kernel_implementations,
)
from flagquantum.simulation.kernels.dispatch import (
    _find_cataloged_kernel,
    _load_cataloged_kernel,
    _load_cataloged_tensor_kernel,
)

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import Instruction

    from ...circuit import Circuit
    from .local import _StatevectorWorkspace


class _Context(Protocol):
    qubit: int
    n_qubits: int

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, ...]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


@lru_cache(maxsize=32)
def _fp64_kernel_implementation(
    device_type: str, dtype: torch.dtype, backward: bool = False
) -> KernelImplementation | None:
    if device_type not in KERNEL_DEVICES:
        return None
    request = KernelRequest(
        semantic_id=(
            "gradient.vjp.ry.local" if backward else "statevector.apply.ry.local"
        ),
        device=device_type,
        dtype=str(dtype).removeprefix("torch."),
        layout="flat_statevector",
        direction="vjp" if backward else "forward",
        addressing=("local",),
        providers=("triton",),
    )
    return _find_cataloged_kernel(
        match_kernel_implementations(request),
        "FQKI-TRITON-GR-090-A" if backward else "FQKI-TRITON-SV-090-A",
    )


def _apply_real_ry(
    state: torch.Tensor, matrix: torch.Tensor, qubit: int, n_qubits: int
) -> torch.Tensor:
    """Apply the real RY matrix to both float64 components of complex128."""
    if (
        not torch.is_grad_enabled()
        and (
            implementation := _fp64_kernel_implementation(
                state.device.type, state.dtype
            )
        )
        is not None
    ):
        forward = _load_cataloged_tensor_kernel(implementation)

        return forward(state, matrix.reshape(-1, 2, 2), qubit, n_qubits)
    batch = state.shape[0]
    values = torch.view_as_real(state.resolve_conj()).reshape(
        batch, 1 << qubit, 2, 1 << (n_qubits - qubit - 1), 2
    )
    low, high = values[:, :, 0], values[:, :, 1]
    entries = matrix.real.reshape(-1, 2, 2)
    a = entries[:, 0, 0].reshape(-1, 1, 1, 1)
    b = entries[:, 0, 1].reshape(-1, 1, 1, 1)
    c = entries[:, 1, 0].reshape(-1, 1, 1, 1)
    d = entries[:, 1, 1].reshape(-1, 1, 1, 1)
    if torch.is_grad_enabled():
        result = torch.stack((a * low + b * high, c * low + d * high), dim=2)
    else:
        result = torch.empty_like(values)
        out_low, out_high = result[:, :, 0], result[:, :, 1]
        torch.mul(a, low, out=out_low)
        out_low.addcmul_(high, b)
        torch.mul(c, low, out=out_high)
        out_high.addcmul_(high, d)
    return torch.view_as_complex(result.reshape(batch, -1, 2))


class _RYRotation(torch.autograd.Function):
    """Differentiate RY directly instead of constructing four matrix gradients."""

    @staticmethod
    def forward(
        ctx: _Context,
        state: torch.Tensor,
        parameters: torch.Tensor,
        matrix: torch.Tensor,
        qubit: int,
        n_qubits: int,
    ) -> torch.Tensor:
        result = _apply_real_ry(state, matrix, qubit, n_qubits)
        ctx.save_for_backward(result, parameters)
        ctx.qubit, ctx.n_qubits = qubit, n_qubits
        return result

    @staticmethod
    def backward(
        ctx: _Context, gradient: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        output, parameters = ctx.saved_tensors
        qubit, n_qubits = ctx.qubit, ctx.n_qubits
        state_gradient = parameter_gradient = None
        if (
            not torch.is_grad_enabled()
            and (
                implementation := _fp64_kernel_implementation(
                    gradient.device.type, gradient.dtype, backward=True
                )
            )
            is not None
        ):
            backward = cast(
                Callable[..., tuple[torch.Tensor | None, torch.Tensor | None]],
                _load_cataloged_kernel(implementation),
            )

            half_angle = parameters[:, 0] * 0.5
            cosine, sine = half_angle.cos(), half_angle.sin()
            real = torch.stack((cosine, -sine, sine, cosine), dim=-1).reshape(-1, 2, 2)
            matrix = torch.complex(real, torch.zeros_like(real))
            state_gradient, parameter_gradient = backward(
                gradient,
                output,
                matrix,
                qubit,
                n_qubits,
                state=ctx.needs_input_grad[0],
                angle=ctx.needs_input_grad[1],
            )
            if (
                parameter_gradient is not None
                and parameters.shape[0] == 1
                and output.shape[0] != 1
            ):
                parameter_gradient = parameter_gradient.sum(dim=0, keepdim=True)
            return state_gradient, parameter_gradient, None, None, None
        if ctx.needs_input_grad[0]:
            half_angle = parameters[:, 0] * 0.5
            cosine, sine = half_angle.cos(), half_angle.sin()
            matrix_real = torch.stack((cosine, sine, -sine, cosine), dim=-1)
            matrix_real = matrix_real.reshape(-1, 2, 2)
            matrix = torch.complex(matrix_real, torch.zeros_like(matrix_real))
            state_gradient = _apply_real_ry(gradient, matrix, qubit, n_qubits)
        if ctx.needs_input_grad[1]:
            shape = (output.shape[0], 1 << qubit, 2, 1 << (n_qubits - qubit - 1), 2)
            values = torch.view_as_real(output.resolve_conj()).reshape(shape)
            grads = torch.view_as_real(gradient.resolve_conj()).reshape(shape)
            products = torch.addcmul(
                grads[:, :, 1] * values[:, :, 0],
                grads[:, :, 0],
                values[:, :, 1],
                value=-1,
            )
            parameter_gradient = products.sum(dim=(1, 2, 3)).reshape(-1, 1) * 0.5
            if parameters.shape[0] == 1 and output.shape[0] != 1:
                parameter_gradient = parameter_gradient.sum(dim=0, keepdim=True)
        return state_gradient, parameter_gradient, None, None, None


def _apply_ry_rotation(*args: object) -> torch.Tensor:
    apply: Callable[..., object] = _RYRotation.apply
    result = apply(*args)
    if not isinstance(result, torch.Tensor):
        raise TypeError("autograd action must return a tensor")
    return result


def try_apply_ry_rotation(
    circuit: Circuit | _StatevectorWorkspace,
    instruction: Instruction,
    output: torch.Tensor,
    matrix: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    carries_matrix: bool,
) -> torch.Tensor | None:
    """Select the exact analytic RY action only for its measured state layout."""
    if (
        canonical_opcode(instruction.name) != "ry"
        or carries_matrix
        or output.shape[-1] < 1 << 22
        or _fp64_kernel_implementation(output.device.type, output.dtype) is None
    ):
        return None
    from .batching import _gate_parameters

    parameters = _gate_parameters(circuit, instruction, output, parameter_bindings)
    if parameters is None:
        return None
    return _apply_ry_rotation(
        output, parameters, matrix.detach(), instruction.wires[0], circuit.n_qubits
    )
