"""Fubini-Study quantum natural-gradient step from forward-mode state tangents."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum._api import jvp as _jvp
from flagquantum.errors import ValidationError
from flagquantum.gradients import _state_of, _validated_parameter_tensor

CircuitBuilder = Callable[[torch.Tensor], Any]


@dataclass(frozen=True, slots=True)
class QuantumNaturalGradientResult:
    """The metric, gradient and natural-gradient direction of one parameter point.

    ``metric`` is the Fubini-Study metric tensor in the convention of
    :func:`flagquantum.gradients.metric_tensor` (``QFIM = 4 * metric``). The
    ``direction`` solves ``(metric + damping * I) @ direction = gradient`` after
    the optional ``block_size`` mask has zeroed the off-block entries of the
    metric. ``gradient`` is the detached input gradient.
    """

    metric: torch.Tensor
    direction: torch.Tensor
    gradient: torch.Tensor
    damping: float
    block_size: int | None


def _validated_gradient(gradient: Any, parameters: torch.Tensor) -> torch.Tensor:
    if not isinstance(gradient, torch.Tensor):
        raise TypeError("gradient must be a torch.Tensor")
    if gradient.shape != parameters.shape:
        raise ValidationError(
            "gradient must have the same shape as parameters: "
            f"expected {tuple(parameters.shape)}, got {tuple(gradient.shape)}"
        )
    if gradient.is_complex() or not gradient.is_floating_point():
        raise ValidationError("gradient must contain real floating-point values")
    if not bool(torch.isfinite(gradient).all()):
        raise ValidationError("gradient must be finite")
    return gradient.detach()


def _metric_from_state_jvp(
    circuit_builder: CircuitBuilder,
    parameters: torch.Tensor,
    options: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Fubini-Study metric and the pure state at ``parameters``."""

    def deliver(values: torch.Tensor) -> torch.Tensor:
        from flagquantum._api import run as run_program

        return _state_of(run_program(circuit_builder(values), options=options), options)

    width = parameters.numel()
    flat = parameters.reshape(-1)
    rows: list[torch.Tensor] = []
    reference: torch.Tensor | None = None
    for index in range(width):
        basis = torch.zeros_like(flat)
        basis[index] = 1.0
        value, product = _jvp(
            lambda values: torch.view_as_real(
                deliver(values.reshape(parameters.shape))
            ),
            flat,
            basis,
        )
        if reference is None:
            reference = torch.view_as_complex(value.reshape(-1, 2).contiguous())
        # The JVP product follows the parameter dtype; promote it to the state's
        # real dtype so the metric uses the execution precision.
        promoted = product.to(device=value.device, dtype=value.dtype)
        rows.append(torch.view_as_complex(promoted.reshape(-1, 2).contiguous()))
    assert reference is not None
    jacobian = torch.stack(rows)
    state = reference.to(device=jacobian.device, dtype=jacobian.dtype)
    overlaps = jacobian.conj() @ jacobian.T
    connections = jacobian.conj() @ state
    metric = (overlaps - torch.outer(connections, connections.conj())).real
    metric = 0.5 * (metric + metric.T)
    return metric, state


def quantum_natural_gradient(
    circuit_builder: CircuitBuilder,
    parameters: torch.Tensor,
    gradient: torch.Tensor,
    *,
    options: Any = None,
    damping: float = 1e-3,
    block_size: int | None = None,
) -> QuantumNaturalGradientResult:
    """Return a damped Fubini-Study natural-gradient direction for a pure state.

    For a pure state ``|psi(theta)>`` this builds the Fubini-Study metric

    ``Q_ij = Re[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>]``

    from one forward-mode JVP per flattened parameter, then solves
    ``(Q + damping * I) direction = gradient``. This is a full-state statevector
    method: the program must deliver one pure state, so density-matrix,
    batched, MPS or tensor-network states are refused rather than reinterpreted.
    The metric follows the convention of :func:`flagquantum.gradients.metric_tensor`
    and is the quarter of the quantum Fisher information.

    The gradient is not computed here. Pass ``torch.autograd.grad(loss,
    parameters)[0]`` or the output of :func:`flagquantum.gradient`. The returned
    metric and direction are detached; unlike an optimizer step, this function
    does not modify ``parameters``.

    Args:
        circuit_builder: Maps a real parameter tensor to a FlagQuantum circuit.
        parameters: Real, finite, non-empty parameter tensor.
        gradient: Real finite tensor shaped like ``parameters``.
        options: Execution options forwarded to :func:`flagquantum.run`.
        damping: Finite non-negative Tikhonov regularization added to the metric.
        block_size: Optional block-diagonal QNG size. Blocks shorter than the
            parameter count have their off-block metric entries zeroed.

    Returns:
        A :class:`QuantumNaturalGradientResult` with the metric, solve input
        gradient, natural-gradient direction and the two settings.

    Raises:
        TypeError: If ``circuit_builder`` or either tensor has the wrong type.
        ValidationError: If parameters or the gradient are invalid, or the
            damping/block-size settings are not valid.
        CapabilityError: If the program does not deliver exactly one pure state.

    Notes:
        This one-shot function runs one forward-mode JVP per parameter.
        For repeated fixed-shape calls on CUDA, use
        :class:`QNG` from the same package: construct it
        once with initial parameters, then call ``plan.direction(parameters,
        gradient)``. The prepared plan derives one fused Triton gate plan and
        optionally captures a CUDA graph for replay. It requires a
        statevector circuit with affine gate-angle dependence. For an
        objective-driven loop, wrap the plan in ``QNGOptimizer``. See
        ``docs/api-changes/FQ-QNG-TRITON-PLAN-20261226.md``.

    Examples:
        >>> import torch
        >>> import flagquantum as fq
        >>> from flagquantum.algorithms.optimization import quantum_natural_gradient
        >>> def ansatz(theta):
        ...     return fq.Circuit(1, dtype=torch.complex128).ry(0, theta[0])
        >>> theta = torch.tensor([0.3], dtype=torch.float64)
        >>> gradient = torch.tensor([0.2], dtype=torch.float64)
        >>> step = quantum_natural_gradient(ansatz, theta, gradient)
        >>> step.direction.shape
        torch.Size([1])
    """

    if not callable(circuit_builder):
        raise TypeError("circuit_builder must be callable")
    validated_parameters = _validated_parameter_tensor(parameters)
    validated_gradient = _validated_gradient(gradient, validated_parameters)
    if isinstance(damping, bool) or not isinstance(damping, (int, float)):
        raise TypeError("damping must be a finite non-negative number")
    if not math.isfinite(float(damping)) or damping < 0:
        raise ValueError("damping must be a finite non-negative number")
    if block_size is not None:
        if isinstance(block_size, bool) or not isinstance(block_size, int):
            raise TypeError("block_size must be a positive integer or None")
        if block_size <= 0:
            raise ValueError("block_size must be positive")

    metric, _state = _metric_from_state_jvp(
        circuit_builder, validated_parameters, options
    )
    width = validated_parameters.numel()
    if block_size is not None and block_size < width:
        blocked = torch.zeros_like(metric)
        for start in range(0, width, block_size):
            stop = min(width, start + block_size)
            blocked[start:stop, start:stop] = metric[start:stop, start:stop]
        metric = blocked

    gradient_flat = validated_gradient.reshape(-1).to(
        device=metric.device, dtype=metric.dtype
    )
    system = metric + float(damping) * torch.eye(
        width, dtype=metric.dtype, device=metric.device
    )
    direction = torch.linalg.solve(system, gradient_flat).to(
        device=validated_gradient.device, dtype=validated_gradient.dtype
    )
    return QuantumNaturalGradientResult(
        metric=metric.reshape(*validated_parameters.shape, *validated_parameters.shape),
        direction=direction.reshape(validated_parameters.shape),
        gradient=validated_gradient,
        damping=float(damping),
        block_size=block_size,
    )


__all__ = ("QuantumNaturalGradientResult", "quantum_natural_gradient")
