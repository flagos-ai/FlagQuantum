"""Occurrence-wise shifts for vector expectations and probabilities."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace

import torch

from flagquantum.circuit import Circuit
from flagquantum.core.classical.control import is_classical_control_instruction
from flagquantum.core.operators.schema import OPERATOR_SCHEMAS
from flagquantum.core.parameters import Parameter, ParameterExpression


def shift_jobs(
    circuit: Circuit, values: torch.Tensor
) -> Iterator[tuple[Circuit, torch.Tensor]]:
    """Yield bound circuits and parameter weights for external measurement.

    For every job, multiply its expectation by its weight vector and sum over
    jobs. A measured vector can be combined by taking an outer product. Weights
    follow circuit.parameter_names and include classical chain factors.
    """
    names = circuit.parameter_names
    if (
        type(circuit) is not Circuit
        or not names
        or any(
            is_classical_control_instruction(op) for op in circuit.to_ir().instructions
        )
    ):
        raise ValueError("expected a static circuit with named parameters")
    if not values.is_floating_point() or values.shape != (len(names),):
        raise ValueError(f"expected one real floating value per parameter in {names}")
    if not torch.isfinite(values).all():
        raise ValueError("parameter values must be finite")
    with torch.enable_grad():
        point = values.detach().requires_grad_()
        bound = circuit.bind_parameters(dict(zip(names, point, strict=True)))
        ir = bound.to_ir()
    recipes = []
    for i, raw in enumerate(circuit.to_ir().instructions):
        for key, symbolic in raw.params.items():
            if not isinstance(symbolic, (Parameter, ParameterExpression)):
                continue
            angle = ir.instructions[i].params[key]
            if (
                not isinstance(angle, torch.Tensor)
                or not angle.requires_grad
                or angle.ndim
            ):
                raise ValueError(
                    f"instruction {i}: expected a differentiable scalar angle"
                )
            try:
                rule = OPERATOR_SCHEMAS[raw.name].shift_rule(key)
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"instruction {i}: no shift rule for {raw.name}.{key}"
                ) from exc
            (chain,) = torch.autograd.grad(angle, point, retain_graph=True)
            if not torch.isfinite(chain).all() or not torch.isfinite(angle):
                raise ValueError(f"instruction {i}: nonfinite angle or derivative")
            recipes.append((i, key, rule, chain))

    # Rebind without the classical expression graph before giving jobs to the caller.
    plain = circuit.bind_parameters(
        dict(zip(names, values.detach(), strict=True))
    ).to_ir()
    for i, key, rule, chain in recipes:
        gate = plain.instructions[i]
        for coefficient, shift in rule:
            params = dict(gate.params)
            params[key] = params[key] + shift
            gates = list(plain.instructions)
            gates[i] = replace(gate, params=params)
            shifted = replace(plain, instructions=tuple(gates))
            yield Circuit.from_ir(shifted, **circuit.circuit_param), chain * coefficient


def shift_jacobian(
    circuit: Circuit, values: torch.Tensor, evaluate: Callable[[Circuit], torch.Tensor]
) -> torch.Tensor:
    """Differentiate a tensor of expectations or probabilities by gate shifts.

    Supply one value per name in circuit.parameter_names order. The evaluator
    must return real linear measurements of the output density operator, with
    the same shape on every call. Nonlinear losses belong after differentiation.
    The final axis indexes the named parameters. Only the classical angle
    expressions need autograd. This is a first-order estimator.
    """
    total = None
    for job, weights in shift_jobs(circuit, values):
        result = evaluate(job)
        if (
            not isinstance(result, torch.Tensor)
            or not result.is_floating_point()
            or not result.numel()
        ):
            raise TypeError("evaluate must return a nonempty real floating tensor")
        if total is not None and total.shape[:-1] != result.shape:
            raise ValueError("measurement shape changed across shifts")
        contribution = result.detach().unsqueeze(-1) * weights.to(result.device)
        total = contribution if total is None else total + contribution
    if total is None:
        raise ValueError("no shiftable gate occurrences")
    return total


def shift_vjp(
    circuit: Circuit,
    values: torch.Tensor,
    evaluate: Callable[[Circuit], torch.Tensor],
    cotangents: torch.Tensor,
) -> torch.Tensor:
    """Contract each measured vector before reduction to avoid storing a Jacobian."""
    if not cotangents.is_floating_point() or not torch.isfinite(cotangents).all():
        raise ValueError("cotangents must be finite real floating values")

    def contract(job: Circuit) -> torch.Tensor:
        output = evaluate(job)
        if (
            not isinstance(output, torch.Tensor)
            or not output.is_floating_point()
            or not output.numel()
        ):
            raise TypeError("evaluate must return a nonempty real floating tensor")
        if output.shape != cotangents.shape:
            raise ValueError("cotangent shape must match the measurement shape")
        return (output * cotangents.to(output.device)).sum()

    return shift_jacobian(circuit, values, contract)


def shift_jvp(
    circuit: Circuit,
    values: torch.Tensor,
    evaluate: Callable[[Circuit], torch.Tensor],
    direction: torch.Tensor,
) -> torch.Tensor:
    """Differentiate along a direction in circuit.parameter_names order."""
    if (
        direction.shape != values.shape
        or not direction.is_floating_point()
        or not torch.isfinite(direction).all()
    ):
        raise ValueError("direction must be finite, real and match the parameter shape")
    jacobian = shift_jacobian(circuit, values, evaluate)
    return jacobian @ direction.to(jacobian)
