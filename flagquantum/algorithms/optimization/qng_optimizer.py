"""Optimizer-level wrapper around a prepared QNG geometry object."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from flagquantum.errors import ValidationError
from flagquantum.gradients import _validated_parameter_tensor

from .qng_triton import QNG

Objective = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True, slots=True)
class QNGOptimizerResult:
    """The point a :meth:`QNGOptimizer.minimize` run reached, and its costs."""

    parameters: torch.Tensor
    value: float
    history: tuple[float, ...]
    evaluations: int
    steps: int


class QNGOptimizer:
    """Apply objective-driven natural-gradient updates using a prepared QNG plan.

    ``QNG`` owns the metric, solve and optional CUDA graph. This class owns the
    optimizer loop only: it differentiates ``objective(theta)`` with
    ``torch.autograd.grad``, asks the plan for a direction, and returns
    ``theta - lr * direction``. It never mutates the input tensor.

    The class is deliberately stateful only through the prepared QNG plan. A
    caller that wants CUDA-graph replay must construct one plan and reuse the
    same optimizer/plan instance for the fixed shape.
    """

    def __init__(
        self,
        qng: QNG,
        *,
        lr: float = 0.03,
        maxiter: int | None = None,
    ) -> None:
        if not isinstance(qng, QNG):
            raise TypeError("qng must be a QNG instance")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise TypeError("lr must be a positive finite number")
        if not math.isfinite(float(lr)) or float(lr) <= 0:
            raise ValidationError("lr must be a positive finite number")
        if maxiter is not None and (
            isinstance(maxiter, bool) or not isinstance(maxiter, int) or maxiter <= 0
        ):
            raise ValidationError("maxiter must be a positive integer or None")
        self.qng = qng
        self.lr = float(lr)
        self.maxiter = maxiter

    @staticmethod
    def _scalar(objective: Objective, parameters: torch.Tensor) -> torch.Tensor:
        loss = objective(parameters)
        if not isinstance(loss, torch.Tensor):
            raise ValidationError("objective must return a torch scalar tensor")
        if loss.numel() != 1:
            raise ValidationError("objective must return exactly one scalar value")
        if not bool(torch.isfinite(loss).all()):
            raise ValidationError("objective must return a finite scalar")
        return loss.reshape(())

    def step_and_cost(
        self, objective: Objective, parameters: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply one QNG update and return it with the cost before the update.

        The objective is evaluated once with a differentiable copy of
        ``parameters``. The returned point is detached and must replace the
        caller's parameters, as with the other optimizers in this package.
        """

        if not callable(objective):
            raise TypeError("objective must be callable")
        validated = _validated_parameter_tensor(parameters)
        point = validated.clone().requires_grad_(True)
        loss = self._scalar(objective, point)
        if not loss.requires_grad:
            raise ValidationError(
                "objective must be differentiable with respect to the parameters"
            )
        try:
            gradient = torch.autograd.grad(loss, point)[0]
        except RuntimeError as exc:
            raise ValidationError(
                "objective must be differentiable with respect to the parameters"
            ) from exc
        solved = self.qng.direction(validated, gradient)
        updated = (validated - self.lr * solved.direction).detach()
        return updated, loss.detach()

    def step(self, objective: Objective, parameters: torch.Tensor) -> torch.Tensor:
        """Apply one QNG update and return the new parameters."""

        updated, _ = self.step_and_cost(objective, parameters)
        return updated

    def minimize(
        self,
        objective: Objective,
        parameters: torch.Tensor,
        *,
        steps: int | None = None,
    ) -> QNGOptimizerResult:
        """Run a fixed number of QNG updates and return the trajectory record."""

        if steps is None:
            steps = self.maxiter
        if steps is None:
            raise ValidationError(
                "minimize needs a step budget: pass steps or construct the "
                "optimizer with maxiter"
            )
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValidationError(
                f"steps must be a positive integer, and {steps!r} was given"
            )
        point = parameters
        history: list[float] = []
        for _ in range(steps):
            point, cost = self.step_and_cost(objective, point)
            history.append(float(cost))
        value = float(self._scalar(objective, point.detach()))
        return QNGOptimizerResult(
            parameters=point.detach().clone(),
            value=value,
            history=tuple(history),
            evaluations=steps + 1,
            steps=steps,
        )


__all__ = ("QNGOptimizer", "QNGOptimizerResult")
