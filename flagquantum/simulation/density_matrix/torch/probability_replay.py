"""Single-stream graph replay of exact density probabilities or a loss and gradient."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import CircuitIR

from .frontier import _plan, _probabilities, _restore
from .packed_grad import _Step
from .replay import _capture, _ReplayGraph, _validate_static
from .sharded_grad import _compile_steps


@dataclass(frozen=True)
class _ProbabilityReplay:
    graph: _ReplayGraph
    owner: torch.Stream
    angles: torch.Tensor
    output: torch.Tensor
    gradient: torch.Tensor | None
    # The graph references these allocations by address across replays.
    steps: tuple[_Step, ...]
    objective: Callable[[torch.Tensor], torch.Tensor] | None

    def __call__(
        self, angles: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            angles.device != self.angles.device
            or angles.dtype != self.angles.dtype
            or angles.shape != self.angles.shape
            or angles.requires_grad
        ):
            raise ValueError(
                "expected detached CUDA angles matching replay shape and precision"
            )
        if (
            torch.get_device_module(self.angles.device).current_stream(
                self.angles.device
            )
            != self.owner
        ):
            raise RuntimeError("probability replay must use its preparation stream")
        with (
            torch.no_grad(),
            torch.get_device_module(self.angles.device).device(self.angles.device),
        ):
            self.angles.copy_(angles)
            self.graph.replay()
            if self.gradient is None:
                return self.output.clone()
            return self.output.clone(), self.gradient.clone()


def prepare_probability_replay(
    ir: CircuitIR,
    *,
    parameter_indices: Sequence[int],
    device: torch.device | str = "cuda",
    loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> _ProbabilityReplay:
    """Capture a static single-sample density program with replaceable rotation angles.

    Use float32 for complex64 IR and float64 for complex128 IR. A call with a
    detached vector returns independent probabilities, or a detached scalar
    and first derivatives if a capture-safe scalar objective was supplied.
    Fixed gates are copied during preparation. Replay on the same stream.
    """
    target, slots, names = _validate_static(
        ir, device, 1, parameter_indices, allow_double=True
    )
    if not slots or not 1 <= ir.n_wires <= 16:
        raise ValueError(
            "probability replay needs 1 to 16 wires and at least one rotation"
        )
    if torch.is_inference_mode_enabled():
        raise RuntimeError("prepare probability replay outside inference mode")
    with (
        torch.get_device_module(target).device(target),
        torch.set_grad_enabled(loss_fn is not None),
    ):
        owner = torch.get_device_module(target).current_stream()
        dtype = torch.float64 if ir.dtype == "complex128" else torch.float32
        angles = torch.zeros(
            len(slots),
            device=owner.device,
            dtype=dtype,
            requires_grad=loss_fn is not None,
        )
        steps = _compile_steps(ir, angles, slots, names)
        plan = _plan(steps, ir.n_wires, 1)
        if plan is None or plan.batches != 1:
            raise ValueError(
                "probability replay requires a single bounded readout batch"
            )

        def execute() -> tuple[torch.Tensor, torch.Tensor | None]:
            p = _restore(_probabilities(angles, steps, names, plan, 0, 1), plan)
            if loss_fn is None:
                return p, None
            value = loss_fn(p)
            if (
                value.ndim
                or not value.is_floating_point()
                or value.device != angles.device
            ):
                raise ValueError("expected a real scalar CUDA objective")
            (gradient,) = torch.autograd.grad(value, angles)
            return value.detach(), gradient.detach()

        graph, (output, gradient) = _capture(owner, execute)
    return _ProbabilityReplay(graph, owner, angles, output, gradient, steps, loss_fn)
