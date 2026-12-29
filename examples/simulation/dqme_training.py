"""Compare a sharded DQME optimization step with eager CPU and finite differences.

Run torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_training
and append --cuda for NCCL or --checkpoint for interval recomputation.
Use --auto instead of --checkpoint for budget-based selection on a small grid.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Literal

import torch

import flagquantum as fq

d = fq.dynamics


def solve(
    parameters: torch.Tensor, shard: bool, checkpointing: bool | Literal["auto"] = False
) -> tuple[torch.Tensor, dict[str, Any]]:
    angle, bias, coupling, eta, decay, jump = parameters.unbind()
    x = parameters.new_tensor([[0, 1], [1, 0]])
    z = parameters.new_tensor([[1, 0], [0, -1]])
    initial = torch.stack((angle.cos(), angle.sin())).to(torch.complex128)
    system = d.OpenQuantumSystem(
        hamiltonian=x + bias * z,
        coupling=coupling * z,
        bath=d.BosonicBath(
            eta=torch.stack((eta - 0.03j, eta * 0.3 + 0j)),
            gamma=torch.stack((decay, decay + 0.5)),
        ),
        collapse_ops=[jump * (x + z)],
    )
    result = fq.run(
        system,
        solver=d.DQME(
            max_tier=3, shard_hierarchy=shard, gradient_checkpointing=checkpointing
        ),
        initial_state=initial,
        times=[0.0, 0.02, 0.07, 0.12],
        options=fq.ExecutionOptions(
            device=str(parameters.device),
            require_gradients=parameters.requires_grad,
            memory_limit_bytes=96 * 1024 if checkpointing == "auto" else None,
        ),
    )
    rho = result.density_matrices
    return rho[:, 0, 1].real.sum() + rho[-1, 1, 1].real, result.plan.to_dict()


def check_step(
    device: torch.device, checkpointing: bool | Literal["auto"] = False
) -> dict[str, Any]:
    """Participate on every rank of an existing distributed scope."""
    base = torch.tensor([0.31, 0.45, 0.8, 0.12, 0.9, 0.15], dtype=torch.float64)
    reference = base.clone().requires_grad_()
    expected, _ = solve(reference, False)
    (gradient,) = torch.autograd.grad(expected, reference)
    eps = 1e-5
    numerical = torch.stack(
        [
            (solve(base + delta, False)[0] - solve(base - delta, False)[0]) / (2 * eps)
            for delta in torch.eye(len(base), dtype=base.dtype) * eps
        ]
    )
    torch.testing.assert_close(numerical, gradient, atol=1e-9, rtol=0)
    parameters = torch.nn.Parameter(base.to(device).clone())
    optimizer = torch.optim.SGD([parameters], lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    loss, plan = solve(parameters, True, checkpointing)
    loss.backward()
    assert parameters.grad is not None
    actual = parameters.grad.detach().cpu()
    optimizer.step()
    updated = parameters.detach().cpu()
    torch.testing.assert_close(
        loss.detach().cpu(), expected.detach(), atol=1e-11, rtol=0
    )
    torch.testing.assert_close(actual, gradient, atol=1e-11, rtol=0)
    torch.testing.assert_close(updated, base - 0.01 * gradient, atol=1e-11, rtol=0)
    return dict(
        plan=plan,
        gradient=actual.tolist(),
        max_gradient_error=(actual - gradient).abs().max().item(),
        max_difference_error=(actual - numerical).abs().max().item(),
        max_update_error=(updated - (base - 0.01 * gradient)).abs().max().item(),
    )


if __name__ == "__main__":
    cuda = "--cuda" in sys.argv
    with fq.distributed(
        device="cuda" if cuda else "cpu", backend="nccl" if cuda else "gloo"
    ) as ctx:
        print(
            json.dumps(
                check_step(
                    ctx.device,
                    "auto" if "--auto" in sys.argv else "--checkpoint" in sys.argv,
                )
            ),
            flush=True,
        )
