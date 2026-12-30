"""Train two independent baths on a batched spin and three-level atom.

Run torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_mixed_training
with --cuda for NCCL. The small reference check also works on CPU with Gloo.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import torch

import flagquantum as fq

d = fq.dynamics


def solve(
    device: torch.device, sharded: bool, checkpoint: bool
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    parameters = torch.tensor(
        [0.23, 0.45, 0.8, 0.12, 0.07, 0.9],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    angle, bias, coupling, eta, strength, decay = parameters.unbind()
    eye = torch.eye(6, device=device, dtype=torch.float64)
    spin = torch.kron(
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device, dtype=eye.dtype),
        eye[:3, :3].contiguous(),
    )
    atom = torch.diag(eye.new_tensor([1.0, 0.0, -1.0] * 2))
    field = torch.diag(eye.new_tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0]))
    hop = torch.kron(
        eye[:2, :2].contiguous(),
        eye.new_tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
    )
    rates = torch.arange(4, device=device, dtype=eye.dtype) * 0.25
    model = d.OpenQuantumSystem(
        dimensions=(2, 3),
        hamiltonian=spin + bias * hop + 0.2 * field @ atom,
        interactions=[
            d.Interaction(
                operator=coupling * field,
                bath=d.BosonicBath((eta - 0.02j).repeat(4) / 4, decay + rates),
            ),
            d.Interaction(
                operator=hop,
                bath=d.BosonicBath((strength - 0.01j).repeat(4) / 4, 1.2 + rates),
            ),
        ],
    )
    kets = torch.stack((angle.cos() * eye[0] + angle.sin() * eye[3], eye[2]))
    initial = kets.unsqueeze(-1) * kets.unsqueeze(-2)
    result = fq.run(
        model,
        solver=d.DQME(
            max_tier=6, shard_hierarchy=sharded, gradient_checkpointing=checkpoint
        ),
        initial_state=initial,
        times=[0.0, 0.01, 0.025, 0.05],
        options=fq.ExecutionOptions(device=str(device), require_gradients=True),
    )
    trajectory = result.density_matrices
    loss = trajectory[:, 0, 0, 0].real.sum() + trajectory[-1, 1, 1, 1].real
    (gradient,) = torch.autograd.grad(loss, parameters)
    return trajectory.detach().cpu(), gradient.detach().cpu(), result.plan.to_dict()


def check(device: torch.device) -> dict[str, Any]:
    """Compare both distributed modes with a single-process CPU gradient."""
    ref, grad, _ = solve(torch.device("cpu"), False, False)
    records = {}
    for replay in (False, True):
        rho, actual, plan = solve(device, True, replay)
        torch.testing.assert_close(rho, ref, atol=1e-11, rtol=0)
        torch.testing.assert_close(actual, grad, atol=1e-11, rtol=0)
        comm = plan["communication"]
        assert comm["initial_exchanges_avoided"] == 1
        assert comm["exchanges"] == comm["backward_exchanges"]
        assert comm["recompute_exchanges"] == (comm["exchanges"] if replay else 0)
        records[str(replay)] = dict(
            kernel=plan["coupling_kernel"],
            rank=plan["rank"],
            communication=plan["communication"],
            gradient=actual.tolist(),
            max_error=(ref - rho).abs().max().item(),
            max_gradient_error=(grad - actual).abs().max().item(),
        )
    return records


if __name__ == "__main__":
    cuda = "--cuda" in sys.argv
    with fq.distributed(
        device="cuda" if cuda else "cpu", backend="nccl" if cuda else "gloo"
    ) as ctx:
        print(json.dumps(check(ctx.device)), flush=True)
