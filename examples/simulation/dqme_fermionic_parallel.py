"""Compare mixed DQME trajectories and coupling gradients on multiple ranks.

Run with torchrun --standalone --nproc-per-node=4. Add --cuda for NCCL.
"""

import argparse
import json

import torch

import flagquantum as fq


def solve(device, placement):
    d = fq.dynamics
    dot = fq.Register(1, name="dot")
    n = fq.fermion.number(dot)
    strength = torch.tensor(0.3, device=device, dtype=torch.float64, requires_grad=True)
    lead = d.LorentzianBath(
        coupling=strength,
        bandwidth=0.8,
        center=-0.1,
        temperature=0.4,
        chemical_potential=0.2,
    )
    system = d.OpenQuantumSystem(
        registers=[dot],
        hamiltonian=0.25 * n,
        interactions=[
            d.Interaction(
                operator=fq.fermion.annihilate(dot), bath=lead.decompose(order=5)
            ),
            d.Interaction(
                operator=n, bath=d.BosonicBath([0.07 - 0.03j, 0.05], [0.9, 1.1])
            ),
        ],
    )
    shard = placement == "sharded"
    result = fq.run(
        system,
        solver=d.DQME(max_tier=4, shard_hierarchy=shard, gradient_checkpointing=shard),
        initial_state={dot: 0},
        times=[0.0, 0.01, 0.02, 0.03],
        outputs=fq.expectation(n),
        options=fq.ExecutionOptions(
            device=str(device),
            method="auto" if placement == "auto" else "density_matrix",
            require_gradients=True,
        ),
    )
    grad = torch.autograd.grad(result.expectation()[-1], strength)[0]
    return result, grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with fq.distributed(
        device="cuda" if args.cuda else "cpu", backend="nccl" if args.cuda else "gloo"
    ) as ctx:
        ref, g = solve(ctx.device, "local")
        for placement in ("sharded", "auto"):
            result, grad = solve(ctx.device, placement)
            info = result.plan.to_dict()
            if placement == "sharded":
                assert info["active_ranks"] == ctx.world_size
            torch.testing.assert_close(
                result.density_matrices, ref.density_matrices, atol=1e-10, rtol=0
            )
            torch.testing.assert_close(grad, g, atol=1e-10, rtol=0)
            if ctx.rank == 0:
                print(
                    json.dumps(
                        dict(
                            placement=placement,
                            distributed=info["distributed"],
                            blocks=result.plan.auxiliary_count,
                            occupation=result.expectation()[-1].item(),
                            gradient_error=(grad - g).abs().item(),
                        )
                    )
                )


if __name__ == "__main__":
    main()
