"""Run with torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_sharded."""

import json
import sys

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    device = "cuda" if "--cuda" in sys.argv else "cpu"
    with fq.distributed(
        device=device, backend="nccl" if device == "cuda" else "gloo"
    ) as ctx:
        spin = fq.Register(1, name="spin")
        system = d.OpenQuantumSystem(
            registers=[spin],
            hamiltonian=fq.X(spin) + 0.3 * fq.Z(spin),
            interactions=[
                d.Interaction(
                    operator=fq.Z(spin),
                    bath=d.BosonicBath([0.16 - 0.02j, 0.08, 0.04], [1.0, 2.0, 3.0]),
                ),
                d.Interaction(
                    operator=fq.X(spin), bath=d.BosonicBath([0.07, 0.03], [0.5, 2.2])
                ),
            ],
            collapse_ops=[0.1 * fq.Sm(spin)],
        )
        request = dict(
            initial_state={spin: fq.states.plus()},
            times=[0.0, 0.005, 0.02, 0.04, 0.08],
            outputs=fq.expectation(fq.Z(spin)),
        )
        result = fq.run(
            system, solver=d.DQME(max_tier=4, shard_hierarchy=True), **request
        )
        info = result.plan.to_dict()
        assert info["rank"] == ctx.rank
        assert info["distribution_semantics"] == "sharded_across_ranks"
        print(json.dumps(info), flush=True)
    reference = fq.run(system, solver=d.DQME(max_tier=4), **request)
    err = (
        (reference.density_matrices - result.density_matrices.cpu()).abs().max().item()
    )
    torch.testing.assert_close(
        result.density_matrices.cpu(), reference.density_matrices, atol=1e-11, rtol=0
    )
    print(f"rank={ctx.rank} max_error={err:.3g}", flush=True)


if __name__ == "__main__":
    main()
