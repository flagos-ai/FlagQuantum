"""Compare automatic, forced local and forced sharded DQME on every rank."""

import json
import sys

import torch
import torch.distributed as dist

import flagquantum as fq


def main() -> None:
    torch.set_num_threads(1)
    cuda = "--cuda" in sys.argv
    d = fq.dynamics
    a, b = fq.Register(1, name="a"), fq.Register(1, name="b")
    bath = d.DrudeLorentzBath(
        reorganization_energy=0.1, cutoff=1.0, temperature=0.5
    ).decompose("pade", order=12)
    model = d.OpenQuantumSystem(
        registers=[a, b],
        hamiltonian=fq.X(a) + 0.3 * fq.Z(a) + 0.2 * fq.X(b) + 0.1 * fq.Z(a) * fq.Z(b),
        coupling=fq.Z(a),
        bath=bath,
        collapse_ops=[0.1 * fq.Sm(b)],
    )
    with fq.distributed(
        device="cuda" if cuda else "cpu", backend="nccl" if cuda else "gloo"
    ) as ctx:

        def plan(tier, method="auto", budget=None, **kw):
            return fq.plan(
                model,
                solver=d.DQME(max_tier=tier, **kw),
                initial_state={a: 0, b: 0},
                times=[0.0, 0.0005, 0.001],
                options=fq.ExecutionOptions(
                    method=method, device=str(ctx.device), memory_limit_bytes=budget
                ),
            )

        if ctx.world_size not in (2, 4, 8):
            raise ValueError("Run this comparison with two, four or eight ranks")
        large = 7 if cuda else (6 if ctx.world_size == 8 else 4)
        for tier in [5, 6, large] if cuda else [2, large]:
            auto = plan(tier)
            ref = plan(tier, method="density_matrix")
            assert ref.shard is None
            assert (auto.shard is not None) == (tier == large)
            data = auto.to_dict()
            assert data["distribution_estimate"]["blocks"] == auto.auxiliary_count
            target = fq.run(ref).density_matrices
            value = fq.run(auto).density_matrices
            err = (value - target).abs().max()
            dist.all_reduce(err, op=dist.ReduceOp.MAX, group=ctx.process_group)
            assert err.item() < 1e-11
            if not ctx.rank:
                print(
                    json.dumps(
                        dict(
                            world=ctx.world_size,
                            tier=tier,
                            selection=data["selection_reason"],
                            estimate=data["distribution_estimate"],
                            error=err.item(),
                        )
                    ),
                    flush=True,
                )
        assert plan(2, shard_hierarchy=True).shard is not None
        assert plan(7, store_hierarchy="final").shard is None
        # Only the last rank supplies a limit. Every rank must make the same choice.
        ceiling = plan(3, method="density_matrix").minimum_bytes - 1
        limited = plan(3, budget=ceiling if ctx.rank == ctx.world_size - 1 else None)
        assert limited.shard and limited.memory_limit_bytes == ceiling
        assert limited.selection_reason == "local_storage_exceeds_budget"
        if not ctx.rank:
            print("overrides and group budget passed", flush=True)


if __name__ == "__main__":
    main()
