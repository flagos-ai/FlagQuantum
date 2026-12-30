"""Select a hierarchy tier on CPU or with torchrun and --distributed."""

import sys
from contextlib import nullcontext

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    spin = fq.Register(1, name="spin")
    system = d.OpenQuantumSystem(
        registers=[spin],
        hamiltonian=fq.X(spin) + 0.3 * fq.Z(spin),
        coupling=fq.Z(spin),
        bath=d.BosonicBath(eta=[0.16 - 0.08j, 0.04], gamma=[1.0, 2.0]),
    )
    distributed = "--distributed" in sys.argv
    solver = d.DQME(
        max_tier="auto", tolerance=1e-6, tier_limit=16, shard_hierarchy=distributed
    )
    request = dict(
        initial_state={spin: 0},
        times=torch.linspace(0, 2, 41, dtype=torch.float64),
        outputs=fq.expectation(fq.Z(spin)),
    )
    with (
        fq.distributed(device="cpu", backend="gloo") if distributed else nullcontext()
    ) as ctx:
        result = fq.run(system, solver=solver, **request)
        report = result.convergence
        assert report.converged
        show = ctx is None or ctx.rank == 0
    if show:
        print(report)
        reference = fq.run(system, solver=d.DQME(max_tier=12), **request)
        error = (result.expectation() - reference.expectation()).abs().max()
        print(f"Maximum difference from tier 12 = {float(error):.4g}")
        assert error <= report.tolerance


if __name__ == "__main__":
    main()
