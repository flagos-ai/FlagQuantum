"""Differentiate a spin trajectory with respect to bath reorganization energy."""

import torch

import flagquantum as fq
from flagquantum.experimental.simulation import dqme


def main() -> None:
    energy = torch.tensor(0.16, dtype=torch.float64, requires_grad=True)
    bath = dqme.drude_lorentz(energy, cutoff=0.8, temperature=0.6, matsubara=2)
    plan = dqme.plan(
        fq.X(0) + 0.3 * fq.Z(0),
        "0",
        torch.linspace(0, 1, 101, dtype=torch.float64),
        coupling=fq.Z(0),
        bath=bath,
        max_tier=5,
        outputs=fq.expectation(fq.Z(0), name="spin"),
        options=fq.ExecutionOptions(device="cpu", require_gradients=True),
    )
    print(plan.to_dict())
    result = dqme.run(plan)
    final = result.expectation("spin")[-1]
    final.backward()
    print("Final Z", final.item(), "dZ/dlambda", energy.grad)
    print(result.diagnostics())


if __name__ == "__main__":
    main()
