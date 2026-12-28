"""Differentiate a spin trajectory with respect to bath reorganization energy."""

import torch

import flagquantum as fq


def main() -> None:
    energy = torch.tensor(0.16, dtype=torch.float64, requires_grad=True)
    bath = fq.dynamics.DrudeLorentzBath(
        reorganization_energy=energy, cutoff=0.8, temperature=0.6
    )
    model = fq.dynamics.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        interactions=[fq.dynamics.Interaction(operator=fq.Z(0), bath=bath)],
    )
    plan = fq.plan(
        model,
        solver=fq.dynamics.DQME(max_tier=5, matsubara=2),
        initial_state="0",
        times=torch.linspace(0, 1, 101, dtype=torch.float64),
        outputs=fq.expectation(fq.Z(0), name="spin"),
        options=fq.ExecutionOptions(device="cpu", require_gradients=True),
    )
    print(plan.to_dict())
    result = fq.run(plan)
    final = result.expectation("spin")[-1]
    final.backward()
    print("Final Z", final.item(), "dZ/dlambda", energy.grad)
    print(result.diagnostics())


if __name__ == "__main__":
    main()
