"""Reuse one physical system with direct and projected DQME evolution."""

import flagquantum as fq


def main() -> None:
    system = fq.dynamics.OpenQuantumSystem(
        hamiltonian=0.4 * fq.Y(0),
        interactions=[
            fq.dynamics.Interaction(
                operator=fq.X(0), bath=fq.dynamics.BosonicBath([0.18 - 0.04j], [1.0])
            ),
            fq.dynamics.Interaction(
                operator=fq.Z(0), bath=fq.dynamics.BosonicBath([0.07 - 0.03j], [1.0])
            ),
        ],
    )
    for path in ("direct", "circuit"):
        plan = fq.plan(
            system,
            solver=fq.dynamics.DQME(max_tier=2, path=path),
            initial_state="0",
            times=[0.0, 0.01, 0.02],
            outputs=fq.expectation(fq.Z(0), name="spin"),
        )
        result = fq.run(plan)
        print(path, plan.to_dict()["modes_per_interaction"], plan.auxiliary_count)
        print(result.expectation("spin").tolist(), result.diagnostics())


if __name__ == "__main__":
    main()
