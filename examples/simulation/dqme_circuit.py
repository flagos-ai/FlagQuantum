"""Compare four native projected circuits with FlagQuantum direct evolution."""

import torch

import flagquantum as fq


def main() -> None:
    """Hold the model fixed while refining the circuit time grid."""
    model = fq.dynamics.DQME(
        hamiltonian=fq.Y(0) + 0.3 * fq.Z(0),
        coupling=fq.X(0),
        bath=fq.dynamics.BosonicBath(eta=[0.16 - 0.08j], gamma=[1.0]),
        max_tier=2,
    )
    outputs = fq.expectation(fq.Z(0), name="spin")
    reference = fq.run(
        fq.plan(
            model,
            initial_state="0",
            times=[0.0, 0.2],
            method="krylov-exponential",
            outputs=outputs,
        )
    )
    print("Direct final Z", reference.expectation("spin")[-1].item())
    print("backend          steps    final Z         max error      success")
    for backend in ("statevector", "density_matrix", "mps", "tensor_network"):
        for steps in (2, 4, 8):
            plan = fq.plan(
                model,
                initial_state="0",
                times=torch.linspace(0, 0.2, steps + 1, dtype=torch.float64),
                outputs=outputs,
                solver="circuit",
                options=fq.ExecutionOptions(method=backend, device="cpu"),
            )
            result = fq.run(plan)
            error = (
                (result.density_matrices[-1] - reference.density_matrices[-1])
                .abs()
                .max()
            )
            log_p = result.log_success_probabilities
            assert log_p is not None
            print(
                f"{backend:16} {steps:5}    {result.expectation('spin')[-1].item():.10f}"
                f"    {error.item():.4e}     {log_p.sum().exp().item():.6f}"
            )


if __name__ == "__main__":
    main()
