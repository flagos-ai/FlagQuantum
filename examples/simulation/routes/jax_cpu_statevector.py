"""Train and replay a two-qubit circuit with jax on cpu.

Run from the repository root:
    python -m examples.simulation.routes.jax_cpu_statevector
"""

from __future__ import annotations

import argparse
import json

import torch

import flagquantum as fq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device.split(":", 1)[0] != "cpu":
        parser.error("--device must select the cpu device family")

    # CPU scalar inputs retain gradients through device transfers.
    theta = torch.nn.Parameter(torch.tensor(0.7))
    circuit = fq.Circuit(2).ry(0, fq.Parameter("theta")).cx(0, 1)
    options = fq.ExecutionOptions(
        backend="jax",
        device=args.device,
        method="statevector",
        precision="complex64",
        require_gradients=True,
        allow_backend_fallback=False,
    )
    first = fq.run(circuit, options=options, inputs={"theta": theta})
    assert first.statevector().device.type == "cpu"
    assert first.runtime["simulation_engine"] == "jax_statevector"
    assert first.runtime["jax_platform"] == "cpu"
    # Independent reference: cos(theta/2)|00> + sin(theta/2)|11>.
    expected = torch.zeros(1, 4, dtype=torch.complex64)
    expected[0, 0] = (theta.detach() / 2).cos()
    expected[0, 3] = (theta.detach() / 2).sin()
    torch.testing.assert_close(
        first.statevector().detach().cpu(), expected, atol=2e-5, rtol=2e-5
    )

    # A serialized symbolic plan accepts a fresh angle after the SGD update.
    plan = fq.ExecutionPlan.from_dict(first.plan.to_dict())
    replay = fq.run(plan, inputs={"theta": theta})
    torch.testing.assert_close(replay.statevector(), first.statevector())
    optimizer = torch.optim.SGD([theta], lr=0.2)
    loss = first.statevector()[0, 3].abs().square()
    loss.backward()
    torch.testing.assert_close(
        theta.grad, theta.detach().sin() / 2, atol=2e-5, rtol=2e-5
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    updated = fq.run(plan, inputs={"theta": theta})
    assert updated.statevector().device == first.statevector().device
    new_loss = updated.statevector()[0, 3].abs().square()
    assert new_loss.detach().cpu() < loss.detach().cpu()
    new_loss.backward()
    torch.testing.assert_close(
        theta.grad, theta.detach().sin() / 2, atol=2e-5, rtol=2e-5
    )
    print(
        json.dumps(
            {
                "backend": "jax",
                "requested_device": args.device,
                "actual_device": str(first.statevector().device),
                "initial_loss": float(loss.detach().cpu()),
                "updated_loss": float(new_loss.detach().cpu()),
                "theta": float(theta.detach()),
                "gradient": float(theta.grad),
                "replay_verified": True,
                "runtime": dict(first.runtime),
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
