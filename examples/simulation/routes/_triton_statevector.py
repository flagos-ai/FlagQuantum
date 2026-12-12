"""Shared training and replay example for Triton statevector execution."""

from __future__ import annotations

import argparse
import json
from typing import Literal

import torch

import flagquantum as fq


def train_and_replay(device_family: Literal["cuda", "flagos"]) -> None:
    parser = argparse.ArgumentParser(
        description=f"Train and replay a two-qubit Triton circuit on {device_family}."
    )
    parser.add_argument("--device", default=device_family)
    args = parser.parse_args()
    if args.device.split(":", 1)[0] != device_family:
        parser.error(f"--device must select the {device_family} device family")

    # Resolve the physical device through the same platform adapter as Runtime.
    from flagquantum.compute.local import resolve_platform_device

    physical_device = resolve_platform_device(args.device)
    if physical_device.type == "cpu":
        raise RuntimeError("The accelerator route resolved to CPU")
    if physical_device.index is None:
        physical_device = torch.empty(0, device=physical_device).device
    if ":" in args.device:
        assert physical_device.index == int(args.device.split(":", 1)[1])

    # CPU scalar inputs retain gradients through device transfers.
    theta = torch.nn.Parameter(torch.tensor(0.7))
    circuit = fq.Circuit(2).ry(0, fq.Parameter("theta")).cx(0, 1)
    options = fq.ExecutionOptions(
        backend="triton",
        device=args.device,
        method="statevector",
        precision="complex64",
        require_gradients=True,
        allow_backend_fallback=False,
    )
    first = fq.run(circuit, options=options, inputs={"theta": theta})
    assert first.statevector().device == physical_device
    if device_family == "cuda":
        assert first.runtime["simulation_engine"] == "triton_cuda_statevector"
        assert first.runtime["compiler_target"] == "cuda"
    else:
        assert first.runtime["simulation_engine"] == "triton_tle_statevector"
        assert first.runtime["compiler_distribution"] == "flagtree"
        assert first.runtime["compiler_target"]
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
                "backend": "triton",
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
