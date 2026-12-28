"""Fit two Z expectations on a fixed batch with a native quantum module.

Run from a checkout with python -m examples.training.first_quantum_model.
"""

from __future__ import annotations

import torch

import flagquantum as fq


def circuit(parameters: torch.Tensor, inputs: torch.Tensor) -> fq.Circuit:
    """Encode one angle per row and share two trainable rotations across rows."""
    program = fq.Circuit(2, bsz=inputs.shape[0], device=parameters.device)
    program.ry(0, inputs[:, 0] + parameters[0]).cx(0, 1)
    return program.ry(1, parameters[1])


def train_model() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the loss curve, first gradient and total parameter change."""
    inputs = torch.tensor([[-1.0], [-0.5], [0.25], [1.0]])
    signal = torch.cos(inputs[:, 0] + 0.4)
    targets = torch.stack((signal, 0.5 * signal), dim=1)
    model = fq.Module(
        circuit,
        2,
        init=torch.tensor([-0.2, 0.5]),
        policy=fq.RuntimePolicy(observable="z", observable_qubits=(0, 1)),
    )
    weights = next(model.parameters())
    initial = weights.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    losses = []
    first_gradient = None
    for _ in range(40):
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = (predictions - targets).square().mean()
        losses.append(loss.detach())
        loss.backward()
        if first_gradient is None:
            if weights.grad is None:
                raise RuntimeError("the loss has no gradient for the quantum weights")
            first_gradient = weights.grad.detach().clone()
        optimizer.step()
    if first_gradient is None:
        raise RuntimeError("training did not start")
    with torch.no_grad():
        losses.append((model(inputs) - targets).square().mean())
    return torch.stack(losses), first_gradient, weights.detach() - initial


if __name__ == "__main__":
    curve, gradient, change = train_model()
    print(f"Initial loss {curve[0]:.6f} | Final loss {curve[-1]:.6f}")
    print(f"First gradient norm {gradient.norm():.6f}")
    print(f"Parameter change norm {change.norm():.6f}")
