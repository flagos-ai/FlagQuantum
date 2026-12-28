"""Train a two-qutrit circuit to increase the probability of observing 22."""

import torch

import flagquantum as fq


def main() -> None:
    """Print the joint probability before and after ten SGD updates."""
    theta = torch.nn.Parameter(torch.tensor(0.7, dtype=torch.float64))
    circuit = fq.experimental.simulation.QuditCircuit((3, 3))
    circuit.rxy(0, levels=(0, 2), theta=theta)
    circuit.sum_gate(0, 1)
    optimizer = torch.optim.SGD([theta], lr=0.5)
    print(f"Initial P(22) = {circuit.run().probabilities()[8].item():.6f}")
    for _ in range(10):
        optimizer.zero_grad()
        loss = 1 - circuit.run().probabilities()[8]
        loss.backward()
        optimizer.step()
    print(f"Final P(22) = {circuit.run().probabilities()[8].item():.6f}")


if __name__ == "__main__":
    main()
