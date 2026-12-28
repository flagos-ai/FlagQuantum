"""Train a two-qutrit circuit to increase the probability of observing 22."""

import torch

import flagquantum as fq


def main() -> None:
    """Print the joint probability before and after ten SGD updates."""
    theta = torch.nn.Parameter(torch.tensor(0.7, dtype=torch.float64))
    atoms = fq.Register(2, dim=3, name="atoms")
    circuit = fq.Circuit(atoms)
    circuit.rxy(atoms[0], levels=(0, 2), theta=theta)
    circuit.sum_gate(atoms[0], atoms[1])
    optimizer = torch.optim.SGD([theta], lr=0.5)
    print(
        f"Initial P(22) = {fq.run(circuit, outputs=fq.probabilities()).probabilities[0, 8].item():.6f}"
    )
    for _ in range(10):
        optimizer.zero_grad()
        loss = 1 - fq.run(circuit, outputs=fq.probabilities()).probabilities[0, 8]
        loss.backward()
        optimizer.step()
    print(
        f"Final P(22) = {fq.run(circuit, outputs=fq.probabilities()).probabilities[0, 8].item():.6f}"
    )


if __name__ == "__main__":
    main()
