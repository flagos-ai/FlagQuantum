"""Train a shared angle on a batch of two-qutrit inputs."""

import torch

import flagquantum as fq


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    atoms = fq.Register(2, dim=3, name="atoms")

    def build(weights: torch.Tensor, x: torch.Tensor) -> fq.Circuit:
        c = fq.Circuit(atoms, bsz=x.numel(), device=x.device)
        return c.givens(atoms[0], levels=(0, 2), theta=x + weights[0]).sum_gate(*atoms)

    model = fq.Module(
        build,
        1,
        device=device,
        dtype=torch.float64,
        policy=fq.RuntimePolicy(observable="hamiltonian"),
        hamiltonian=fq.Sz(atoms[1]),
    )
    x = torch.linspace(0.1, 0.4, 128, device=device, dtype=torch.float64)
    history = fq.train(
        model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        inputs=x,
        objective=lambda values: values.mean(),
        steps=15,
    )
    print(device, model(x).shape, history.losses[0], history.losses[-1])


if __name__ == "__main__":
    main()
