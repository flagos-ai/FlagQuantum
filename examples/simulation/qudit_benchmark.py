"""Compare per-batch median forward time, with construction outside timing."""

from statistics import median
from time import perf_counter

import torch

import flagquantum as fq


def benchmark(device: str, batch: int = 128, repeats: int = 15) -> None:
    angles = torch.linspace(0.05, 0.7, batch, dtype=torch.float64, device=device)

    def prepare(theta: torch.Tensor) -> fq.Circuit:
        c = fq.Circuit(dimensions=(3, 3, 3, 3), bsz=theta.numel(), device=device)
        for i in range(4):
            c.givens(i, theta=theta, levels=(0, 2))
        return c.sum_gate(0, 1).sum_gate(2, 3)

    mixed = prepare(angles)
    singles = [prepare(x) for x in angles]
    qubits = fq.Circuit(7, bsz=batch, dtype=torch.complex128, device=device)
    for i in range(4):
        qubits.ry(i, angles * 2)
    qubits.cx(0, 1).cx(2, 3)

    def serial() -> torch.Tensor:
        return torch.cat([c.state(refresh=True) for c in singles])

    def sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()

    torch.testing.assert_close(mixed.state(), serial())
    for label, fn in (
        ("qutrit batch D=81", mixed.state),
        ("qutrit loop D=81", serial),
        ("qubit batch D=128", lambda: qubits.state(refresh=True)),
    ):
        for _ in range(3):
            fn()
        sync()
        times = []
        for _ in range(repeats):
            start = perf_counter()
            fn()
            sync()
            times.append((perf_counter() - start) * 1000)
        print(device, label, batch, "items", round(median(times), 4), "ms")


if __name__ == "__main__":
    print("Torch", torch.__version__, "threads", torch.get_num_threads())
    benchmark("cpu")
    if torch.cuda.is_available():
        benchmark("cuda")
