"""Compare CPU feedback distributions at two depths and shot counts."""

from time import perf_counter

import torch

from flagquantum.dynamic import DynamicCircuit
from flagquantum.runtime.dynamic.execution import run_dynamic
from flagquantum.simulation.statevector.branch_sampling import sample_branches


def compare(depth: int, shots: int) -> None:
    """Report elapsed times and total variation between independently sampled runs."""
    circuit = DynamicCircuit(2)
    for _ in range(depth):
        circuit.h(0).measure(0).conditional("x", 1, classical_bit=0)
    start = perf_counter()
    branch = sample_branches(circuit, shots=shots, seed=18)
    split = perf_counter()
    reference = run_dynamic(circuit, shots=shots, seed=22, strategy="trajectory")
    end = perf_counter()

    def frequency(bits: torch.Tensor) -> torch.Tensor:
        return (
            torch.bincount(bits.reshape(-1, 2) @ torch.tensor([2, 1]), minlength=4)
            / shots
        )

    distance = (
        frequency(branch.samples) - frequency(reference.samples)
    ).abs().sum() / 2
    print(
        f"{depth=} {shots=} leaves={branch.populated_leaves} pending={branch.peak_pending_states} "
        f"branch_s={split - start:.5f} reference_s={end - split:.5f} TV={distance.item():.4f}"
    )


if __name__ == "__main__":
    for depth in (1, 3):
        for shots in (128, 1024):
            compare(depth, shots)
