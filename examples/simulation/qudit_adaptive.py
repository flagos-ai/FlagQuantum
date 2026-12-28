"""Compare exact auto selection with a bounded, rank-one approximation."""

import flagquantum as fq
from flagquantum.experimental.simulation import QuditOptions


def main() -> None:
    circuit = (
        fq.Circuit(dimensions=(3, 3)).givens(0, levels=(0, 2), theta=0.1).sum_gate(0, 1)
    )
    exact = circuit.run(options=fq.ExecutionOptions(method="auto"))
    print(exact.runtime["method"], exact.runtime["exact_estimates"])
    options = QuditOptions(
        method="mps", allow_approximate=True, max_bond=1, max_trace_distance=0.11
    )
    result = fq.run(circuit.plan(options=options))
    print(result.runtime["max_bond"], result.accuracy)


if __name__ == "__main__":
    main()
