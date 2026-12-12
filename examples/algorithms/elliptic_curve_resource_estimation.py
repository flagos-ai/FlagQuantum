"""Append the existing ECC operation and print native analytical costs separately.

Run: python -m examples.algorithms.elliptic_curve_resource_estimation
"""

from collections import Counter

from flagquantum.algorithms.cryptography.elliptic_curve_addition import (
    EllipticCurveAddition,
)
from flagquantum.algorithms.cryptography.elliptic_curve_resource_cost import (
    elliptic_curve_addition_qec_cost,
)
from flagquantum.dynamic import DynamicCircuit


def main() -> None:
    op = EllipticCurveAddition(3, 3)
    work, slots = op.workspace_requirements()
    wires = tuple(range(5 * op.width + work))
    names = ("a", "b", "x", "y", "lam_r")
    words = {
        name: wires[index * op.width : (index + 1) * op.width]
        for index, name in enumerate(names)
    }
    circuit = DynamicCircuit(len(wires))
    circuit.append(
        op.make_on(
            **words, workspace=wires[5 * op.width :], classical_bits=tuple(range(slots))
        )
    )
    counts = Counter(gate.name for gate in circuit.to_ir().instructions)
    print("Measured primitive IR:", dict(counts))
    print(
        "Source default QEC model:",
        elliptic_curve_addition_qec_cost(op.width, op.modulus, op.window),
    )
    print("Physical cleanup retains the operation's documented input promises.")


if __name__ == "__main__":
    main()
