"""Optimize a pair of spin-one atoms and replay the final measurements."""

import math

import torch

import flagquantum as fq


def main() -> None:
    atoms = fq.Register(2, dim=3, name="atoms")
    a, b = atoms
    h = sum(op(a) * op(b) for op in (fq.Sx, fq.Sy, fq.Sz))
    theta = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([theta], lr=0.12)

    def prepare() -> fq.Circuit:
        # cos(theta) (|02> + |20>)/sqrt(2) - sin(theta) |11>
        c = fq.Circuit(atoms).givens(a, theta=-theta, levels=(0, 1))
        c.givens(a, theta=math.pi / 4, levels=(0, 2)).sum_gate(a, b)
        return c.unitary(b, matrix=torch.eye(3, dtype=torch.complex128).flip(0))

    for _ in range(25):
        optimizer.zero_grad()
        result = fq.run(prepare(), outputs=fq.expectation(h))
        assert result.value is not None
        result.value.sum().backward()
        optimizer.step()
    outputs = [
        fq.expectation(h, name="energy"),
        fq.vn_entropy(a, log_base=3, name="entropy"),
        fq.density_matrix(a),
        fq.probabilities(atoms),
    ]
    plan = fq.plan(prepare(), outputs=outputs)
    final = fq.run(fq.ExecutionPlan.from_json(plan.to_json()))
    print("Energy", final.measurement("energy").value.item())
    print("One-site entropy in trits", final.measurement("entropy").value.item())


if __name__ == "__main__":
    main()
