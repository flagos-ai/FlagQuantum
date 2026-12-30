"""Measure both ends of a 64-qutrit GHZ chain with a 16 MiB tensor budget."""

import flagquantum as fq


def main() -> None:
    atoms = fq.Register(64, dim=3, name="atoms")
    c = fq.Circuit(atoms).fourier(atoms[0])
    for i in range(1, len(atoms)):
        c.sum_gate(atoms[i - 1], atoms[i])
    outputs = [
        fq.expectation(fq.Sz(atoms[0]) * fq.Sz(atoms[63]), name="correlation"),
        fq.vn_entropy(atoms[32], log_base=3),
        fq.probabilities((atoms[0], atoms[63])),
    ]
    for method in ("mps", "tensor_network"):
        options = fq.ExecutionOptions(method=method, memory_limit_bytes=16 << 20)
        plan = fq.plan(c, options=options, outputs=outputs)
        result = fq.run(fq.ExecutionPlan.from_json(plan.to_json()))
        print(method, "estimated tensor bytes", plan.summary()["estimated_bytes"])
        print("End correlation", result.require_value().item())
        print("Central site entropy in trits", result.vn_entropy.item())
        print("End populations", result.probabilities.reshape(3, 3))
    c.dephasing(atoms[0], 0.4)
    result = fq.run(
        c,
        options=fq.ExecutionOptions(
            method="tensor_network", memory_limit_bytes=16 << 20
        ),
        outputs=outputs[0],
    )
    print("Correlation after dephasing", result.require_value().item())


if __name__ == "__main__":
    main()
