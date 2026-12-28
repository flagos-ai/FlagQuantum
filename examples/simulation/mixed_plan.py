"""Save and replay a qubit and two qutrits without rebuilding their gates."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import flagquantum as fq


def main() -> None:
    """Verify register layout, resource estimates and deterministic samples."""
    spin = fq.Register(1, name="spin")
    atoms = fq.Register(2, dim=3, name="atoms")
    circuit = fq.Circuit(spin, atoms).h(spin[0])
    circuit.fourier(atoms[0]).sum_gate(atoms[0], atoms[1])
    ir = circuit.to_ir()
    with TemporaryDirectory() as folder:
        source = Path(folder) / "circuit.json"
        source.write_text(ir.to_json(indent=2), encoding="utf-8")
        loaded = fq.CircuitIR.from_json(source.read_text(encoding="utf-8"))
        rebuilt = fq.Circuit.from_ir(loaded)
        print("Registers", [(r.name, r.size, r.dim) for r in rebuilt.registers])
        plan = fq.plan(
            loaded,
            options=fq.ExecutionOptions(shots=16, seed=42, memory_limit_bytes=1 << 20),
            outputs=[fq.probabilities(1), fq.samples()],
        )
        print("State bytes", plan.state_bytes)
        print("Estimated tensor bytes", plan.summary()["estimated_bytes"])
        saved = Path(folder) / "plan.json"
        saved.write_text(plan.to_json(indent=2), encoding="utf-8")
        replay = fq.ExecutionPlan.from_json(saved.read_text(encoding="utf-8"))
        before, after = fq.run(plan), fq.run(replay)
        torch.testing.assert_close(before.statevector(), after.statevector())
        assert torch.equal(before.require_samples(), after.require_samples())
        print("First atom probabilities", after.probabilities)
        print("Identical samples", after.require_samples().shape)


if __name__ == "__main__":
    main()
