"""Address qubits and multilevel atoms by register, in one circuit."""

import flagquantum as fq


def main() -> None:
    """Prepare a qubit, two entangled qutrits and a four-level mode."""
    spin = fq.Register(1, name="spin")
    atom = fq.Register(2, dim=3, name="atom")
    photon = fq.Register(1, dim=4, name="photon")
    circuit = fq.Circuit(spin, atom, photon)
    circuit.h(spin[0]).fourier(atom[0]).sum_gate(atom[0], atom[1])
    circuit.shift(photon[0])
    result = fq.run(
        circuit,
        outputs=[fq.probabilities(circuit.index(atom[0])), fq.samples()],
        options=fq.ExecutionOptions(shots=8, seed=7),
    )
    print("Local dimensions", circuit.dimensions)
    print("First atom probabilities", result.probabilities)
    print("Samples in register order", result.require_samples()[0])


if __name__ == "__main__":
    main()
