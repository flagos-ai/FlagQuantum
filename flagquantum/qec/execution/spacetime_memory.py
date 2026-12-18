"""Reorder a noisy memory DEM while preserving cross-round measurements."""

from __future__ import annotations

from flagquantum.qec.circuits.memory import MemoryCircuit
from flagquantum.qec.dem.model import DemError, DetectorErrorModel
from flagquantum.qec.noise import PhenomenologicalNoise


def spacetime_dem(
    memory: MemoryCircuit, noise: PhenomenologicalNoise
) -> tuple[DetectorErrorModel, tuple[int, ...]]:
    """Retain every Z check through time and discard only independent components."""
    original = DetectorErrorModel.from_memory_circuit(memory, noise=noise)
    if (
        memory.readout_basis != "z"
        or original.num_observables != 1
        or original.exclusive_groups()
    ):
        raise ValueError("requires independent one-logical Z memory")
    order: list[int] = []
    for check in memory.code.checks:
        if not check.stabilizer.z_qubits:
            continue
        indices = [
            i
            for i, d in enumerate(memory.detectors.detectors)
            if any(ref.qubit == check.ancilla_qubit for ref in d.parity)
        ]
        if len(indices) != memory.rounds + 1:
            raise ValueError("expected every round and the terminal Z check")
        order.extend(reversed(indices))
    mapping = {d: i for i, d in enumerate(order)}
    if not mapping or len(mapping) != len(order):
        raise ValueError("ambiguous detector layout")
    errors = []
    for e in original.errors:
        targets = tuple(mapping[d] for d in e.detectors if d in mapping)
        if len(targets) != len(e.detectors):
            if targets or e.observables:
                raise ValueError(
                    "excluded detectors share a fault with the retained memory"
                )
            continue
        errors.append(DemError(e.probability, targets, e.observables))
    return DetectorErrorModel(len(order), 1, tuple(errors)), tuple(order)
