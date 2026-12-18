"""Gate-level extraction on a fixed surgery CNOT with ideal Bell boundaries."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import TYPE_CHECKING

from examples.qec.encoded_surgery import _CODE, _CONTROL, _TARGET, _initialize, _logical
from examples.qec.surgery_readout import _schedule
from flagquantum.qec import DetectorErrorModel, get_decoder
from flagquantum.qec.adapters.stim import compile_stim_sampler, stim_circuit_to_dem_text

if TYPE_CHECKING:
    import stim
    import torch

# The reference-pair tests use qubits 30 and 31.
_ANCILLA = 32


def _extract(
    circuit: stim.Circuit, axis: str, wires: tuple[int, ...], probability: float
) -> None:
    """Measure a homogeneous Pauli product using one freshly reset ancilla."""
    if (
        axis not in ("X", "Z")
        or not wires
        or _ANCILLA in wires
        or len(set(wires)) != len(wires)
    ):
        raise ValueError("expected a nonempty X or Z product on data wires")
    x_basis = axis == "X"
    circuit.append("RX" if x_basis else "R", [_ANCILLA])
    for wire in wires:
        pair = [_ANCILLA, wire] if x_basis else [wire, _ANCILLA]
        circuit.append("CX", pair)
        circuit.append("DEPOLARIZE2", pair, probability)
    circuit.append("MX" if x_basis else "M", [_ANCILLA])


def _gate_schedule(probability: float) -> stim.Circuit:
    """Keep all 45 record positions while replacing the surgery products."""
    import stim

    circuit = stim.Circuit()
    for op in _schedule():
        if op.name != "MPP":
            circuit.append(op)
            continue
        for group in op.target_groups():
            if all(t.is_x_target for t in group):
                axis = "X"
            elif all(t.is_z_target for t in group):
                axis = "Z"
            else:
                raise ValueError("unsupported surgery product")
            _extract(circuit, axis, tuple(t.value for t in group), probability)
    return circuit


def _output_checks(circuit: stim.Circuit, probability: float) -> None:
    """Compare both output patches to the code space, then to the prior round."""
    import stim

    stride = 2 * len(_CODE.stabilizers)
    for cycle in range(3):
        for base in (_CONTROL, _TARGET):
            for check in _CODE.stabilizers:
                axis = "X" if check.x_qubits else "Z"
                wires = tuple(base + i for i in check.x_qubits or check.z_qubits)
                _extract(circuit, axis, wires, probability)
                records = [stim.target_rec(-1)]
                if cycle:
                    records.append(stim.target_rec(-1 - stride))
                circuit.append("DETECTOR", records)


def _experiment(probability: float) -> stim.Circuit:
    """Keep ideal state preparation and terminal Bell observables outside noise."""
    import stim

    sim = _initialize("+", "0", seed=42)
    circuit = sim.current_inverse_tableau().inverse().to_circuit()
    circuit += _gate_schedule(probability)
    _output_checks(circuit, probability)
    for index, axis in enumerate(("Z", "X")):
        product = _logical(_CONTROL, axis) + "*" + _logical(_TARGET, axis)
        circuit += stim.Circuit("MPP " + product)
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], index)
    return circuit


def _single_faults(circuit: stim.Circuit) -> tuple[torch.Tensor, torch.Tensor]:
    """Lane 15*g+k injects Pauli pair k+1 after extraction CNOT g."""
    import stim
    import torch

    count = 15 * sum(op.name == "DEPOLARIZE2" for op in circuit)
    # Each lane stays in the identity frame until its unique fault. Suppress
    # random stabilizer products so setting a flip cannot overwrite a frame.
    sim = stim.FlipSimulator(batch_size=count, disable_stabilizer_randomization=True)
    lane = 0
    for op in circuit:
        if op.name != "DEPOLARIZE2":
            sim.do(op)
            continue
        first, second = op.targets_copy()
        for pair in range(1, 16):
            left, right = divmod(pair, 4)
            sim.set_pauli_flip(left, qubit_index=first.value, instance_index=lane)
            sim.set_pauli_flip(right, qubit_index=second.value, instance_index=lane)
            lane += 1
    return (
        torch.from_numpy(sim.get_detector_flips().T.copy()),
        torch.from_numpy(sim.get_observable_flips().T.copy()),
    )


def _predictions(model: DetectorErrorModel, detectors: torch.Tensor) -> torch.Tensor:
    """Decode distinct space-time syndromes once, preserving shot multiplicity."""
    import torch

    decoder = get_decoder("belief_propagation_osd", model)
    unique, inverse = torch.unique(detectors, dim=0, return_inverse=True)
    frames = torch.zeros((len(unique), 2), dtype=torch.bool)
    for index, row in enumerate(unique):
        result = decoder.decode(row.nonzero().flatten().tolist())
        for observable in result.observables:
            frames[index, observable] = True
    return frames[inverse]


def _score(
    detectors: torch.Tensor, observables: torch.Tensor, predictions: torch.Tensor
) -> dict[str, int]:
    """Count Bell parity failures, including new errors introduced by decoding."""
    raw = observables.any(dim=1)
    residual = (observables ^ predictions).any(dim=1)
    return {
        "total": len(raw),
        "raw": int(raw.sum()),
        "silent": int((raw & ~detectors.any(dim=1)).sum()),
        "corrected": int((raw & ~residual).sum()),
        "introduced": int((~raw & residual).sum()),
        "residual": int(residual.sum()),
    }


def _write_faults(
    path: Path,
    circuit: stim.Circuit,
    detectors: torch.Tensor,
    observables: torch.Tensor,
    predictions: torch.Tensor,
) -> None:
    """Index each single fault by its extraction gate and ordered Pauli pair."""
    gates = [op.targets_copy() for op in circuit if op.name == "DEPOLARIZE2"]
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            (
                "lane",
                "gate",
                "control",
                "target",
                "pauli",
                "detectors",
                "zz",
                "xx",
                "predicted_zz",
                "predicted_xx",
                "residual",
            )
        )
        for lane, row in enumerate(detectors):
            gate, offset = divmod(lane, 15)
            control, target = gates[gate]
            a, b = divmod(offset + 1, 4)
            events = " ".join(f"D{i}" for i in row.nonzero().flatten().tolist())
            actual = observables[lane]
            guess = predictions[lane]
            writer.writerow(
                (
                    lane,
                    gate,
                    control.value,
                    target.value,
                    "IXYZ"[a] + "IXYZ"[b],
                    events,
                    *map(int, actual),
                    *map(int, guess),
                    int((actual ^ guess).any()),
                )
            )


def main() -> None:
    """Contrast exhaustive single faults with independent two-qubit noise."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--faults", type=Path, help="Write the single-fault table to a new CSV file"
    )
    args = parser.parse_args()
    circuit = _experiment(0.001)
    text = str(circuit)
    model = DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(text))
    detectors, observables = _single_faults(circuit)
    predictions = _predictions(model, detectors)
    print("Single faults", _score(detectors, observables, predictions))
    if args.faults is not None:
        _write_faults(args.faults, circuit, detectors, observables, predictions)
    with compile_stim_sampler(text, seed=42) as sampler:
        batch = sampler.sample(shots=10000)
        predictions = _predictions(model, batch.detectors)
        print(
            "Independent noise", _score(batch.detectors, batch.observables, predictions)
        )


if __name__ == "__main__":
    main()
