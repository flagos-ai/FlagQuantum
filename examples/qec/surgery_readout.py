"""Three repeated projective readouts per surgery outcome, with classical feedback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from examples.qec.encoded_surgery import _cnot, _initialize, _logical
from flagquantum.qec import DecodingGraph, DetectorErrorModel
from flagquantum.qec.adapters.stim import compile_stim_sampler, stim_circuit_to_dem_text
from flagquantum.qec.decoders.sparse_blossom import SparseBlossomDecoder

if TYPE_CHECKING:
    import stim


def _schedule(*, flips: tuple[int, ...] = (), probability: float = 0.0) -> stim.Circuit:
    """Repeat each of 15 commuting-group members before using its last record.

    Raw index 3*i+t addresses repetition t of original result i. Each check
    compares adjacent observations. The two detectors ignore the random sign
    of the first projection. This transformation only handles this fixed CNOT.
    """
    import stim

    if any(type(i) is not int or not 0 <= i < 45 for i in flips):
        raise ValueError("readout indices must be integers from 0 to 44")
    if len(set(flips)) != len(flips) or (flips and probability):
        raise ValueError("choose unique forced indices or independent flips")
    if not 0 <= probability < 0.5:
        raise ValueError("expected an independent error probability in [0, 0.5)")
    circuit = stim.Circuit()
    index = 0
    for op in _cnot():
        if op.name in ("R", "RX"):
            circuit.append(op)
        elif op.name in ("CX", "CZ"):
            for record, wire in op.target_groups():
                # Last of each triple relative to the end of the current group.
                circuit.append(op.name, [stim.target_rec(3 * record.value + 2), wire])
        elif op.name in ("MPP", "MX", "M"):
            for group in op.target_groups():
                targets = []
                for target in group:
                    if targets:
                        targets.append(stim.target_combiner())
                    targets.append(target)
                for _ in range(3):
                    circuit.append(
                        op.name, targets, 1.0 if index in flips else probability
                    )
                    index += 1
                for offset in (-3, -2):
                    circuit.append(
                        "DETECTOR",
                        [stim.target_rec(offset), stim.target_rec(offset + 1)],
                    )
        else:
            raise ValueError(f"unsupported surgery operation {op.name}")
    return circuit


def _feedback(sim: stim.TableauSimulator, circuit: stim.Circuit) -> tuple[bool, ...]:
    """Apply feedback to a fresh input tableau using only records seen so far."""
    import stim

    if sim.current_measurement_record():
        raise ValueError("expected an empty measurement record")
    events = []
    decoded = []
    for op in circuit:
        if op.name == "DETECTOR":
            bits = sim.current_measurement_record()
            a, b = op.targets_copy()
            events.append(bits[a.value] ^ bits[b.value])
            if len(events) % 2 == 0:
                # Only syndrome 01 puts a single error on the last readout.
                decoded.append(bits[-1] ^ (events[-1] and not events[-2]))
        elif op.name in ("CX", "CZ"):
            for record, wire in op.target_groups():
                if record.value % 3 != 2:
                    raise ValueError("feedback must address the last bit of a triple")
                if decoded[record.value // 3]:
                    sim.do(stim.CircuitInstruction(op.name[1], [wire]))
        else:
            sim.do(op)
    return tuple(events)


def _bell_text(probability: float) -> str:
    """Use raw last-bit feedback for an independent offline matching comparison."""
    import stim

    sim = _initialize("+", "0", seed=42)
    circuit = sim.current_inverse_tableau().inverse().to_circuit()
    circuit += _schedule(probability=probability)
    for index, axis in enumerate(("Z", "X")):
        circuit += stim.Circuit("MPP " + _logical(0, axis) + "*" + _logical(18, axis))
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], index)
    return str(circuit)


def _paired_failures(text: str, shots: int) -> tuple[int, int]:
    """Count any Bell flip before and after matching on exactly the same shots."""
    model = DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(text))
    decoder = SparseBlossomDecoder(DecodingGraph.from_detector_error_model(model))
    with compile_stim_sampler(text, seed=42) as sampler:
        batch = sampler.sample(shots=shots)
        prediction = decoder.decode_batch(batch.detectors)
        residual = batch.observables ^ prediction
        return int(batch.observables.any(dim=1).sum()), int(residual.any(dim=1).sum())


def main() -> None:
    """Replay the missed fault, then estimate residual Bell errors with matching."""
    import stim

    for flips in ((), (42,), (43,), (44,), (43, 44), (42, 43, 44)):
        sim = _initialize("+", "0", seed=42)
        events = _feedback(sim, _schedule(flips=flips))
        zz = sim.peek_observable_expectation(stim.PauliString("Z0*Z1*Z2*Z18*Z19*Z20"))
        print(
            f"flips={flips} final detectors={tuple(map(int, events[-2:]))} ZZ={zz:+d}"
        )
    raw, residual = _paired_failures(_bell_text(0.01), 10000)
    print(
        f"Bell failures at p=0.01, raw={raw}/10000, offline matching={residual}/10000"
    )


if __name__ == "__main__":
    main()
