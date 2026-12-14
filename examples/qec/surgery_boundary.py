"""Flagged distance-three surgery with destructive Bell readout on a local CPU."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from examples.qec.encoded_surgery import _CODE, _cnot, _initialize
from examples.qec.surgery_extraction import (
    _ANCILLA,
    _score,
    _single_faults,
    _write_faults,
)
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import compile_stim_sampler, stim_circuit_to_dem_text

if TYPE_CHECKING:
    import stim
    import torch

_FLAG = 33
# Each truncated check extends onto the two adjacent bridge sites.
_EXTENSIONS = {
    "X": {(7, 8): (28, 29), (9, 10): (27, 28)},
    "Z": {(12, 15): (28, 29), (20, 23): (27, 28)},
}


def _detector(circuit: stim.Circuit, *indices: int) -> None:
    import stim

    n = circuit.num_measurements
    circuit.append("DETECTOR", [stim.target_rec(i - n) for i in indices])


def _cx(
    circuit: stim.Circuit, pair: tuple[int, int], p: float, label: str = ""
) -> None:
    circuit.append("CX", pair, tag=label)
    circuit.append("DEPOLARIZE2", pair, p)


def _measure(
    circuit: stim.Circuit, axis: str, wires: tuple[int, ...], p: float, label: str = ""
) -> int:
    """Bracket the middle two data interactions to detect propagating hooks."""
    x = axis == "X"
    flagged = len(wires) == 4
    circuit.append("RX" if x else "R", [_ANCILLA])
    if flagged:
        circuit.append("R" if x else "RX", [_FLAG])
    for i, wire in enumerate(wires):
        if flagged and i in (1, 3):
            _cx(circuit, (_ANCILLA, _FLAG) if x else (_FLAG, _ANCILLA), p)
        pair = (_ANCILLA, wire) if x else (wire, _ANCILLA)
        _cx(circuit, pair, p, label)
    if flagged:
        circuit.append("M" if x else "MX", [_FLAG])
        _detector(circuit, circuit.num_measurements - 1)
    circuit.append("MX" if x else "M", [_ANCILLA])
    return circuit.num_measurements - 1


def _checks(
    circuit: stim.Circuit, base: int, p: float, extend: str = "", label: str = ""
) -> list[int]:
    records = []
    for check in _CODE.stabilizers:
        axis = "X" if check.x_qubits else "Z"
        wires = tuple(base + i for i in check.x_qubits or check.z_qubits)
        if axis == extend:
            wires += _EXTENSIONS[axis].get(wires, ())
        records.append(_measure(circuit, axis, wires, p, label))
    return records


def _merge(circuit: stim.Circuit, op: stim.CircuitInstruction, p: float) -> list[int]:
    """Interleave the four random seam checks with all 16 known checks."""
    groups = op.target_groups()
    dual = groups[0][0].is_x_target
    axis = "X" if dual else "Z"
    previous: list[int] = []
    for cycle in range(3):
        current = []
        for i, group in enumerate(groups):
            label = f"{axis}-{i}-{cycle}"
            last = _measure(circuit, axis, tuple(t.value for t in group), p, label)
            if cycle:
                _detector(circuit, previous[i], last)
            current.append(last)
        previous = current
        for base in (9, 18) if dual else (0, 9):
            for record in _checks(circuit, base, p, "Z" if dual else "X"):
                _detector(circuit, record)
    return previous


def _auxiliary(circuit: stim.Circuit, p: float) -> int:
    """Cross-check the auxiliary logical Z with a destructive data readout."""
    for record in _checks(circuit, 9, p):
        _detector(circuit, record)
    for cycle in range(3):
        last = _measure(circuit, "Z", (9, 10, 11), p, "aux")
        if cycle:
            _detector(circuit, last - 1, last)
    circuit.append("M", range(9, 18))
    for check in _CODE.stabilizers:
        if check.z_qubits:
            _detector(circuit, *(last + 1 + i for i in check.z_qubits))
    _detector(circuit, last, last + 1, last + 2, last + 3)
    return last


def _protocol(p: float, *, defer: bool) -> tuple[stim.Circuit, list[int]]:
    """Optionally defer only the final logical X and Z byproducts."""
    import stim

    circuit = stim.Circuit()
    records: list[int] = []
    for op in _cnot():
        if op.name in ("R", "RX"):
            circuit.append(op)
        elif op.name == "MPP" and op.num_measurements == 4:
            records.extend(_merge(circuit, op, p))
        elif op.name in ("M", "MX"):
            for wire in op.targets_copy():
                for cycle in range(3):
                    circuit.append(op.name, [wire])
                    last = circuit.num_measurements - 1
                    if cycle:
                        _detector(circuit, last - 1, last)
                records.append(last)
        elif op.name in ("CX", "CZ"):
            if defer and len(records) == 15:
                continue
            for bit, wire in op.target_groups():
                offset = records[bit.value] - circuit.num_measurements
                circuit.append(op.name, [stim.target_rec(offset), wire])
        elif op.name == "MPP" and op.num_measurements == 1:
            records.append(_auxiliary(circuit, p))
        else:
            raise ValueError(f"unsupported surgery instruction {op}")
    return circuit, records


def _surgery(p: float) -> stim.Circuit:
    """Keep immediate physical feedback for the original Bell experiment."""
    return _protocol(p, defer=False)[0]


def _output(circuit: stim.Circuit, p: float) -> None:
    previous: list[int] = []
    for _ in range(3):
        current = _checks(circuit, 0, p, label="output") + _checks(
            circuit, 18, p, label="output"
        )
        for i, record in enumerate(current):
            if previous:
                _detector(circuit, previous[i], record)
            else:
                _detector(circuit, record)
        previous = current


def _bell(circuit: stim.Circuit, p: float) -> None:
    """Read transversal XX and ZZ pairs, including the nine noisy CNOTs."""
    import stim

    for i in range(9):
        _cx(circuit, (i, i + 18), p)
    start = circuit.num_measurements
    circuit.append("MX", range(9))
    circuit.append("M", range(18, 27))
    for check in _CODE.stabilizers:
        base = start if check.x_qubits else start + 9
        _detector(circuit, *(base + i for i in check.x_qubits or check.z_qubits))
    for index, support in enumerate(((9, 10, 11), (0, 3, 6))):
        circuit.append(
            "OBSERVABLE_INCLUDE", [stim.target_rec(i - 18) for i in support], index
        )


def _experiment(p: float) -> stim.Circuit:
    circuit = _initialize("+", "0", 42).current_inverse_tableau().inverse().to_circuit()
    circuit += _surgery(p)
    _output(circuit, p)
    _bell(circuit, p)
    return circuit


def _mask(indices: tuple[int, ...]) -> int:
    return sum(1 << i for i in indices)


def _pair_prediction(syndrome: int, table: dict[int, tuple[int, float]]) -> int | None:
    """Accumulate independent DEM odds by frame for unordered pairs."""
    scores: dict[int, float] = {}
    for first, (frame, odds) in table.items():
        second = syndrome ^ first
        if second <= first or second not in table:
            continue
        other, weight = table[second]
        result = frame ^ other
        scores[result] = scores.get(result, 0.0) + odds * weight
    if not scores:
        return None
    return max(scores, key=lambda frame: (scores[frame], -frame))


def _component_prediction(
    signature: int, neighbors: list[int], table: dict[int, tuple[int, float]]
) -> int | None:
    """Try separated groups of active detectors after whole-shot matching fails."""
    remaining = signature
    result = 0
    while remaining:
        frontier = remaining & -remaining
        component = 0
        while frontier:
            bit = frontier & -frontier
            component |= bit
            remaining ^= bit
            frontier = (frontier | neighbors[bit.bit_length() - 1]) & remaining
        if component == signature:
            return None
        if component in table:
            result ^= table[component][0]
        else:
            candidate = _pair_prediction(component, table)
            if candidate is None:
                return None
            result ^= candidate
    return result


def _decode(
    model: DetectorErrorModel,
    detectors: torch.Tensor,
    *,
    pairs: bool = False,
    components: bool = False,
) -> tuple[torch.Tensor, int]:
    """Prefer exact single signatures. Count unmatched rows and retain raw bits."""
    import torch

    if components and not pairs:
        raise ValueError("component decoding requires pair search")
    neighbors = [0] * model.num_detectors
    table: dict[int, tuple[int, float]] = {}
    for error in model.errors:
        key = _mask(error.detectors)
        if not key or key in table:
            raise ValueError("expected distinct nonempty single-fault signatures")
        if error.error_id is not None or not 0 < error.probability < 1:
            raise ValueError("expected independent DEM errors with finite odds")
        if components:
            for event in error.detectors:
                neighbors[event] |= key
        table[key] = (
            _mask(error.observables),
            error.probability / (1 - error.probability),
        )
    predictions = torch.zeros((len(detectors), model.num_observables), dtype=torch.bool)
    unknown = 0
    for i, row in enumerate(detectors):
        signature = _mask(tuple(row.nonzero().flatten().tolist()))
        if not signature:
            continue
        if signature in table:
            frame = table[signature][0]
        elif pairs and (candidate := _pair_prediction(signature, table)) is not None:
            frame = candidate
        elif (
            components
            and (separate := _component_prediction(signature, neighbors, table))
            is not None
        ):
            frame = separate
        else:
            unknown += 1
            continue
        for bit in range(model.num_observables):
            if frame & (1 << bit):
                predictions[i, bit] = True
    return predictions, unknown


def main() -> None:
    """Compare exhaustive individual faults and sampled independent noise."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faults", type=Path, help="New path for the exhaustive CSV")
    args = parser.parse_args()
    circuit = _experiment(0.001)
    text = str(circuit)
    model = DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(text))
    detectors, flips = _single_faults(circuit)
    predictions, unknown = _decode(model, detectors)
    print("Single faults", _score(detectors, flips, predictions), "unseen", unknown)
    if args.faults:
        _write_faults(args.faults, circuit, detectors, flips, predictions)
    with compile_stim_sampler(text, seed=42) as sampler:
        batch = sampler.sample(shots=10000)
        for pairs in (False, True):
            predictions, unknown = _decode(model, batch.detectors, pairs=pairs)
            print(
                f"Independent noise, pairs={pairs}",
                _score(batch.detectors, batch.observables, predictions),
                "unseen",
                unknown,
            )


if __name__ == "__main__":
    main()
