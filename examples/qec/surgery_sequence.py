"""Reuse two encoded patches through a CNOT sequence with a deferred Pauli frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from examples.qec.encoded_surgery import _CODE, _initialize, _logical
from examples.qec.surgery_boundary import (
    _checks,
    _decode,
    _detector,
    _measure,
    _output,
    _protocol,
)
from examples.qec.surgery_extraction import _score
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import compile_stim_sampler, stim_circuit_to_dem_text

if TYPE_CHECKING:
    import stim

_BASES = (0, 18)
_Parity = frozenset[int]


@dataclass(frozen=True)
class _Frame:
    """Absolute record indices XORed to obtain each logical X and Z sign."""

    x: tuple[_Parity, _Parity] = (frozenset(), frozenset())
    z: tuple[_Parity, _Parity] = (frozenset(), frozenset())

    def after_cnot(self, control: int, records: list[int]) -> _Frame:
        """Conjugate prior corrections, then add the measured byproducts."""
        if len(records) != 15 or len(set(records)) != 15:
            raise ValueError("expected the 15 distinct surgery records")
        target = 1 - control
        x, z = list(self.x), list(self.z)
        x[target] ^= x[control] ^ frozenset(records[:4] + [records[14]])
        z[control] ^= z[target] ^ frozenset(records[7:11])
        return _Frame((x[0], x[1]), (z[0], z[1]))

    def materialize(self, circuit: stim.Circuit) -> _Frame:
        """Apply pending corrections once at a consumer that needs physical outputs."""
        import stim

        end = circuit.num_measurements
        for block, base in enumerate(_BASES):
            for axis, indices, support in (
                ("X", self.x[block], (0, 3, 6)),
                ("Z", self.z[block], (0, 1, 2)),
            ):
                for i in sorted(indices):
                    for wire in support:
                        circuit.append(
                            "C" + axis, [stim.target_rec(i - end), base + wire]
                        )

        return _Frame()


def _prepare_auxiliary(circuit: stim.Circuit, p: float) -> None:
    """Project fresh plus data onto the auxiliary code before each merge."""
    import stim

    circuit.append("RX", range(9, 18))
    # Each selected corner belongs to exactly one Z check. Its X clears
    # that random syndrome and preserves the positive logical X sign.
    for check in _CODE.stabilizers:
        if check.z_qubits:
            (corner,) = set(check.z_qubits) & {0, 2, 6, 8}
            record = _measure(circuit, "Z", tuple(9 + i for i in check.z_qubits), p)
            circuit.append(
                "CX", [stim.target_rec(record - circuit.num_measurements), 9 + corner]
            )
    for index in _checks(circuit, 9, p):
        _detector(circuit, index)


def _reverse(source: stim.Circuit) -> stim.Circuit:
    """Exchange data patch labels without moving the auxiliary or record bits."""
    import stim

    result = stim.Circuit()
    for op in source:
        targets = []
        for t in op.targets_copy():
            if t.is_qubit_target and t.value in range(9):
                targets.append(t.value + 18)
            elif t.is_qubit_target and t.value in range(18, 27):
                targets.append(t.value - 18)
            else:
                targets.append(t)
        result.append(op.name, targets, op.gate_args_copy(), tag=op.tag)
    return result


def _append(circuit: stim.Circuit, frame: _Frame, control: int, p: float) -> _Frame:
    """Append a nondestructive logical CNOT. The two data patches stay live."""
    if type(control) is not int or control not in (0, 1):
        raise ValueError("control must be block 0 or 1")
    gate, records = _protocol(p, defer=True)
    _prepare_auxiliary(circuit, p)
    start = circuit.num_measurements
    circuit += _reverse(gate) if control else gate
    _output(circuit, p)
    return frame.after_cnot(control, [start + i for i in records])


def _swap(circuit: stim.Circuit, p: float) -> _Frame:
    frame = _Frame()
    for control in (0, 1, 0):
        frame = _append(circuit, frame, control, p)
    return frame


def _readout(circuit: stim.Circuit, frame: _Frame) -> None:
    """Measure Z on block zero and X on block one, folding in the frame."""
    import stim

    for block, base in enumerate(_BASES):
        start = circuit.num_measurements
        circuit.append("MX" if block else "M", range(base, base + 9))
        for check in _CODE.stabilizers:
            support = check.x_qubits if block else check.z_qubits
            if support:
                _detector(circuit, *(start + i for i in support))
        wires = (0, 3, 6) if block else (0, 1, 2)
        correction = frame.z[block] if block else frame.x[block]
        indices = [start + i for i in wires] + sorted(correction)
        circuit.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(i - circuit.num_measurements) for i in indices],
            block,
        )


def _experiment(p: float) -> stim.Circuit:
    circuit = _initialize("+", "0", 42).current_inverse_tableau().inverse().to_circuit()
    frame = _swap(circuit, p)
    _readout(circuit, frame)
    return circuit


def main() -> None:
    """Transfer logical plus from block 0 to block 1 using three CNOTs."""
    import stim

    sim = _initialize("+", "0", seed=42)
    circuit = stim.Circuit()
    frame = _swap(circuit, 0)
    frame.materialize(circuit)
    sim.do(circuit)
    for base, axis in ((0, "Z"), (18, "X")):
        value = sim.peek_observable_expectation(stim.PauliString(_logical(base, axis)))
        print(f"Block {base // 18} logical {axis} = {value:+d}")
        if value != 1:
            raise RuntimeError("logical SWAP verification failed")

    text = str(_experiment(0.001))
    model = DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(text))
    with compile_stim_sampler(text, seed=42) as sampler:
        batch = sampler.sample(shots=2000)
        for components in (False, True):
            predictions, unknown = _decode(
                model, batch.detectors, pairs=True, components=components
            )
            print(
                f"SWAP readout, components={components}",
                _score(batch.detectors, batch.observables, predictions),
                "unseen",
                unknown,
            )


if __name__ == "__main__":
    main()
