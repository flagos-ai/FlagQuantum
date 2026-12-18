"""Verified logical Y ancilla for a conditional S on the distance-three patch."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from typing import TYPE_CHECKING

from examples.qec.encoded_surgery import _CODE, _product
from examples.qec.surgery_boundary import _ANCILLA, _FLAG, _checks, _detector
from examples.qec.surgery_sequence import _prepare_auxiliary

if TYPE_CHECKING:
    import stim


def _preparation(*, phase_fault: bool = False) -> stim.Circuit:
    """Prepare Y on the spent auxiliary patch, then check code and logical sign."""
    import stim

    circuit = stim.Circuit()
    _prepare_auxiliary(circuit, 0)
    circuit += stim.Circuit("CX 9 11 10 11\nS 11")
    if phase_fault:
        circuit.append("Z", [11])
    circuit += stim.Circuit("CX 10 11 9 11")
    for i in _checks(circuit, 9, 0):
        _detector(circuit, i)
    # Controlled logical Y = Y9 Z10 Z11 X12 X15. The flag brackets
    # interactions where an X on the control could spread to several wires.
    circuit.append("RX", [_ANCILLA])
    circuit.append("R", [_FLAG])
    for gate, wire in (
        ("CY", 9),
        ("CX", _FLAG),
        ("CZ", 10),
        ("CZ", 11),
        ("CX", 12),
        ("CX", _FLAG),
        ("CX", 15),
    ):
        circuit.append(gate, [_ANCILLA, wire])
    circuit.append("M", [_FLAG])
    circuit.append("MX", [_ANCILLA])
    _detector(circuit, circuit.num_measurements - 2)
    _detector(circuit, circuit.num_measurements - 1)
    return circuit.without_noise()


def _verification_bits(circuit: stim.Circuit) -> tuple[int, ...]:
    """Identify the deterministic positive checks in the local preparation log."""
    checked = []
    end = 0
    for op in circuit:
        end += op.num_measurements
        if op.name == "DETECTOR":
            (bit,) = op.targets_copy()
            checked.append(end + bit.value)
    return tuple(checked)


def _transfer() -> stim.Circuit:
    import stim

    circuit = stim.Circuit()
    for i in range(9):
        circuit.append("CX", [i, 9 + i])
    circuit.append("M", range(9, 18))
    return circuit


def _apply(
    sim: stim.TableauSimulator, preparation: stim.Circuit, transfer: stim.Circuit
) -> bool:
    """Reject bad preparation before coupling data. Use three Z representatives."""
    start = len(sim.current_measurement_record())
    sim.do(preparation)
    bits = sim.current_measurement_record()
    if any(bits[start + i] for i in _verification_bits(preparation)):
        return False
    sim.do(transfer)
    data = sim.current_measurement_record()[-9:]
    if sum(sum(data[i : i + 3]) % 2 for i in (0, 3, 6)) >= 2:
        sim.z(0, 1, 2)
    return True


def _faults(source: stim.Circuit) -> Iterator[tuple[str, stim.Circuit]]:
    """Insert each nonidentity Pauli after a gate or before a measurement."""
    import stim

    steps = []
    for op in source:
        if op.name == "DETECTOR":
            steps.append(op)
        else:
            for group in op.target_groups():
                steps.append(stim.CircuitInstruction(op.name, group))
    prefix = stim.Circuit()
    for index, op in enumerate(steps):
        if op.name != "DETECTOR":
            wires = [t.value for t in op.targets_copy() if t.is_qubit_target]
            suffix = stim.Circuit()
            for rest in steps[index + 1 :]:
                suffix.append(rest)
            for letters in product("IXYZ", repeat=len(wires)):
                if all(a == "I" for a in letters):
                    continue
                variant = prefix.copy()
                if op.name not in ("M", "MX"):
                    variant.append(op)
                for wire, axis in zip(wires, letters, strict=True):
                    if axis != "I":
                        variant.append(axis, [wire])
                if op.name in ("M", "MX"):
                    variant.append(op)
                yield f"{index}:{op.name}:{''.join(letters)}", variant + suffix
        prefix.append(op)


def _recovery(sim: stim.TableauSimulator) -> str:
    """Select an ideal recovery from data checks only, then test the reference."""
    import stim

    checks = []
    for check in _CODE.stabilizers:
        axis = "X" if check.x_qubits else "Z"
        checks.append(
            stim.PauliString(_product(axis, check.x_qubits or check.z_qubits))
        )
    signs = [sim.peek_observable_expectation(op) for op in checks]
    correction = "clean"
    if any(sign != 1 for sign in signs):
        for wire, axis in product(range(9), "XYZ"):
            error = stim.PauliString(f"{axis}{wire}")
            if all(
                sign == (1 if error.commutes(op) else -1)
                for sign, op in zip(signs, checks, strict=True)
            ):
                sim.do_pauli_string(error)
                correction = f"{axis}{wire}"
                break
        else:
            return "failed"
    for op in (
        *checks,
        stim.PauliString("Z30*Z0*Z1*Z2"),
        stim.PauliString("X30*Y0*Z1*Z2*X3*X6"),
    ):
        if sim.peek_observable_expectation(op) != 1:
            return "failed"
    return correction


def _reference(seed: int) -> stim.TableauSimulator:
    import stim

    stabilizers = []
    for check in _CODE.stabilizers:
        axis = "X" if check.x_qubits else "Z"
        stabilizers.append(
            stim.PauliString(_product(axis, check.x_qubits or check.z_qubits))
        )
    stabilizers.extend(
        stim.PauliString(term) for term in ("X0*X3*X6*X30", "Z0*Z1*Z2*Z30")
    )
    sim = stim.TableauSimulator(seed=seed)
    sim.set_state_from_stabilizers(stabilizers, allow_underconstrained=True)
    return sim


def _sweep(seed: int = 42) -> Iterator[tuple[str, str, str]]:
    """Yield stage, location and recovery for each isolated fault."""
    initial = _reference(seed)
    prep, transfer = _preparation(), _transfer()
    for stage, source in (("preparation", prep), ("transfer", transfer)):
        for name, variant in _faults(source):
            sim = initial.copy()
            ok = _apply(
                sim,
                variant if stage == "preparation" else prep,
                variant if stage == "transfer" else transfer,
            )
            yield stage, name, _recovery(sim) if ok else "rejected"


def main() -> None:
    """Summarize outcomes without interpreting fault counts as probabilities."""
    from collections import Counter

    counts = Counter(
        result if result in ("rejected", "clean", "failed") else "corrected"
        for _, _, result in _sweep()
    )
    print(dict(counts))
    if counts["failed"]:
        raise RuntimeError("unrecoverable S fault")


if __name__ == "__main__":
    main()
