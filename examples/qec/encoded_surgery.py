"""Ideal distance-three lattice surgery with FlagQuantum patches and optional Stim.

Run with python -m examples.qec.encoded_surgery after installing flagquantum[stim].
The projective checks have no fault-tolerant extraction circuit or decoder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from flagquantum.qec import RotatedSurfaceCode
from flagquantum.qec.adapters.stim import compile_stim_sampler

if TYPE_CHECKING:
    import stim

_CODE = RotatedSurfaceCode(distance=3)
_CONTROL, _AUX, _TARGET = 0, 9, 18
_BRIDGE = (27, 28, 29)
# A, B and bridge supports of the four new Z checks, in boundary order.
_SEAM = (
    ((6, 7), (), (0, 1)),
    ((8,), (), (2,)),
    ((), (0,), (0,)),
    ((), (1, 2), (1, 2)),
)


def _product(axis: str, wires: tuple[int, ...]) -> str:
    return "*".join(f"{axis}{wire}" for wire in wires)


def _logical(base: int, axis: str) -> str:
    row = _CODE.logical_observables[0].z_qubits
    support = row if axis == "Z" else tuple(3 * q for q in row)
    return _product(axis, tuple(base + q for q in support))


def _initialize(control: str, target: str, seed: int) -> stim.TableauSimulator:
    """Prepare encoded product inputs and a logical plus ancilla."""
    import stim

    generators = []
    for base, state in ((_CONTROL, control), (_AUX, "+"), (_TARGET, target)):
        if state not in ("0", "1", "+", "-"):
            raise ValueError("expected a logical input in 0, 1, +, -")
        for check in _CODE.stabilizers:
            axis = "X" if check.x_qubits else "Z"
            wires = tuple(base + i for i in check.x_qubits or check.z_qubits)
            generators.append(stim.PauliString("+" + _product(axis, wires)))
        sign = "-" if state in ("1", "-") else "+"
        generators.append(
            stim.PauliString(sign + _logical(base, "Z" if state in "01" else "X"))
        )
    sim = stim.TableauSimulator(seed=seed)
    sim.set_state_from_stabilizers(generators)
    return sim


def _surgery(a: int, b: int, basis: Literal["ZZ", "XX"]) -> stim.Circuit:
    """Measure joint parity and physically clear the split frame using seven bits."""
    import stim

    if a == b or {a, b} - {_CONTROL, _AUX, _TARGET}:
        raise ValueError("expected distinct data patches at offsets 0, 9 or 18")
    if basis not in ("ZZ", "XX"):
        raise ValueError("expected ZZ or XX")
    dual = basis == "XX"
    axis = basis[0]

    def wire(base: int, index: int) -> int:
        # A quarter turn exchanges the X and Z boundaries on the dual patch.
        return base + (3 * (index % 3) + 2 - index // 3 if dual else index)

    circuit = stim.Circuit()
    circuit.append("R" if dual else "RX", _BRIDGE)
    for left, right, middle in _SEAM:
        support = (
            tuple(wire(a, i) for i in left)
            + tuple(wire(b, i) for i in right)
            + tuple(_BRIDGE[i] for i in middle)
        )
        circuit += stim.Circuit("MPP " + _product(axis, support))
    circuit.append("M" if dual else "MX", _BRIDGE)

    def correct(record: int, base: int, indices: tuple[int, ...]) -> None:
        for index in indices:
            circuit.append("C" + axis, [stim.target_rec(record), wire(base, index)])

    # Restore the two truncated checks without crossing the first column.
    for record in (-2, -1):
        correct(record, a, (8,))
    for record in (-3, -2):
        correct(record, b, (1, 2))
    # Transport conjugate logical correlations through bridge column zero.
    correct(-3, b, _CODE.logical_observables[0].z_qubits)
    return circuit


def _cnot(*, flip_readout: bool = False) -> stim.Circuit:
    """Consume the logical plus ancilla. Return a circuit with 15 record bits."""
    import stim

    circuit = _surgery(_CONTROL, _AUX, "ZZ") + _surgery(_AUX, _TARGET, "XX")
    readout = "MPP(1)" if flip_readout else "MPP"
    circuit += stim.Circuit(readout + " " + _logical(_AUX, "Z"))
    # ZZ parity XOR final auxiliary Z controls X on target. XX controls Z on control.
    for record in (-15, -14, -13, -12, -1):
        for i in (0, 3, 6):
            circuit.append("CX", [stim.target_rec(record), _TARGET + i])
    for record in (-8, -7, -6, -5):
        for i in _CODE.logical_observables[0].z_qubits:
            circuit.append("CZ", [stim.target_rec(record), _CONTROL + i])
    return circuit


def _bell_experiment(*, flip_readout: bool) -> str:
    """Annotate final code checks and Bell parities for the QEC sampler."""
    import stim

    initial = _initialize("+", "0", seed=42)
    circuit = initial.current_inverse_tableau().inverse().to_circuit()
    circuit += _cnot(flip_readout=flip_readout)
    for base in (_CONTROL, _TARGET):
        for check in _CODE.stabilizers:
            axis = "X" if check.x_qubits else "Z"
            wires = tuple(base + q for q in check.x_qubits or check.z_qubits)
            circuit += stim.Circuit("MPP " + _product(axis, wires))
            circuit.append("DETECTOR", [stim.target_rec(-1)])
    for index, axis in enumerate(("Z", "X")):
        product = _logical(_CONTROL, axis) + "*" + _logical(_TARGET, axis)
        circuit += stim.Circuit("MPP " + product)
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], index)
    return str(circuit)


def main() -> None:
    """Create a logical Bell pair and check both independent stabilizers."""
    import stim

    sim = _initialize("+", "0", seed=42)
    sim.do(_cnot())
    for axis in ("Z", "X"):
        product = _logical(_CONTROL, axis) + "*" + _logical(_TARGET, axis)
        value = sim.peek_observable_expectation(stim.PauliString("+" + product))
        print(f"Logical {axis}{axis} = {value:+d}")
        if value != 1:
            raise RuntimeError("logical Bell verification failed")

    for flip in (False, True):
        text = _bell_experiment(flip_readout=flip)
        with compile_stim_sampler(text, seed=42) as sampler:
            batch = sampler.sample(shots=64)
            print(
                f"Auxiliary readout flip={flip}, shots={batch.shots}, "
                f"detector events={int(batch.detectors.sum())}, "
                f"ZZ flips={int(batch.observables[:, 0].sum())}, "
                f"XX flips={int(batch.observables[:, 1].sum())}"
            )


if __name__ == "__main__":
    main()
