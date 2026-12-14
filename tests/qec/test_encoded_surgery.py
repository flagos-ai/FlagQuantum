"""Independent stabilizer and branch checks for the ideal surgery example."""

from __future__ import annotations

from itertools import product
from typing import Literal

import pytest

from examples.qec import encoded_surgery as demo
from flagquantum.qec import RotatedSurfaceCode

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


def _checks(base: int) -> list[stim.PauliString]:
    checks = []
    for check in RotatedSurfaceCode(distance=3).checks:
        op = stim.PauliString(32)
        for i in check.stabilizer.x_qubits:
            op[base + i] = "X"
        for i in check.stabilizer.z_qubits:
            op[base + i] = "Z"
        checks.append(op)
    return checks


def _verify_patches(sim: stim.TableauSimulator) -> None:
    for base in (0, 18):
        for op in _checks(base):
            assert sim.peek_observable_expectation(op) == 1


@pytest.mark.parametrize("basis,states", [("ZZ", "01"), ("XX", "+-")])
def test_joint_truth_table(basis: Literal["ZZ", "XX"], states: str) -> None:
    for a, b in product(states, repeat=2):
        sim = demo._initialize(a, b, seed=7)
        sim.do(demo._surgery(0, 18, basis))
        assert sum(sim.current_measurement_record()[:4]) % 2 == (a != b)
        _verify_patches(sim)


_ZZ = "Z0*Z1*Z2*Z18*Z19*Z20"
_XX = "X0*X3*X6*X18*X21*X24"


@pytest.mark.parametrize(
    "basis,state,parity,conjugate", [("ZZ", "+", _ZZ, _XX), ("XX", "0", _XX, _ZZ)]
)
def test_all_split_branches_preserve_coherence(
    basis: Literal["ZZ", "XX"], state: str, parity: str, conjugate: str
) -> None:
    circuit = demo._surgery(0, 18, basis)
    initial = demo._initialize(state, state, seed=11)
    initial.do(circuit[:1])
    # Force every physical outcome, checking its conditional probability first.
    axis = basis[0]
    observables = [
        stim.PauliString("*".join(f"{axis}{t.value}" for t in group))
        for group in circuit[1].target_groups()
    ]
    other = "X" if axis == "Z" else "Z"
    observables.extend(stim.PauliString(f"{other}{q}") for q in (27, 28, 29))
    assert len(observables) == 7
    for bits in product((0, 1), repeat=7):
        sim = initial.copy()
        for observable, bit in zip(observables, bits, strict=True):
            assert sim.peek_observable_expectation(observable) == 0
            sim.postselect_observable(observable, desired_value=bool(bit))
        # Postselection does not append to the measurement record.
        sim.do(stim.Circuit("MPAD " + " ".join(map(str, bits))))
        sim.do(circuit[3:])
        _verify_patches(sim)
        assert sim.peek_observable_expectation(stim.PauliString(parity)) == (-1) ** sum(
            bits[:4]
        )
        assert sim.peek_observable_expectation(stim.PauliString(conjugate)) == 1


def test_cnot_on_entangled_references() -> None:
    # Two logical Bell pairs with independent, untouched reference qubits.
    generators = _checks(0) + _checks(9) + _checks(18)
    generators.extend(
        stim.PauliString(p)
        for p in (
            "Z27",
            "Z28",
            "Z29",
            "X9*X12*X15",
            "X30*X0*X3*X6",
            "Z30*Z0*Z1*Z2",
            "X31*X18*X21*X24",
            "Z31*Z18*Z19*Z20",
        )
    )
    circuit = demo._cnot()
    assert circuit.num_measurements == 15
    observed = set()
    for seed in range(96):
        sim = stim.TableauSimulator(seed=seed)
        sim.set_state_from_stabilizers(generators)
        sim.do(circuit)
        _verify_patches(sim)
        for p in ("X30*" + _XX, "Z30*Z0*Z1*Z2", "X31*X18*X21*X24", "Z31*" + _ZZ):
            assert sim.peek_observable_expectation(stim.PauliString(p)) == 1
        bits = sim.current_measurement_record()
        observed.add((sum(bits[:4]) % 2, sum(bits[7:11]) % 2, bits[14]))
    assert len(observed) == 8


def test_single_auxiliary_readout_flip_can_escape_detection() -> None:
    circuit = demo._cnot()
    faulty = demo._cnot(flip_readout=True)
    for operation, expected in ((circuit, 1), (faulty, -1)):
        sim = demo._initialize("0", "0", seed=3)
        sim.do(operation)
        _verify_patches(sim)
        assert (
            sim.peek_observable_expectation(stim.PauliString("Z18*Z19*Z20")) == expected
        )


def test_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="distinct"):
        demo._surgery(0, 0, "ZZ")
    with pytest.raises(ValueError, match="logical input"):
        demo._initialize("2", "0", seed=0)


@pytest.mark.parametrize("flip", [False, True])
def test_flagquantum_bell_sampler(flip: bool) -> None:
    text = demo._bell_experiment(flip_readout=flip)
    with demo.compile_stim_sampler(text, seed=43) as sampler:
        batch = sampler.sample(shots=64)
        assert batch.detectors.shape == (64, 16)
        assert not batch.detectors.any()
        assert batch.observables.shape == (64, 2)
        assert batch.observables[:, 0].sum() == 64 * int(flip)
        assert not batch.observables[:, 1].any()
