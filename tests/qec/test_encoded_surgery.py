"""Independent stabilizer and branch checks for the ideal surgery example."""

from __future__ import annotations

from itertools import product
from typing import Literal

import pytest

from examples.qec import encoded_surgery as demo
from examples.qec import surgery_boundary as boundary
from examples.qec import surgery_extraction as extraction
from examples.qec import surgery_readout as repeated
from examples.qec import surgery_sequence as sequence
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


def _reference_inputs() -> list[stim.PauliString]:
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
    return generators


def _verify_channel(sim: stim.TableauSimulator) -> None:
    _verify_patches(sim)
    for p in ("X30*" + _XX, "Z30*Z0*Z1*Z2", "X31*X18*X21*X24", "Z31*" + _ZZ):
        assert sim.peek_observable_expectation(stim.PauliString(p)) == 1


def test_cnot_on_entangled_references() -> None:
    generators = _reference_inputs()
    circuit = demo._cnot()
    assert circuit.num_measurements == 15
    observed = set()
    for seed in range(96):
        sim = stim.TableauSimulator(seed=seed)
        sim.set_state_from_stabilizers(generators)
        sim.do(circuit)
        _verify_channel(sim)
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


@pytest.mark.parametrize("index", range(45))
def test_single_readout_error_on_entangled_inputs(index: int) -> None:
    sim = stim.TableauSimulator(seed=index)
    sim.set_state_from_stabilizers(_reference_inputs())
    circuit = repeated._schedule(flips=(index,))
    assert (circuit.num_measurements, circuit.num_detectors) == (45, 30)
    events = repeated._feedback(sim, circuit)
    expected = [False] * 30
    start = 2 * (index // 3)
    expected[start] = index % 3 != 2
    expected[start + 1] = index % 3 != 0
    assert events == tuple(expected)
    _verify_channel(sim)


@pytest.mark.parametrize("mask", range(8))
def test_auxiliary_majority_limit(mask: int) -> None:
    flips = tuple(42 + i for i in range(3) if mask & (1 << i))
    sim = demo._initialize("+", "0", seed=21)
    events = repeated._feedback(sim, repeated._schedule(flips=flips))
    assert any(events) == (0 < len(flips) < 3)
    _verify_patches(sim)
    expected = 1 if len(flips) < 2 else -1
    assert sim.peek_observable_expectation(stim.PauliString(_ZZ)) == expected
    assert sim.peek_observable_expectation(stim.PauliString(_XX)) == 1


def test_matching_model_and_detector_support() -> None:
    circuit = stim.Circuit(repeated._bell_text(0.01))
    model = circuit.detector_error_model()
    assert (model.num_detectors, model.num_observables) == (30, 2)
    assert model.num_errors == 45
    for error in model:
        detectors = [t.val for t in error.targets_copy() if t.is_relative_detector_id()]
        assert len(detectors) in (1, 2)
        assert len({d // 2 for d in detectors}) == 1


def test_offline_matching_improves_bell_readout() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    raw, residual = repeated._paired_failures(repeated._bell_text(0.01), 10000)
    assert 0 < residual < raw


@pytest.mark.parametrize("flips", [(-1,), (45,), (3, 3), (True,)])
def test_invalid_fault_locations(flips: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        repeated._schedule(flips=flips)


def test_ancilla_schedule_preserves_cnot_channel() -> None:
    circuit = extraction._gate_schedule(0)
    assert all(op.name != "MPP" for op in circuit)
    assert circuit.num_measurements == 45
    extraction._output_checks(circuit, 0)
    assert circuit.num_detectors == 78
    generators = _reference_inputs()
    for seed in range(32):
        sim = stim.TableauSimulator(seed=seed)
        sim.set_state_from_stabilizers(generators)
        sim.do(circuit)
        _verify_channel(sim)
        assert not any(sim.current_measurement_record()[45:])


def test_gate_fault_signatures() -> None:
    circuit = extraction._experiment(0.001)
    detectors, flips = extraction._single_faults(circuit)
    assert detectors.shape == (3375, 78)
    assert flips.shape == (3375, 2)
    assert detectors.sum(dim=1).max() == 4
    silent = flips.any(dim=1) & ~detectors.any(dim=1)
    assert int(silent.sum()) == 160
    # A bridge phase flip after the third extraction gate escapes all checks.
    assert silent[41] and flips[41].tolist() == [False, True]
    # An ancilla readout fault changes consecutive rounds of the same check.
    assert detectors[1215].nonzero().flatten().tolist() == [30, 46]
    assert detectors[1].nonzero().flatten().tolist() == [0, 33]


def test_gate_faults_against_explicit_stim_injections() -> None:
    circuit = extraction._experiment(0.001)
    detectors, flips = extraction._single_faults(circuit)
    # Use an independent correlated-error instruction in a full circuit sampler.
    for gate in (0, 2, 80, 81, 129, 224):
        for offset, pair in enumerate(
            (
                "IX",
                "IY",
                "IZ",
                "XI",
                "XX",
                "XY",
                "XZ",
                "YI",
                "YX",
                "YY",
                "YZ",
                "ZI",
                "ZX",
                "ZY",
                "ZZ",
            )
        ):
            explicit = stim.Circuit()
            position = 0
            for op in circuit:
                if op.name != "DEPOLARIZE2":
                    explicit.append(op)
                    continue
                if position == gate:
                    targets = [
                        stim.target_pauli(wire.value, axis)
                        for axis, wire in zip(pair, op.targets_copy(), strict=True)
                        if axis != "I"
                    ]
                    explicit.append("CORRELATED_ERROR", targets, 1)
                position += 1
            sample = explicit.compile_detector_sampler(seed=42).sample(
                shots=1, append_observables=True
            )
            lane = gate * 15 + offset
            assert sample[0].tolist() == detectors[lane].tolist() + flips[lane].tolist()


def test_space_time_decoder_and_zero_syndrome() -> None:
    circuit = extraction._experiment(0.001)
    model = extraction.DetectorErrorModel.from_stim_text(
        extraction.stim_circuit_to_dem_text(str(circuit))
    )
    detectors, observables = extraction._single_faults(circuit)
    rows = [0, 1, 41, 1215, 41]
    predictions = extraction._predictions(model, detectors[rows])
    assert not predictions[2].any()
    assert predictions[2].equal(predictions[4])
    report = extraction._score(detectors[rows], observables[rows], predictions)
    assert report["silent"] == 2
    assert (
        report["residual"] == report["raw"] - report["corrected"] + report["introduced"]
    )


def _legacy_gate_map(circuit: stim.Circuit) -> list[int]:
    """Match the old product-major schedule to cycle-major tagged interactions."""
    tags: dict[str, list[int]] = {}
    pairs = []
    for i, op in enumerate(circuit):
        if op.name == "DEPOLARIZE2":
            tags.setdefault(circuit[i - 1].tag, []).append(len(pairs))
            pairs.append(op.targets_copy())
    order = [
        f"{axis}-{check}-{cycle}"
        for axis in "ZX"
        for check in range(4)
        for cycle in range(3)
    ]
    mapped = [g for label in [*order, "aux", "output"] for g in tags[label]]
    original = extraction._experiment(0.001)
    assert [pairs[g] for g in mapped] == [
        op.targets_copy() for op in original if op.name == "DEPOLARIZE2"
    ]
    assert len(set(mapped)) == 225
    return mapped


def test_all_flagged_faults_and_legacy_replay() -> None:
    circuit = boundary._experiment(0.001)
    assert circuit.num_detectors == 295
    model = boundary.DetectorErrorModel.from_stim_text(
        boundary.stim_circuit_to_dem_text(str(circuit))
    )
    detectors, flips = extraction._single_faults(circuit)
    assert detectors.shape == (770 * 15, 295)
    assert int(flips.any(dim=1).sum()) == 3192
    predictions, unseen = boundary._decode(model, detectors)
    assert unseen == 0
    assert predictions.equal(flips)
    old, errors = extraction._single_faults(extraction._experiment(0.001))
    silent = (~old.any(dim=1) & errors.any(dim=1)).nonzero().flatten().tolist()
    mapping = _legacy_gate_map(circuit)
    replay = [15 * mapping[lane // 15] + lane % 15 for lane in silent]
    assert len(replay) == 160
    assert detectors[replay].any(dim=1).all()
    assert int(flips[replay].any(dim=1).sum()) == 146


def test_flagged_cnot_reference_channel() -> None:
    sim = stim.TableauSimulator(seed=73)
    sim.set_state_from_stabilizers(_reference_inputs())
    circuit = sim.current_inverse_tableau().inverse().to_circuit()
    circuit += boundary._surgery(0.001)
    boundary._output(circuit, 0.001)
    # Independent diagnostic boundary, with ideal reference and terminal checks.
    for base in (0, 18):
        for check in RotatedSurfaceCode().stabilizers:
            axis = "X" if check.x_qubits else "Z"
            support = "*".join(
                f"{axis}{base + i}" for i in check.x_qubits or check.z_qubits
            )
            circuit += stim.Circuit(f"MPP {support}\nDETECTOR rec[-1]")
    for index, op in enumerate(
        ("X30*" + _XX, "Z30*Z0*Z1*Z2", "X31*X18*X21*X24", "Z31*" + _ZZ)
    ):
        circuit += stim.Circuit(f"MPP {op}\nOBSERVABLE_INCLUDE({index}) rec[-1]")
    ideal = stim.TableauSimulator(seed=17)
    ideal.do(circuit.without_noise())
    _verify_channel(ideal)
    model = boundary.DetectorErrorModel.from_stim_text(
        boundary.stim_circuit_to_dem_text(str(circuit))
    )
    detectors, flips = extraction._single_faults(circuit)
    assert flips.shape == (761 * 15, 4)
    predictions, unknown = boundary._decode(model, detectors)
    assert unknown == 0
    assert predictions.equal(flips)


def test_flagged_pair_decoder_on_same_shots() -> None:
    text = str(boundary._experiment(0.001))
    model = boundary.DetectorErrorModel.from_stim_text(
        boundary.stim_circuit_to_dem_text(text)
    )
    with demo.compile_stim_sampler(text, seed=42) as sampler:
        batch = sampler.sample(shots=10000)
        singles, n1 = boundary._decode(model, batch.detectors)
        pairs, n2 = boundary._decode(model, batch.detectors, pairs=True)
        assert 0 < n2 < n1
        assert (
            0
            < (pairs ^ batch.observables).any(dim=1).sum()
            < (singles ^ batch.observables).any(dim=1).sum()
        )


def test_flagged_decoder_refuses_ambiguous_model() -> None:
    import torch

    model = boundary.DetectorErrorModel.from_stim_text(
        "error(0.01) D0 L0\nerror(0.02) D0\ndetector D0\nlogical_observable L0\n"
    )
    with pytest.raises(ValueError, match="distinct"):
        boundary._decode(model, torch.zeros((1, 1), dtype=torch.bool))


def test_destructive_bell_signs_and_flags() -> None:
    circuit = boundary._experiment(0)
    samples = circuit.compile_sampler(seed=45).sample(shots=64)
    terminal = samples[:, -18:]
    assert not (terminal[:, 0] ^ terminal[:, 3] ^ terminal[:, 6]).any()
    assert not (terminal[:, 9] ^ terminal[:, 10] ^ terminal[:, 11]).any()
    assert not circuit.compile_detector_sampler(seed=44).sample(shots=64).any()


def _swap_references() -> tuple[str, ...]:
    return ("X30*X18*X21*X24", "Z30*Z18*Z19*Z20", "X31*X0*X3*X6", "Z31*Z0*Z1*Z2")


def test_live_cnot_prefixes_and_reuse() -> None:
    # Propagate independent reference stabilizers through an ideal two-wire
    # circuit. The encoded prefix is copied only for diagnostic frame flushes.
    generators = _reference_inputs()
    ideal = stim.Circuit()
    circuit = stim.Circuit("MPAD 0 1 1")
    frame = sequence._Frame()
    for control in (0, 1, 0, 0, 1, 1):
        ideal.append("CX", [control, 1 - control])
        frame = sequence._append(circuit, frame, control, 0)
        diagnostic = circuit.copy()
        assert frame.materialize(diagnostic) == sequence._Frame()
        for seed in range(10):
            sim = stim.TableauSimulator(seed=seed)
            sim.set_state_from_stabilizers(generators)
            sim.do(diagnostic)
            _verify_patches(sim)
            for block, axis in product((0, 1), ("X", "Z")):
                logical = stim.PauliString(2)
                logical[block] = axis
                evolved = logical.after(ideal)
                terms = [f"{axis}{30 + block}"]
                for b in (0, 1):
                    if evolved[b]:
                        terms.append(demo._logical(18 * b, axis))
                assert (
                    sim.peek_observable_expectation(stim.PauliString("*".join(terms)))
                    == 1
                )


def test_sequence_never_resets_or_reads_data_directly() -> None:
    circuit = stim.Circuit()
    sequence._swap(circuit, 0)
    for op in circuit:
        if op.name in ("R", "RX", "M", "MX"):
            assert all(
                t.value not in {*range(9), *range(18, 27)} for t in op.targets_copy()
            )
    with pytest.raises(ValueError, match="control"):
        sequence._append(circuit, sequence._Frame(), 2, 0)


def test_swap_terminal_signs_match_materialized_frame() -> None:
    initial = demo._initialize("-", "1", seed=12)
    circuit = initial.current_inverse_tableau().inverse().to_circuit()
    frame = sequence._swap(circuit, 0)
    for apply in (False, True):
        output = circuit.copy()
        remaining = frame.materialize(output) if apply else frame
        sequence._readout(output, remaining)
        samples = output.compile_sampler(seed=82).sample(shots=64)
        for op in output:
            if op.name == "OBSERVABLE_INCLUDE":
                # First observable precedes the second nine-bit readout.
                end = output.num_measurements - (
                    9 if op.gate_args_copy()[0] == 0 else 0
                )
                parity = samples[:, end + op.targets_copy()[0].value].copy()
                for bit in op.targets_copy()[1:]:
                    parity ^= samples[:, end + bit.value]
                assert parity.all()


@pytest.mark.parametrize("reference", [False, True])
def test_swap_every_single_gate_fault(reference: bool) -> None:
    if reference:
        sim = stim.TableauSimulator(seed=15)
        sim.set_state_from_stabilizers(_reference_inputs())
        circuit = sim.current_inverse_tableau().inverse().to_circuit()
        frame = sequence._swap(circuit, 0.001)
        frame.materialize(circuit)
        for base in (0, 18):
            for op in _checks(base):
                support = "*".join(
                    f"{'IXYZ'[op[i]]}{i}" for i in range(len(op)) if op[i]
                )
                circuit += stim.Circuit(f"MPP {support}\nDETECTOR rec[-1]")
        for i, term in enumerate(_swap_references()):
            circuit += stim.Circuit(f"MPP {term}\nOBSERVABLE_INCLUDE({i}) rec[-1]")
    else:
        circuit = sequence._experiment(0.001)
    model = boundary.DetectorErrorModel.from_stim_text(
        boundary.stim_circuit_to_dem_text(str(circuit))
    )
    detectors, flips = extraction._single_faults(circuit)
    assert flips.shape == (36405, 4 if reference else 2)
    assert flips.any()
    predictions, unmatched = boundary._decode(model, detectors)
    assert unmatched == 0
    assert predictions.equal(flips)


def test_separate_detector_groups_and_unmatched_shots() -> None:
    import torch

    model = boundary.DetectorErrorModel.from_stim_text(
        "error(0.01) D0 L0\nerror(0.01) D1 L1\nerror(0.02) D2 L0\n"
        "detector D0\ndetector D1\ndetector D2\ndetector D3\n"
        "logical_observable L0\nlogical_observable L1\n"
    )
    rows = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.bool)
    _, unknown = boundary._decode(model, rows, pairs=True)
    assert unknown == 2
    frames, unknown = boundary._decode(model, rows, pairs=True, components=True)
    assert unknown == 1
    assert frames.tolist() == [[False, True], [False, False], [True, False]]
