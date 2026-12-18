"""Native detector graphs and shared rounds for large generated patch probes."""

from collections import Counter

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
)
from flagquantum.qec._surgery.decoding import probe
from flagquantum.qec._surgery.decoding.channel import _channel

stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("gate", ["h", "cx", "inject", "storage"])
def test_native_graph_matches_reference(gate):
    c = _channel(gate, 3, 0.001)
    reference = probe._Program(c, 0.001)
    native = probe._Program(c, 0.001, native=True)
    assert native.graph.num_detectors == reference.graph.num_detectors
    assert native.graph.num_observables == reference.graph.num_observables

    def signatures(program):
        return {
            (e.detectors, e.observables): e.probability for e in program.graph.edges
        }

    assert signatures(native) == pytest.approx(
        signatures(reference), rel=1e-12, abs=1e-15
    )

    def sample(program):
        p = probe._Probe(program, 128, 932, 9, 3, Counter())
        p.advance(len(program.rounds), {})
        return p.finish()

    assert np.array_equal(sample(reference), sample(native))


@pytest.mark.parametrize("noise", [0, 0.001])
def test_round_sharing_keeps_measurement_order(noise):
    c = _channel("cx", 5, noise)
    rounds, tail = probe._ticks(c)
    assert len(rounds) == c.num_ticks == 25
    assert len(set(map(id, rounds))) < len(rounds)
    reconstructed = stim.Circuit()
    for fragment in rounds:
        reconstructed += fragment
    reconstructed += tail
    assert reconstructed == c.flattened()


@pytest.mark.parametrize("d", [9, 11])
def test_wide_distance_replay_without_text_adapter(d, monkeypatch):
    def fail_text(*args, **kwargs):
        pytest.fail("large generated circuit serialized to text")

    monkeypatch.setattr(probe, "stim_circuit_to_dem_text", fail_text)
    c = fq.Circuit(2).h(0).cx(0, 1)
    design = optimize_surgery_resources(
        c,
        error_budget=0,
        physical_error=0,
        raw_state_error=0,
        physical_qubit_budget=100000,
        distances=(d,),
    )
    plan = compile_surgery_execution(c, design)
    r = run_surgery_vm(plan, mode="hybrid", shots=8, workers=1, trace=True)
    assert set(r["sample_counts"]) <= {"00", "11"}
    assert r["one_probabilities"] == pytest.approx([0.5, 0.5])
    assert r["counts"]["wire_shot_cycles"] == 2 * plan["cycles"] * 8
    assert r["counts"]["commits_before_flush"] > 0
    assert r["counts"]["residual_blocks"] == 0
