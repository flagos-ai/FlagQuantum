"""Native Stim extraction and incremental matching share only live frame rows."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.qec._surgery.decoding.probe import _Probe, _Program, _round_text

pytestmark = pytest.mark.unit
stim = pytest.importorskip("stim", minversion="1.16")
embedded = pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")
matching = pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")


@pytest.mark.parametrize("shots", [1, 19, 128])
@pytest.mark.parametrize("gate", ["inject", "cx"])
def test_prefix_counts_and_forced_paulis(gate, shots):
    program = _Program.gate(gate, 3, 0.003)
    program.backend = "native"
    reference = _Probe(program, shots, 123, 5, 1, Counter())
    program.backend = "fused"
    fused = _Probe(program, shots, 123, 5, 1, Counter())
    for n in (1, 3, len(program.rounds) - 4):
        faults = {0: [("X", 0), ("Z", 2)], n - 1: [("Y", 1)]} if n > 1 else {}
        for probe in (reference, fused):
            probe.advance(n, faults)
        assert reference.counts == fused.counts
        for field in ("start", "decisions", "peak_columns", "peak_rounds"):
            assert getattr(reference.decoder, field) == getattr(fused.decoder, field)
    np.testing.assert_array_equal(reference.finish(), fused.finish())
    assert reference.counts == fused.counts


def test_frame_plan_shared_across_workers():
    program = _Program.gate("inject", 5, 0.003)
    program.backend = "fused"

    def run(seed):
        p = _Probe(program, 67, seed, 9, 3, Counter())
        p.advance(len(program.rounds), {})
        return p.finish()

    expected = [run(i) for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(run, list(range(4)) * 3)):
            np.testing.assert_array_equal(result, expected[i % 4])


def test_frame_validation_and_empty_ticks():
    plan = embedded.prepare_rounds(("TICK", "R 0\nM 0\nDETECTOR rec[-1]"))
    cursor = embedded.start_frame(plan, 2, 0)
    stream = matching.create_stream(matching.create_graph(1, 0, (), 0), 2, 2, 1, -1)
    with pytest.raises(ValueError, match="sequence"):
        matching.advance_frame(stream, cursor, 1, 1, ())
    with pytest.raises(ValueError, match="fault"):
        matching.advance_frame(stream, cursor, 0, 1, ((0, ord("A"), 0),))
    with pytest.raises(ValueError, match="range"):
        matching.advance_frame(stream, cursor, 0, 3, ())
    assert matching.advance_frame(stream, cursor, 0, 1, ())[1] == 0
    with pytest.raises(ValueError, match="sequence"):
        matching.advance_frame(stream, cursor, 0, 1, ())
    assert matching.advance_frame(stream, cursor, 1, 1, ())[1] == 0
    assert matching.advance_stream(stream)[-1] == b""


def test_round_probability_precision():
    c = stim.Circuit("X_ERROR(0.000123456789012345) 0\nTICK")
    assert stim.Circuit(_round_text(c)) == c


def test_missing_frame_bridge_reports_build_requirement(monkeypatch):
    from flagquantum.errors import CapabilityError

    monkeypatch.delattr(embedded, "prepare_rounds")
    program = _Program.gate("inject", 3, 0.001)
    program.backend = "fused"
    with pytest.raises(CapabilityError, match="FQ_BUILD_EMBEDDED_STIM=1"):
        _Probe(program, 1, 8, 9, 3, Counter())
