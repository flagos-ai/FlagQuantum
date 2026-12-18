"""SDK import, topology constraints, bounded detector storage and algorithm answers."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch

import flagquantum as fq
from examples.qec.surgery_benchmark import _cases, _links
from examples.qec.surgery_runtime import run
from flagquantum.errors import CapabilityError
from flagquantum.experimental.qec import run_surgery
from flagquantum.qec._surgery.decoding.stream import _Stream
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge
from flagquantum.simulation.unitary import get_unitary

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


def test_entry_and_mesh_detour() -> None:
    assert run is run_surgery
    source = fq.Circuit(2).h(0).cx(0, 1)
    r = run_surgery(source, noise=0, shots=8, tile_links=_links(2))
    assert r["mean_state_fidelity"] == pytest.approx(1)
    assert r["routes"][0]["outbound"] == ((3, 1), (3, 0), (2, 0))
    with pytest.raises(CapabilityError, match="path"):
        run_surgery(source, tile_links=())
    with pytest.raises(ValueError, match="adjacent"):
        run_surgery(source, tile_links=(((0, 0), (2, 0)),))


def test_seam_requires_both_links() -> None:
    source = fq.Circuit(2).cx(0, 1)
    links = (((3, 1), (2, 1)), ((2, 1), (2, 0)), ((2, 0), (1, 0)), ((1, 0), (1, 1)))
    assert (
        run_surgery(source, noise=0, shots=1, tile_links=links)["mean_transfer_cycles"]
        == 4
    )
    for i in range(len(links)):
        with pytest.raises(CapabilityError, match="path"):
            run_surgery(source, tile_links=links[:i] + links[i + 1 :])


def test_physical_couplers_include_repeat_blocks() -> None:
    source = fq.Circuit(1).h(0)
    with pytest.raises(CapabilityError, match="missing"):
        run_surgery(source, noise=0, shots=1, couplings=())
    # H rotates the patch with SWAPs, then every check uses ancilla 21.
    links = tuple((a, b) for a in range(9) for b in range(a + 1, 9)) + tuple(
        (21, q) for q in range(9)
    )
    assert run_surgery(source, noise=0, shots=1, couplings=links)[
        "mean_state_fidelity"
    ] == pytest.approx(1)
    with pytest.raises(CapabilityError, match="missing CX"):
        run_surgery(source, noise=0, shots=1, couplings=links[:-1])


def test_bounded_batches_and_refusal() -> None:
    pytest.importorskip("pymatching")
    source = fq.Circuit(2).h(0).cx(0, 1)
    r = run_surgery(source, shots=103, window=9, syndrome_bytes=8192)
    info = r["windows"][0]
    assert 0 < info["syndrome_buffer_bytes"] <= 8192
    assert info["decoder_batches"] > 1
    assert info["decoder_batches"] * info["decoder_batch_shots"] >= 103
    with pytest.raises(CapabilityError, match="at least"):
        run_surgery(source, shots=2, window=9, syndrome_bytes=1)
    with pytest.raises(ValueError, match="streaming"):
        run_surgery(source, syndrome_bytes=200)


def test_compacted_syndromes_match_unbounded_stream() -> None:
    pytest.importorskip("pymatching")
    graph = DecodingGraph(
        9,
        1,
        tuple(
            DecodingGraphEdge((i, i + 1), 0.03, (0,) if i == 4 else ())
            for i in range(9)
        ),
    )
    events = np.random.default_rng(5).integers(0, 2, (42, 9), dtype=np.uint8)
    reference = _Stream(graph, 42, 4, 1)
    compact = _Stream(graph, 42, 4, 1, 4)
    for i in range(9):
        for stream in (reference, compact):
            stream.push(events[:, i : i + 1])
        assert np.array_equal(compact.frame, reference.frame)
        assert all(np.shares_memory(row, compact.buffer) for row in compact.queue)
    assert np.array_equal(compact.finish(), reference.finish())
    assert compact.buffer.nbytes == 168


@pytest.mark.parametrize("index", [0, 1, 2])
def test_algorithm_oracle(index: int) -> None:
    _, c, answer = _cases()[index]
    state = get_unitary(c.to_ir(), device="cpu", dtype=torch.complex128)[:, 0]
    assert state[int(answer, 2)].abs().item() == pytest.approx(1)
