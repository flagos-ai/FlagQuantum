"""Native objective, path ambiguity and Metal trajectory replay."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, get_ident

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerators.metal import _MetalReplay, _tables
from flagquantum.qec._surgery.decoding.stream import _Stream
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

pytestmark = pytest.mark.unit
metal = pytest.mark.skipif(
    not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"),
    reason="requires a Metal device and runtime shader compilation",
)


def _diamond() -> DecodingGraph:
    # Two minimum paths from 0 to 3 have opposite logical parity.
    return DecodingGraph(
        8,
        1,
        (
            DecodingGraphEdge((0, 1), 0.1, (0,)),
            DecodingGraphEdge((0, 2), 0.1),
            DecodingGraphEdge((1, 3), 0.1),
            DecodingGraphEdge((2, 3), 0.1),
            *(DecodingGraphEdge((i, 8), 0.001) for i in range(8)),
        ),
    )


def test_pair_table_marks_ties_and_components() -> None:
    pairs, plan = _tables(_diamond(), (8,), 2, 1)
    assert plan.tolist() == [1, 1, 1, 0, 8, 8, 0]
    table = pairs.reshape(9, 9, 4)
    assert table[0, 3, 3] == 1 and table[0, 1, 3] == 0
    assert table[0, 1, 1] == 1
    assert table[0, 0, 3] == table[3, 3, 3] != table[4, 4, 3]
    with pytest.raises(ValueError, match="byte-aligned"):
        _tables(_diamond(), (3, 5), 2, 1)


def test_metal_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(CapabilityError, match="Metal"):
        _MetalReplay(_diamond(), (8,), 2, 1)


@pytest.mark.gpu
@metal
def test_exhaustive_metal_parity_and_fallback() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    graph = _diamond()
    decoder = _MetalReplay(graph, (8,), 2, 1)
    events = np.arange(256, dtype=np.uint8)[:, None]
    actual, fallback = decoder.decode(events)
    expected = _Stream(graph, len(events), 2, 1, backend="native").decode_packed_record(
        events, (8,)
    )
    np.testing.assert_array_equal(actual, expected)
    assert 0 < fallback < len(events)
    assert decoder.decode(events[[0, 9]])[1] == 1
    assert decoder.decode(events[:0])[0].shape == (0, 1)


@pytest.mark.gpu
@metal
def test_metal_carries_and_overflow() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    graph = DecodingGraph(
        24,
        2,
        tuple(
            [DecodingGraphEdge((i, i + 8), 0.1, (i % 2,)) for i in range(16)]
            + [DecodingGraphEdge((i, 24), 0.01) for i in range(16, 24)]
            + [DecodingGraphEdge((i, i + 1), 0.001) for i in range(7)]
        ),
    )
    events = np.zeros((257, 3), dtype=np.uint8)
    events[:256, 0] = events[:256, 1] = np.arange(256, dtype=np.uint8)
    events[256] = [255, 255, 255]
    before = events.copy()
    widths = (8, 8, 8)
    expected = _Stream(graph, len(events), 2, 1, backend="native").decode_packed_record(
        events, widths
    )
    actual, fallback = _MetalReplay(graph, widths, 2, 1).decode(events)
    assert 0 < fallback < len(events)
    resident = torch.from_numpy(events).to("mps")
    decoder = _MetalReplay(graph, widths, 2, 1)
    values, retries = decoder.decode(resident)
    assert (decoder.resident, decoder.resident_retries) == (len(events), fallback)
    assert retries == fallback
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_array_equal(resident.cpu().numpy(), before)
    np.testing.assert_array_equal(events, before)
    np.testing.assert_array_equal(expected, actual)


@pytest.mark.gpu
@metal
@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("pipeline", [False, True])
def test_metal_estimator_matches_cpu(workers: int, pipeline: bool) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("stim", minversion="1.16")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=7, gates=2)
    opts = dict(
        expected="0",
        matching_backend="native",
        noise=1e-6,
        shots_by_order=(1, 32, 32, 64, 513),
        certify_triples=True,
        batch_shots=127,
    )
    run = qec.estimate_surgery_stratified
    result = run(
        plan,
        decoder_device="mps",
        decoder_workers=workers,
        decoder_pipeline=pipeline,
        **opts,
    )
    assert result.pop("decoder_pipeline", False) is pipeline
    assert result.pop("decoder_workers", 1) == workers
    assert result.pop("decoder_device") == "mps"
    assert result.pop("decoder_records") == result["total_shots"]
    assert result.pop("decoder_fallback_records") < result["total_shots"]
    assert result == run(plan, **opts)


@pytest.mark.gpu
@metal
def test_conflicting_pairings_and_high_carry_bit() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    # Two perfect matchings on the square give different logical parity.
    graph = DecodingGraph(
        8,
        1,
        tuple(
            DecodingGraphEdge(pair, 0.1, (0,) if pair == (0, 1) else ())
            for pair in ((0, 1), (1, 2), (2, 3), (0, 3))
        ),
    )
    data = np.array([[15], [3]], dtype=np.uint8)
    actual, count = _MetalReplay(graph, (8,), 2, 1).decode(data)
    assert count == 1
    reference = _Stream(graph, 2, 2, 1, backend="native")
    np.testing.assert_array_equal(actual, reference.decode_packed_record(data, (8,)))

    # Carry detector 47 into the second window, above the first mask word.
    graph = DecodingGraph(
        48,
        1,
        (
            DecodingGraphEdge((0, 47), 0.1, (0,)),
            DecodingGraphEdge((47, 48), 0.01, (0,)),
        ),
    )
    data = np.zeros((2, 6), dtype=np.uint8)
    data[1, 0] = 1
    data[1, 5] = 128
    actual, count = _MetalReplay(graph, (8, 40), 2, 1).decode(data)
    assert not count
    assert actual.tolist() == [[0], [1]]


@pytest.mark.parametrize(
    ("device", "backend", "workers"),
    [("unknown", "native", 1), ("mps", "pymatching", 1), ("mps", "native", 11)],
)
def test_invalid_device_options(device: str, backend: str, workers: int) -> None:
    pytest.importorskip("stim", minversion="1.16")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    with pytest.raises(ValueError, match="decoder_device|mps requires|decoder_workers"):
        qec.estimate_surgery_stratified(
            _plan(),
            expected="0",
            noise=0.001,
            shots_by_order=(1,),
            decoder_device=device,
            matching_backend=backend,
            decoder_workers=workers,
        )


@pytest.mark.gpu
@metal
def test_parallel_retries_preserve_order_and_private_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    graph = _diamond()
    decoder = _MetalReplay(graph, (8,), 2, 1)
    # Separate tied syndromes by GPU-resolved rows. Each retry group has
    # an uneven length and the input view is non-contiguous.
    data = np.zeros((302, 2), dtype=np.uint8)
    events = data[:, 0:1]
    events[::2] = 9
    events[1::2] = 3
    expected = _Stream(graph, len(data), 2, 1, backend="native").decode_packed_record(
        events, (8,)
    )
    barrier = Barrier(3, timeout=10)
    handles = {}
    original = _Stream.decode_packed_record
    caller = get_ident()

    def track(self, bits, widths):
        if len(bits) == 2:
            assert get_ident() == caller
        else:
            assert get_ident() != caller
            assert len(bits) in (50, 51) and np.all(bits == 9)
            handle = self.cache.local.native
            assert handles.setdefault(get_ident(), handle) is handle
            barrier.wait()
        return original(self, bits, widths)

    monkeypatch.setattr(_Stream, "decode_packed_record", track)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch, ref in ((events, expected), (events[::-1], expected[::-1])):
            actual, retries = decoder.decode(batch, pool=pool, workers=3)
            assert retries == 151
            np.testing.assert_array_equal(actual, ref)
        actual, retries = decoder.decode(events[:2], pool=pool, workers=3)
        assert retries == 1
        np.testing.assert_array_equal(actual, expected[:2])
    assert len({id(h) for h in handles.values()}) == 3
    assert decoder.records == 606 and decoder.fallback == 303


@pytest.mark.parametrize("pipeline", [True, 1, "async"])
def test_pipeline_requires_explicit_metal(pipeline: object) -> None:
    pytest.importorskip("stim", minversion="1.16")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    with pytest.raises(ValueError, match="decoder_pipeline"):
        qec.estimate_surgery_stratified(
            _plan(),
            expected="0",
            noise=0.001,
            shots_by_order=(1,),
            matching_backend="native",
            decoder_pipeline=pipeline,
        )


def test_ordered_pipeline_lookahead(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.qec._surgery.estimation.strata import _Layout

    layout = _Layout.__new__(_Layout)
    layout.pipeline = True
    log = []

    def submit(plan, events, bits, checked, **kwargs):
        value = int(bits[0, 0])
        log.append(("start", value))

        def finish():
            log.append(("join", value))
            return bits

        return finish

    monkeypatch.setattr(layout, "_replay_flips", submit)
    inputs = [(np.array([[i]], dtype=np.uint8), np.array([i])) for i in range(3)]
    output = list(layout._batches({}, [], inputs, [0], False))
    assert log == [
        ("start", 0),
        ("start", 1),
        ("join", 0),
        ("start", 2),
        ("join", 1),
        ("join", 2),
    ]
    for i, (bits, indices) in enumerate(output):
        assert bits[0, 0] == i and indices is not None and indices[0] == i


@pytest.mark.gpu
@metal
def test_next_metal_batch_can_finish_while_retry_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    decoder = _MetalReplay(_diamond(), (8,), 2, 1)
    started, release = Event(), Event()
    retry = decoder._retry

    def blocked(data):
        started.set()
        assert release.wait(10)
        return retry(data)

    events = np.array([[9], [3]], dtype=np.uint8)
    expected, _ = decoder.decode(events)
    monkeypatch.setattr(decoder, "_retry", blocked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            first = decoder.submit(events, pool=pool, workers=1)
            assert started.wait(10)
            second = decoder.submit(events[1:], pool=pool, workers=1)
            actual, count = second()
            assert count == 0
            np.testing.assert_array_equal(actual, expected[1:])
        finally:
            release.set()
        actual, count = first()
        assert count == 1
        np.testing.assert_array_equal(actual, expected)

        def fail(data):
            raise RuntimeError("retry failed")

        monkeypatch.setattr(decoder, "_retry", fail)
        join = decoder.submit(events, pool=pool, workers=1)
        with pytest.raises(RuntimeError, match="retry failed"):
            join()
