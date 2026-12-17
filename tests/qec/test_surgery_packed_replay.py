"""Parity checks for complete packed records and causal window commits."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

pytestmark = pytest.mark.unit
pytest.importorskip("pymatching")


def _reference(
    graph: DecodingGraph,
    widths: tuple[int, ...],
    bits: np.ndarray,
    window: int,
    commit: int,
) -> np.ndarray:
    decoder = _Stream(graph, len(bits), window, commit)
    start = 0
    for width in widths:
        decoder.push(bits[:, start : start + width])
        start += width
    return decoder.finish()


@pytest.mark.parametrize("widths", [(8, 16, 8, 8, 8), (8,) * 6, (7, 9, 3, 4, 8, 17)])
@pytest.mark.parametrize("window,commit", [(2, 1), (3, 2), (7, 3)])
def test_complete_record_matches_round_stream(
    widths: tuple[int, ...], window: int, commit: int
) -> None:
    n = sum(widths)
    edges = [DecodingGraphEdge((i, n), 0.001, (i % 3,)) for i in range(n)]
    # A long edge defers the first commit and can force several decisions
    # at one right cut. Some corrections toggle a shared destination byte.
    edges.extend(DecodingGraphEdge((i, i + 1), 0.08) for i in range(n - 1))
    edges.extend(DecodingGraphEdge((i, i + 26), 0.13, (1,)) for i in range(6))
    graph = DecodingGraph(n, 3, tuple(edges))
    rng = np.random.default_rng(771)
    bits = (rng.random((257, n)) < 0.07).astype(np.uint8)
    bits[:4] = 0
    bits[1, -1] = 1
    bits[2, [0, 1, 26, 27]] = 1
    bits[3, [2, 3, 28, 29, 30]] = 1
    expected = _reference(graph, widths, bits, window, commit)
    storage = np.zeros((len(bits), n // 8 + 2), dtype=np.uint8)
    packed = storage[:, 1:-1]
    packed[:] = np.packbits(bits, axis=1, bitorder="little")
    original = storage.copy()
    actual = _Stream(graph, len(bits), window, commit).decode_packed_record(
        packed, widths
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(storage, original)


def test_empty_windows_and_isolated_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = DecodingGraph(24, 1, (DecodingGraphEdge((9, 24), 0.01, (0,)),))
    cache = _WindowCache(graph)
    compiled = cache.get(0, 24, 24)
    calls = []

    def decode(bits, **kwargs):
        calls.append((bits.shape, kwargs))
        return compiled.decode(bits, **kwargs)

    monkeypatch.setattr(cache, "get", lambda *args: compiled._replace(decode=decode))
    events = np.zeros((5, 3), dtype=np.uint8)
    widths = (8, 8, 8)

    def run():
        return _Stream(graph, len(events), 4, 1, cache=cache).decode_packed_record(
            events, widths
        )

    assert not run().any() and not calls
    events[3, 1] = 2
    np.testing.assert_array_equal(run()[:, 0], [0, 0, 0, 1, 0])
    assert calls == [((1, 2), {"bit_packed_shots": True})]
    for column, value in ((1, 4), (2, 1)):
        events[0, column] = value
        with pytest.raises(ValueError, match="active isolated detector"):
            run()
        events[0, column] = 0
    with pytest.raises(ValueError, match="incomplete detector stream"):
        _Stream(graph, 5, 4, 1).decode_packed_record(events[:, :2], widths)


@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_two_corrections_in_one_future_byte(backend: str) -> None:
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    graph = DecodingGraph(
        24,
        2,
        tuple(
            [DecodingGraphEdge((i, 8 + i), 0.1) for i in range(8)]
            + [DecodingGraphEdge((8 + i, 24), 0.01, (i % 2,)) for i in range(8)]
        ),
    )
    # All 256 combinations of carries. Leaving either endpoint in
    # the overlap would trigger a logical flip in the second window.
    events = np.zeros((256, 3), dtype=np.uint8)
    events[:, 0] = np.arange(256, dtype=np.uint8)
    events[:, 1] = events[:, 0]
    decoder = _Stream(graph, len(events), 2, 1, backend=backend)
    assert not decoder.decode_packed_record(events, (8, 8, 8)).any()


def test_native_record_keeps_packed_non_aligned_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    widths = (3, 5, 7, 4, 2)
    graph = DecodingGraph(
        21, 2, tuple(DecodingGraphEdge((i, 21), 0.01, (i % 2,)) for i in range(21))
    )
    cache = _WindowCache(graph)
    rng = np.random.default_rng(115)
    for shots in (37, 1, 13):
        bits = rng.integers(2, size=(shots, 21), dtype=np.uint8)
        expected = _reference(graph, widths, bits, 3, 1)
        storage = np.zeros((shots, 5), dtype=np.uint8)
        storage[:, 1:4] = np.packbits(bits, axis=1, bitorder="little")
        decoder = _Stream(graph, shots, 3, 1, cache=cache, backend="native")

        def unexpected(*args):
            pytest.fail("native replay should consume the complete packet")

        monkeypatch.setattr(decoder, "push", unexpected)
        actual = decoder.decode_packed_record(storage[:, 1:4], widths)
        np.testing.assert_array_equal(actual, expected)
        assert decoder.start == 21


def test_native_replay_cache_is_local_to_each_estimate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("stim", minversion="1.16")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=3, gates=2)
    options = dict(
        expected="0",
        noise=0.001,
        shots_by_order=(1, 32, 64, 128),
        batch_shots=11,
        target_width=1e-12,
        seed=42,
    )
    original = _Stream.decode_packed_record
    handles = []

    def track(self, events, widths):
        if self.backend == "native":
            handles.append(self.cache.local.native)
        return original(self, events, widths)

    monkeypatch.setattr(_Stream, "decode_packed_record", track)
    path = tmp_path / "native.json"
    run = qec.estimate_surgery_stratified
    first = run(plan, matching_backend="native", checkpoint=path, **options)
    assert len(handles) > 1 and all(h is handles[0] for h in handles)
    handle = handles[0]
    handles.clear()
    fresh = run(plan, matching_backend="native", **options)
    assert fresh == first
    assert handles[0] is not handle
    reference = run(plan, matching_backend="pymatching", **options)
    assert dict(first, matching_backend="pymatching") == reference
    handles.clear()
    assert run(plan, matching_backend="native", checkpoint=path, **options) == first
    assert not handles
    extended = run(
        plan, matching_backend="native", checkpoint=path, extra_shots=64, **options
    )
    assert extended["stages"][: len(first["stages"])] == first["stages"]
    assert extended["total_shots"] == first["total_shots"] + 64
    assert handles and handles[0] is not handle


@pytest.mark.parametrize("window", [8, 9])
def test_native_matching_certificate(
    window: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("stim", minversion="1.16")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=7, gates=2)
    opts = dict(
        matching_backend="native",
        window=window,
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 32, 32, 64, 256, 128),
        seed=2041,
    )

    def fail(*args, **kwargs):
        pytest.fail("native proof used a PyMatching window")

    monkeypatch.setattr("pymatching.Matching", fail)
    requested = qec.estimate_surgery_stratified(
        plan, refine_four="direct", direct_five=True, bound_eight=True, **opts
    )
    if window == 9:
        proof = requested["triple_certificate"]
        assert proof["certified"]
        assert all(w["backend"] == "native" for w in proof["lanes"][0]["windows"])
        assert requested["conditional_four"] and requested["directed_five"]
        assert requested["bound_eight"]
        assert all(
            row["exact"] and not row["shots"] for row in requested["strata"][1:4]
        )
        return
    ordinary = qec.estimate_surgery_stratified(plan, **opts)
    assert not requested["triple_certificate"]["certified"]
    assert not requested["conditional_four"] and not requested["directed_five"]
    assert requested["strata"] == ordinary["strata"]


@pytest.mark.parametrize("workers", [0, True, 1.5, 11, 2])
def test_invalid_decoder_workers(workers: object) -> None:
    pytest.importorskip("stim", minversion="1.16")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    with pytest.raises(ValueError, match="decoder_workers"):
        qec.estimate_surgery_stratified(
            _plan(),
            expected="0",
            noise=0.001,
            shots_by_order=(1,),
            decoder_workers=workers,
        )


def test_native_parallel_replay_restart_and_extension(tmp_path: Path) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("stim", minversion="1.16")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=3, gates=2)
    options = dict(
        matching_backend="native",
        expected="0",
        noise=0.003,
        shots_by_order=(1, 32, 64, 128),
        batch_shots=11,
        target_width=1e-12,
        seed=42,
    )
    run = qec.estimate_surgery_stratified
    one, many = tmp_path / "one.json", tmp_path / "many.json"
    baseline = run(plan, checkpoint=one, **options)
    parallel = run(plan, checkpoint=many, decoder_workers=4, **options)
    assert parallel == dict(baseline, decoder_workers=4)
    assert run(plan, checkpoint=many, **options) == baseline
    serial = run(plan, checkpoint=one, extra_shots=83, **options)
    resumed = run(plan, checkpoint=many, decoder_workers=3, extra_shots=83, **options)
    assert resumed == dict(serial, decoder_workers=3)


def test_native_parallel_shards_have_private_handles_and_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, get_ident

    from flagquantum.qec._surgery.decoding.probe import _Program
    from flagquantum.qec._surgery.estimation.replay import _Replay

    graph = DecodingGraph(
        7, 2, tuple(DecodingGraphEdge((i, 7), 0.01, (i % 2,)) for i in range(7))
    )
    program = _Program.__new__(_Program)
    program._setup(graph, "native")
    program.detector_widths = (1, 3, 3)
    vm = _Replay.__new__(_Replay)
    vm.window, vm.commit = 2, 1
    vm.decoder_workers = 3
    events = np.arange(127, dtype=np.uint8)[:, None]
    expected = _Stream(graph, len(events), 2, 1, backend="native").decode_packed_record(
        events, program.detector_widths
    )
    barrier = Barrier(3, timeout=10)
    handles = {}
    original = _Stream.decode_packed_record

    def track(self, bits, widths):
        handle = self.cache.local.native
        assert handles.setdefault(get_ident(), handle) is handle
        barrier.wait()
        return original(self, bits, widths)

    monkeypatch.setattr(_Stream, "decode_packed_record", track)
    with ThreadPoolExecutor(max_workers=3) as pool:
        vm.decoder_pool = pool
        for batch in (events, events[::-1]):
            predicted = vm._predict(program, batch, True, program.cache)
            np.testing.assert_array_equal(
                predicted, expected if batch is events else expected[::-1]
            )
    assert len({id(h) for h in handles.values()}) == 3
