"""Independent checks for higher-order correction and shortest-path weights."""

import math
import os
from collections import defaultdict
from itertools import combinations

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch

from flagquantum.experimental import qec
from flagquantum.qec._surgery.accelerators.device_sampling import _DeviceSampler
from flagquantum.qec._surgery.cache.graph_cache import _NativeGraph
from flagquantum.qec._surgery.decoding.stream import _Stream
from flagquantum.qec._surgery.estimation import strata
from flagquantum.qec._surgery.sampling.paths import _END, _START, _distances
from flagquantum.qec._surgery.sampling.wide_sampling import (
    _build_wide,
    _certified_order,
    _WideLaw,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("d", [9, 11])
@pytest.mark.parametrize("backend", ["numpy", "cpu"])
def test_partition_by_enumeration(d: int, backend: str) -> None:
    _check_partition(d, backend)


@pytest.mark.gpu
@pytest.mark.parametrize("d", [9, 11])
def test_cuda_partition_by_enumeration(d: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    _check_partition(d, "cuda")


def _check_partition(d: int, backend: str) -> None:
    k = (d + 1) // 2
    edges = [
        (_START, 0),
        *((i, i + 1) for i in range(d - 2)),
        (d - 2, _END),
        (0, 100),
        (100, 2),
        (1, 101),
    ]
    ids = np.array([*range(len(edges)), 0, -1])
    odds = np.linspace(1, 2, len(ids))
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    law = _WideLaw(edges, ids, odds, k, _distances(adj, _START), _distances(adj, _END))
    first = set(range(d))
    second = (first - {1, 2}) | {d, d + 1}
    mass = np.zeros(3)
    inclusion = np.zeros(len(ids))
    for selected in combinations(range(len(ids)), k):
        projected = set(ids[list(selected)]) - {-1}
        weight = math.prod(odds[i] for i in selected)
        group = (
            2
            if len(projected) < k
            else 0 if projected <= first or projected <= second else 1
        )
        mass[group] += weight
        if group == 1:
            inclusion[list(selected)] += weight
    np.testing.assert_allclose(law.shares, mass / mass.sum(), rtol=1e-12)
    if backend == "numpy":
        samples = law.other(20000, np.random.default_rng(13))
    else:
        effects = np.eye(len(ids), dtype=np.uint8)
        sampler = _DeviceSampler(law, None, effects, torch.device(backend))
        sampler.generator.manual_seed(13)
        samples = sampler.draw(20000, k, 1).cpu().numpy()
        with pytest.raises(ValueError, match="leading-order"):
            sampler.draw(1, k, 0)
    for row in ids[samples]:
        s = set(row) - {-1}
        assert len(s) == k and not s <= first and not s <= second
    np.testing.assert_allclose(
        np.bincount(samples.ravel(), minlength=len(ids)) / len(samples),
        inclusion / mass[1],
        atol=0.02,
    )


def test_proof_requires_strict_margin_at_every_cut() -> None:
    cut = dict(gap=11, min_cost=1.0, max_cost=1.19)
    component = dict(boundary_distance=11)
    lane = dict(components=[component], windows=[cut.copy(), cut])
    assert _certified_order(lane, 5) == 5
    cut["max_cost"] = 1.2
    assert _certified_order(lane, 5) == 4
    cut.update(max_cost=1.19, gap=10)
    assert _certified_order(lane, 5) == 4
    component["boundary_distance"] = 8
    assert _certified_order(lane, 5) == 3


_WINDOWS = [(9, 11, 3), (11, 24, 3), (11, 17, 7), (11, 13, 3), (11, 13, 1)]


@pytest.mark.parametrize("d,window,commit", _WINDOWS)
def test_real_path_and_complements(d: int, window: int, commit: int) -> None:
    _check_real_path_and_complements(d, window, commit, cuda=False)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("d,window,commit", _WINDOWS)
def test_cuda_real_path_and_complements(d: int, window: int, commit: int) -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    _check_real_path_and_complements(d, window, commit, cuda=True)


def _check_real_path_and_complements(
    d: int, window: int, commit: int, *, cuda: bool
) -> None:
    from flagquantum.qec._surgery.accelerators.matching import _TritonReplay

    stim = pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("pymatching")
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(d, gates=2)
    k = (d + 1) // 2
    layout = strata._Layout(
        plan, 2, 2040, 1e-8, window, commit, True, faults=(), trace=False
    )
    layout.matching_backend = "native"
    layout.ideal = stim.Circuit()
    layout.lane_programs = []
    layout.replay_caches = {}
    for event in strata._emit_instructions(plan):
        layout.dispatch(event)
    layout._finish_plan()
    p = layout.prepare_models(True)
    [(program, model)] = layout.models
    graph = program.graph
    if isinstance(graph, _NativeGraph):
        graph = graph.materialize()
    law = _build_wide(graph, model, p, k)
    table = strata._effects(layout.models, len(p))
    assert law is not None and table is not None
    rng = np.random.default_rng(13)
    path = []
    vertex = 0
    for step in range(d):
        choices = law.steps == step
        if step:
            choices &= law.start == vertex
        edge = rng.choice(np.flatnonzero(choices))
        vertex = law.end[edge]
        path.append(rng.choice(np.flatnonzero(law.ids == edge)))
    if cuda and window == 13 and commit == 1:
        from flagquantum.qec._surgery.accelerators.matching import _TableLimitError

        with pytest.raises(_TableLimitError, match="memory limit"):
            _TritonReplay(graph, program.detector_widths, window, commit)
        return
    replay = (
        _TritonReplay(graph, program.detector_widths, window, commit) if cuda else None
    )
    for count in (k - 1, k):
        selected = np.array(list(combinations(path, count)))
        packed = np.bitwise_xor.reduce(table[selected], axis=1)
        decoder = _Stream(graph, len(selected), window, commit, backend="native")
        predicted = decoder.decode_packed_record(
            packed[:, :-1].copy(), program.detector_widths
        )
        assert np.all((predicted[:, 1] ^ ((packed[:, -1] >> 1) & 1)) == (count == k))

        if replay is not None:
            actual, _ = replay.decode(packed[:, :-1].copy())
            np.testing.assert_array_equal(actual, predicted)

    opts = dict(
        noise=1e-8,
        shots_by_order=(1,) + (8,) * (k - 1) + (128,),
        window=window,
        decoder_device="cuda" if cuda else "cpu",
        commit=commit,
        direct_five=True,
        direct_six=d == 11,
        seed=2041,
        matching_backend="native",
    )
    for bit in (0, 1):
        r = qec.estimate_surgery_stratified(plan, expected=str(bit), **opts)
        assert r["triple_certificate"]["corrected_through"] == k - 1
        if d == 11 and window == 17:
            cuts = r["triple_certificate"]["lanes"][0]["windows"]
            assert [cut["gap"] for cut in cuts] == [11, None]
            if replay is not None:
                assert replay._views is not None and replay._views.other is not None
                assert len(replay.pairs) + len(replay._views.other.pairs) <= 4_000_000
                assert replay.plan[3:6].tolist() == [0, 424, 1024]
        assert r["total_shots"] == 129
        assert all(
            row["shots"] == 0 and row["conditional_rate"] == bit
            for row in r["strata"][1:k]
        )
        flip, residual, corrected = r["strata"][k]["subgroups"]
        assert (
            flip["conditional_rate"] == 1 - bit and corrected["conditional_rate"] == bit
        )
        assert residual["shots"] == 128
        if cuda:
            result = qec.estimate_surgery_stratified(
                plan, expected=str(bit), sampling_device="cuda", batch_shots=63, **opts
            )
            assert (
                result["resident_detector_records"] == result["sampling_records"] == 128
            )
            assert result["strata"][k]["subgroups"][1]["failures"] == 128 * bit
            assert result["lower"] == r["lower"] and result["upper"] == r["upper"]
            assert result["tail_mass"] == r["tail_mass"]
    opts["noise"] = 1e-6
    if cuda:
        with pytest.raises(ValueError, match="certified"):
            qec.estimate_surgery_stratified(
                plan, expected="0", sampling_device="cuda", **opts
            )
    if d == 11:
        with pytest.raises(ValueError, match="certified fifth-order"):
            qec.estimate_surgery_stratified(plan, expected="0", **opts)
    else:
        r = qec.estimate_surgery_stratified(plan, expected="0", **opts)
        assert not r["directed_five"] and r["strata"][4]["shots"] == 8


def test_single_window_pads_only_final_detector_byte() -> None:
    from flagquantum.qec._surgery.accelerators.projection import _Projection

    widths = (120,) * 23
    keep = np.tile(np.arange(120) % 2 == 0, len(widths))
    for mask in (keep, ~keep):
        full = _Projection.build(mask, widths, align_after=range(0))
        streaming = _Projection.build(mask, widths)
        assert 2 * (len(full.sources) + 1) ** 2 <= 4_000_000
        assert 2 * (len(streaming.sources) + 1) ** 2 > 4_000_000
        assert full.window(0, 2760, 2760) == (0, 1384, 1384)
        np.testing.assert_array_equal(full.sources[:1380], np.flatnonzero(mask))
        assert (full.sources[1380:] == -1).all()
        assert streaming.cuts[120] == 64


def test_projection_masks_partial_window_end_without_moving_carry() -> None:
    from flagquantum.qec._surgery.accelerators.projection import _Projection

    # Ten rounds, window seven and commit four. Only round four can
    # start another window. The first right endpoint is inside a byte.
    keep = np.tile(np.arange(8) < 3, 10)
    view = _Projection.build(keep, (8,) * 10, align_after=range(4, 8, 4))
    assert view.window(0, 32, 56) == (0, 16, 25)
    assert view.window(32, 80, 80) == (16, 40, 40)
    assert view.targets[32] == 16
    np.testing.assert_array_equal(view.sources[view.sources >= 0], np.flatnonzero(keep))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("window,commit", [(25, 3), (18, 8)])
def test_hzh_fits_split_table_budget(window: int, commit: int) -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    import flagquantum as fq
    from tests.qec.test_surgery_paths import _plan

    plan = _plan(fq.Circuit(1).h(0).z(0).h(0), 11)
    result = qec.estimate_surgery_stratified(
        plan,
        expected="1",
        noise=1e-8,
        matching_backend="native",
        decoder_device="cuda",
        sampling_device="cuda",
        window=window,
        commit=commit,
        direct_six=True,
        shots_by_order=(1, 8, 8, 8, 8, 8, 4096, 4096),
        batch_shots=4096,
        seed=2041,
    )
    assert result["triple_certificate"]["corrected_through"] == 5
    assert result["strata"][0]["conditional_rate"] == 0
    assert result["sampling_records"] == result["resident_detector_records"] == 8192
    assert result["decoder_records"] == 8193


def test_x_six_fault_residual_failures() -> None:
    """Six faults can flip the target without lying on a shortest path."""
    stim = pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("pymatching")
    import flagquantum as fq
    from tests.qec.test_surgery_paths import _plan

    plan = _plan(fq.Circuit(1).x(0), 11)
    layout = strata._Layout(plan, 2, 2040, 1e-8, 3, 1, True, faults=(), trace=False)
    layout.matching_backend = "native"
    layout.ideal = stim.Circuit()
    layout.lane_programs = []
    layout.replay_caches = {}
    for event in strata._emit_instructions(plan):
        layout.dispatch(event)
    layout._finish_plan()
    rates = layout.prepare_models(True)
    [(program, model)] = layout.models
    graph = program.graph
    if isinstance(graph, _NativeGraph):
        graph = graph.materialize()
    law = _build_wide(graph, model, rates, 6)
    effects = strata._effects(layout.models, len(rates))
    assert law is not None and effects is not None
    assert graph.num_detectors == 240
    # Use packed effect signatures so reordering mechanisms is harmless.
    # Bits 240 and 241 are observable labels. Only the first two examples
    # select a same-layer edge. The third needs one in the correction.
    signatures = [
        [
            (20, 130, 138, 139),
            (13, 14, 23, 24),
            (12, 23),
            (4, 14),
            (10, 130),
            (40, 150, 158, 159),
        ],
        [
            (41, 161),
            (72, 73, 82, 241),
            (56, 57, 165, 175),
            (61, 72, 73, 180),
            (156, 167),
            (54, 163),
        ],
        [
            (38, 148, 158, 241),
            (30, 39),
            (30, 31, 138, 139),
            (22, 131, 132, 141),
            (23, 134),
            (36, 145),
        ],
    ]
    index = {
        tuple(np.flatnonzero(np.unpackbits(row, bitorder="little")).tolist()): i
        for i, row in enumerate(effects)
        if rates[i] > 0
    }
    selected = np.array([[index[s] for s in row] for row in signatures])
    projected = law.ids[selected]
    assert np.all(projected >= 0)
    assert np.all(np.diff(np.sort(projected, axis=1), axis=1) > 0)
    assert not law._chain(projected).any()
    np.testing.assert_array_equal((law.steps[projected] == 11).sum(axis=1), [1, 1, 0])
    packed = np.bitwise_xor.reduce(effects[selected], axis=1)
    for backend in ("native", "pymatching"):
        decoder = _Stream(graph, len(selected), 3, 1, backend=backend)
        predicted = decoder.decode_packed_record(
            packed[:, :-1].copy(), program.detector_widths
        )
        assert np.all(predicted[:, 1] != ((packed[:, -1] >> 1) & 1))


@pytest.mark.parametrize("backend", ["native", "pymatching"])
@pytest.mark.parametrize("heavy,expected", [(6.9, 0), (7.1, 1)])
def test_six_fault_correction_can_take_seven_edges(
    backend: str, heavy: float, expected: int
) -> None:
    """A five-fault certificate alone cannot exclude longer logical paths."""
    stim = pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.qec._surgery.certification.triples import _certify
    from flagquantum.qec._surgery.decoding.probe import _Program
    from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

    # Three length-eleven rails connect opposite boundary labels. Bridges
    # at layers three and eight allow a length-thirteen crossing. The six
    # alternating faults include both bridges, so no length-twelve crossing
    # contains them. The seven complementary edges cost 42 in total.
    faults = {(0, 1), (2, 12), (13, 14), (15, 16), (17, 27), (28, 29)}
    # Detector 30 provides a mechanism outside the target component.
    pairs = [(2, 12), (17, 27), (30, 31)]
    for start in (0, 10, 20):
        pairs.extend((i, i + 1) for i in range(start, start + 9))
        pairs.extend([(start, 31), (start + 9, 31)])
    edges = []
    instructions = []
    for u, v in pairs:
        weight = heavy if (u, v) in faults else 6.0
        probability = 1 / (1 + math.exp(weight))
        label = v == 31 and u in (0, 10, 20)
        edges.append(DecodingGraphEdge((u, v), probability, (1,) if label else ()))
        suffix = f" D{v}" if v != 31 else " L1" if label else ""
        instructions.append(f"error({probability}) D{u}{suffix}")
    graph = DecodingGraph(31, 2, tuple(edges))
    model = stim.DetectorErrorModel("\n".join(instructions))
    program = _Program.__new__(_Program)
    program._setup(graph, backend)
    program.detector_widths = (31,)
    proof = _certify([(program, model)], len(edges), 3, 1)
    assert proof["certified"]
    assert _certified_order(proof["lanes"][0], 5) == 5
    law = _build_wide(graph, model, np.array([e.probability for e in edges]), 6)
    assert law is not None
    selected = np.array([[pair in faults for pair in pairs]])
    projected = law.ids[selected[0]][None, :]
    assert (law.steps[projected] == 11).sum() == 2
    assert not law._chain(projected).item()
    events, actual, _ = model.compile_sampler(seed=3).sample(
        1, recorded_errors_to_replay=selected
    )
    decoder = _Stream(graph, 1, 3, 1, backend=backend)
    decoder.push(events)
    assert (decoder.finish()[0, 1] ^ actual[0, 1]) == expected


@pytest.mark.parametrize("distance", [9, 11])
def test_wide_partition_survives_reference_and_cutoff_changes(
    distance: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reusing preparation must preserve conditional draws and the omitted tail."""
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    import flagquantum as fq
    from flagquantum.qec._surgery.cache import preparation
    from flagquantum.qec._surgery.cache.byte_cache import _ByteCache
    from tests.qec.test_surgery_paths import _plan

    monkeypatch.setattr(preparation, "_preparations", _ByteCache())
    plan = _plan(fq.Circuit(1).x(0), distance)
    k = (distance + 1) // 2
    budget = (1,) + (8,) * (k - 1) + (513,)

    def estimate(expected: str, extra: tuple[int, ...], noise: float = 1e-8) -> dict:
        return qec.estimate_surgery_stratified(
            plan,
            expected=expected,
            noise=noise,
            matching_backend="native",
            direct_five=True,
            direct_six=distance == 11,
            shots_by_order=budget + extra,
            window=3,
            commit=1,
            batch_shots=128,
            seed=836017,
        )

    short = estimate("1", ())
    full = estimate("1", (515,))
    reverse = estimate("0", (515,))
    assert full["total_shots"] == 1 + 513 + 515
    assert full["strata"][0]["conditional_rate"] == 0
    assert reverse["strata"][0]["conditional_rate"] == 1
    assert short["strata"][k]["failures"] == full["strata"][k]["failures"]
    assert short["tail_mass"] > full["tail_mass"] > 0
    assert math.isclose(
        short["tail_mass"],
        full["strata"][k + 1]["mass"] + full["tail_mass"],
        rel_tol=1e-11,
    )
    for a, b in zip(full["strata"], reverse["strata"], strict=True):
        assert a["mass"] == b["mass"]
        assert a["failures"] + b["failures"] == a["shots"]
        assert math.isclose(a["conditional_rate"] + b["conditional_rate"], 1.0)
    groups = full["strata"][k]["subgroups"]
    assert [g["name"] for g in groups] == ["path_flip", "residual", "corrected"]
    assert [g["share"] for g in groups] == [
        g["share"] for g in reverse["strata"][k]["subgroups"]
    ]
    assert estimate("1", (515,), 1e-9)["tail_mass"] < full["tail_mass"]
    assert estimate("1", (515,))["strata"] == full["strata"]


def test_sixth_order_rechecks_cost_certificate_after_noise_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same full window can lose its five-edge cost bound at higher noise."""
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.qec._surgery.cache import preparation
    from flagquantum.qec._surgery.cache.byte_cache import _ByteCache
    from tests.qec.test_surgery_checkpoint import _plan

    monkeypatch.setattr(preparation, "_preparations", _ByteCache())
    plan = _plan(11, gates=2)

    def estimate(noise: float) -> dict:
        return qec.estimate_surgery_stratified(
            plan,
            expected="0",
            noise=noise,
            matching_backend="native",
            direct_five=True,
            direct_six=True,
            shots_by_order=(1, 8, 8, 8, 8, 8, 64, 64),
            window=100,
            commit=1,
            seed=930011,
        )

    low = estimate(1e-8)
    assert low["directed_six"]
    assert low["total_shots"] == 129
    with pytest.raises(ValueError, match="certified fifth-order partition"):
        estimate(1e-7)
    assert estimate(1e-8)["strata"] == low["strata"]


@pytest.mark.parametrize(
    "noise, flips", [(1e-7, False), (1.27e-5, False), (1.28e-5, True), (1.3e-5, True)]
)
def test_hh_five_fault_logical_path(noise: float, flips: bool) -> None:
    """The same five faults can lose to a cheaper six-edge correction."""
    stim = pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("pymatching")
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(11, gates=2)
    layout = strata._Layout(plan, 2, 2040, noise, 100, 1, True, faults=(), trace=False)
    layout.matching_backend = "native"
    layout.ideal = stim.Circuit()
    layout.lane_programs = []
    layout.replay_caches = {}
    events = list(strata._emit_instructions(plan))
    for event in events:
        layout.dispatch(event)
    layout._finish_plan()
    rates = layout.prepare_models(False)
    [(program, model)] = layout.models
    graph = program.graph
    if isinstance(graph, _NativeGraph):
        graph = graph.materialize()
    assert graph.num_detectors == 2760
    # Identify mechanisms by their complete detector effects. In the target
    # component the projected path runs from detector 2646 to detector 2705.
    signatures = [
        (2646, 2647, 2656, 2657),
        (2657, 2658, 2669, 2670),
        (2670, 2671, 2680, 2681),
        (2681, 2682, 2693, 2694),
        (2694, 2695, 2704, 2705),
    ]
    effects = strata._effects(layout.models, len(rates))
    assert effects is not None

    def mechanism(signature: tuple[int, ...]) -> int:
        effect = np.zeros(effects.shape[1] * 8, dtype=np.uint8)
        effect[list(signature)] = 1
        matches = np.all(effects == np.packbits(effect, bitorder="little"), axis=1)
        return int(np.flatnonzero(matches & (rates > 0))[0])

    selected = np.zeros((34, model.num_errors), dtype=np.bool_)
    for bit, signature in enumerate(signatures):
        selected[:32, mechanism(signature)] = (np.arange(32) >> bit) & 1

    # The sixth-order geometry alone cannot certify either deterministic
    # group. Add an invisible mechanism to the five faults, then try the
    # six remaining edges of the same shortest path in a separate shot.
    law = _build_wide(graph, model, rates, 6)
    assert law is not None
    invisible = mechanism((0, 6))
    assert law.ids[invisible] == -1
    selected[32] = selected[31]
    selected[32, invisible] = True
    complement = [
        (2527, 2536, 2646, 2761),
        (2586, 2597, 2598, 2705),
        (2479, 2488, 2587, 2598),
        (2468, 2479, 2578, 2587),
        (2459, 2468, 2567, 2578),
        (2448, 2459, 2567),
    ]
    selected[33, [mechanism(s) for s in complement]] = True
    projected = law.ids[selected[33]]
    assert len(set(projected)) == 6 and np.all(projected >= 0)
    assert law._chain(projected[None, :]).item()
    np.testing.assert_array_equal(selected[32:].sum(axis=1), [6, 6])
    syndromes, actual, _ = model.compile_sampler(seed=11).sample(
        len(selected), recorded_errors_to_replay=selected
    )
    expected = np.zeros(len(selected), dtype=np.bool_)
    expected[31:] = [flips, flips, not flips]
    for backend in ("native", "pymatching"):
        decoder = _Stream(graph, len(selected), 100, 1, backend=backend)
        offset = 0
        for width in program.detector_widths:
            decoder.push(syndromes[:, offset : offset + width])
            offset += width
        np.testing.assert_array_equal(decoder.finish()[:, 1] ^ actual[:, 1], expected)
    layout.decoder_workers = 1
    layout.decoder_pool = None
    packed = np.packbits(selected, axis=1, bitorder="little")
    frame = layout._replay_flips(plan, events, packed, [0])()
    np.testing.assert_array_equal(frame[:, 0] ^ frame[0, 0], expected)


def test_hh_six_fault_crossing_with_unselected_horizontal_edge() -> None:
    """The failing half of a length-twelve crossing can omit its horizontal edge."""
    stim = pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("pymatching")
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(11, gates=2)
    layout = strata._Layout(plan, 2, 2040, 1e-7, 100, 1, True, faults=(), trace=False)
    layout.matching_backend = "native"
    layout.ideal = stim.Circuit()
    layout.lane_programs = []
    layout.replay_caches = {}
    events = list(strata._emit_instructions(plan))
    for event in events:
        layout.dispatch(event)
    layout._finish_plan()
    rates = layout.prepare_models(False)
    [(program, model)] = layout.models
    graph = program.graph
    if isinstance(graph, _NativeGraph):
        graph = graph.materialize()
    assert graph.num_detectors == 2760
    effects = strata._effects(layout.models, len(rates))
    law = _build_wide(graph, model, rates, 6)
    assert effects is not None and law is not None

    # Bit 2761 is observable 1. The step between 49 and 169 stays at
    # layer five. Both complementary subsets lie outside the shortest DAG
    # chains, although only the first subset selects this step.
    path = (2761, 5, 16, 27, 38, 49, 169, 60, 71, 82, 93, 104)
    mechanisms = []
    for i in range(len(path)):
        effect = np.zeros(effects.shape[1] * 8, dtype=np.uint8)
        effect[list(path[i : i + 2])] = 1
        matches = np.all(effects == np.packbits(effect, bitorder="little"), axis=1)
        mechanisms.append(int(np.flatnonzero(matches & (rates > 0))[0]))
    subsets = np.array([[0, 1, 2, 3, 5, 7], [4, 6, 8, 9, 10, 11]])
    selected = np.asarray(mechanisms)[subsets]
    projected = law.ids[selected]
    assert np.all(projected >= 0) and np.unique(projected).size == 12
    assert not law._chain(projected).any()
    np.testing.assert_array_equal((law.steps[projected] == 11).sum(axis=1), [1, 0])
    # A seventh invisible mechanism preserves the six-edge outcome.
    # A parallel mechanism cancels an edge, leaving five. A fresh target
    # edge preserves the common syndrome and opposite labels of the pair.
    invisible = int(np.flatnonzero(law.ids == -1)[0])
    parallel = []
    for row in selected:
        matches = np.isin(law.ids, law.ids[row])
        matches[row] = False
        parallel.append(int(np.flatnonzero(matches)[0]))
    fresh = int(np.flatnonzero((law.ids >= 0) & ~np.isin(law.ids, projected))[0])
    seven = np.column_stack(
        (np.tile(selected, (3, 1)), [invisible, invisible, *parallel, fresh, fresh])
    )
    assert np.all(np.diff(np.sort(seven, axis=1), axis=1) > 0)
    odd_counts = []
    for row in law.ids[seven]:
        counts = np.bincount(row[row >= 0])
        odd_counts.append(int(np.count_nonzero(counts % 2)))
    assert odd_counts == [6, 6, 5, 5, 7, 7]
    packed = np.vstack(
        [np.bitwise_xor.reduce(effects[group], axis=1) for group in (selected, seven)]
    )
    for i in (0, 2, 6):
        np.testing.assert_array_equal(packed[i, :-1], packed[i + 1, :-1])
        assert packed[i, -1] ^ packed[i + 1, -1] == 2
    layout.decoder_workers = 1
    layout.decoder_pool = None
    mask = np.zeros((9, len(rates)), dtype=np.uint8)
    mask[np.arange(1, 3)[:, None], selected] = 1
    mask[np.arange(3, 9)[:, None], seven] = 1
    bits = np.packbits(mask, axis=1, bitorder="little")
    frame = layout._replay_flips(plan, events, bits, [0])()
    flips = frame[1:, 0] ^ frame[0, 0]
    np.testing.assert_array_equal(flips[:6], [0, 1, 0, 1, 0, 0])
    assert flips[6] != flips[7]
    for backend in ("native", "pymatching"):
        decoder = _Stream(graph, len(packed), 100, 1, backend=backend)
        predicted = decoder.decode_packed_record(
            packed[:, :-1].copy(), program.detector_widths
        )
        np.testing.assert_array_equal(predicted[:, 1] ^ (packed[:, -1] >> 1), flips)

    # A 13-step crossing can fail only when all seven selected faults
    # are present. Check each single deletion against the full replay.
    crossing = (2761, 853, 862, 873, 882, 1002, 1015, 1133, 1144, 1157, 1166, 1057, 946)
    faults = []
    for step in (0, 4, 5, 6, 7, 8, 9):
        effect = np.zeros(effects.shape[1] * 8, dtype=np.uint8)
        effect[list(crossing[step : step + 2])] = 1
        matches = np.all(effects == np.packbits(effect, bitorder="little"), axis=1)
        faults.append(int(np.flatnonzero(matches & (rates > 0))[0]))
    edges = law.ids[faults]
    assert np.all(edges >= 0) and np.unique(edges).size == 7
    mask.fill(0)
    mask[1:, faults] = 1
    mask[np.arange(2, 9), faults] = 0
    bits = np.packbits(mask, axis=1, bitorder="little")
    frame = layout._replay_flips(plan, events, bits, [0])()
    expected = [1, 0, 0, 0, 0, 0, 0, 0]
    np.testing.assert_array_equal(frame[1:, 0] ^ frame[0, 0], expected)
    records = np.stack(
        [np.bitwise_xor.reduce(effects[row.astype(bool)]) for row in mask[1:]]
    )
    for backend in ("native", "pymatching"):
        decoder = _Stream(graph, len(records), 100, 1, backend=backend)
        predicted = decoder.decode_packed_record(
            records[:, :-1].copy(), program.detector_widths
        )
        np.testing.assert_array_equal(predicted[:, 1] ^ (records[:, -1] >> 1), expected)

    # Preserve a failing six-edge syndrome with two invisible mechanisms,
    # a cancelling pair on another edge, or two extra copies of one edge.
    # A single invisible mechanism also preserves the seven-edge crossing.
    positive = rates[: len(law.ids)] > 0
    hidden = np.flatnonzero((law.ids < 0) & positive)
    failing = selected[1]
    available = positive.copy()
    available[failing] = False
    multiplicity = np.bincount(law.ids[available & (law.ids >= 0)])
    candidates = np.flatnonzero(multiplicity >= 2)
    overlap = np.isin(candidates, law.ids[failing])
    eight = np.empty((4, 8), dtype=int)
    eight[:3, :6] = failing
    eight[0, 6:] = hidden[:2]
    for index, edge in enumerate((candidates[~overlap][0], candidates[overlap][0]), 1):
        eight[index, 6:] = np.flatnonzero(available & (law.ids == edge))[:2]
    eight[3, :7] = faults
    eight[3, 7] = hidden[0]
    assert np.all(np.diff(np.sort(eight, axis=1), axis=1) > 0)
    for row, peak in zip(law.ids[eight], (1, 2, 3, 1), strict=True):
        assert np.bincount(row[row >= 0]).max() == peak
    mask.fill(0)
    mask[np.arange(1, 5)[:, None], eight] = 1
    bits = np.packbits(mask[:5], axis=1, bitorder="little")
    frame = layout._replay_flips(plan, events, bits, [0])()
    np.testing.assert_array_equal(frame[1:, 0] ^ frame[0, 0], [1, 1, 1, 1])
    records = np.bitwise_xor.reduce(effects[eight], axis=1)
    for backend in ("native", "pymatching"):
        decoder = _Stream(graph, len(records), 100, 1, backend=backend)
        predicted = decoder.decode_packed_record(
            records[:, :-1].copy(), program.detector_widths
        )
        np.testing.assert_array_equal(
            predicted[:, 1] ^ (records[:, -1] >> 1), [1, 1, 1, 1]
        )


def test_hh_six_fault_crossing_with_competing_completions() -> None:
    """A costlier complement does not rule out a cheaper one for the same faults."""
    stim = pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    pytest.importorskip("pymatching")
    from flagquantum.qec._surgery.certification.triples import _CostCache
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(11, gates=2)
    layout = strata._Layout(plan, 2, 2040, 1e-7, 100, 1, True, faults=(), trace=False)
    layout.matching_backend = "native"
    layout.ideal = stim.Circuit()
    layout.lane_programs = []
    layout.replay_caches = {}
    events = list(strata._emit_instructions(plan))
    for event in events:
        layout.dispatch(event)
    layout._finish_plan()
    rates = layout.prepare_models(False)
    [(program, model)] = layout.models
    graph = program.graph
    if isinstance(graph, _NativeGraph):
        graph = graph.materialize()
    effects = strata._effects(layout.models, len(rates))
    assert effects is not None and graph.num_detectors == 2760
    # Each tuple lists detector bits plus observable bit 2761 where applicable.
    # Rows 1 and 2 complete row 0 at different costs. Rows 3 and 4
    # are complementary optimal corrections tied on a second syndrome.
    groups = (
        ((605, 616), (509, 616), (518, 627), (420, 431), (335, 442), (335, 344)),
        ((605, 2761), (509, 627), (411, 518), (411, 420), (431, 442), (344,)),
        ((605, 2761), (509, 627), (409, 518), (409, 420), (431, 442), (344,)),
        (
            (2327, 2338),
            (2332, 2430),
            (2439, 2450),
            (2450, 2761),
            (2443, 2552),
            (2434, 2445),
        ),
        ((2327,), (2430, 2439), (2332, 2441), (2434, 2443), (2338, 2445), (2441, 2552)),
    )
    weights = {edge.detectors: edge.weight for edge in graph.edges}
    costs = []
    choices = np.empty((len(groups), 6), dtype=np.int64)
    for j, group in enumerate(groups):
        cost = 0.0
        for k, bits in enumerate(group):
            key = (bits[0], bits[1] if len(bits) == 2 and bits[1] < 2760 else 2760)
            cost += weights[key]
            effect = np.zeros(effects.shape[1] * 8, dtype=np.uint8)
            effect[list(bits)] = 1
            matches = np.all(effects == np.packbits(effect, bitorder="little"), axis=1)
            choices[j, k] = np.flatnonzero(matches & (rates > 0))[0]
        costs.append(cost)
    assert costs[1] < costs[0] < costs[2]
    packed = np.bitwise_xor.reduce(effects[choices], axis=1)
    np.testing.assert_array_equal(packed[0, :-1], packed[1, :-1])
    np.testing.assert_array_equal(packed[0, :-1], packed[2, :-1])
    np.testing.assert_array_equal(packed[:3, -1] ^ packed[0, -1], [0, 2, 2])
    np.testing.assert_array_equal(packed[3, :-1], packed[4, :-1])
    assert packed[3, -1] ^ packed[4, -1] == 2
    layout.decoder_workers = 1
    layout.decoder_pool = None
    mask = np.zeros((len(groups) + 1, len(rates)), dtype=np.uint8)
    mask[np.arange(1, len(groups) + 1)[:, None], choices] = 1
    frame = layout._replay_flips(
        plan, events, np.packbits(mask, axis=1, bitorder="little"), [0]
    )()
    flips = frame[1:, 0] ^ frame[0, 0]
    np.testing.assert_array_equal(flips[:3], [1, 0, 0])
    assert flips[3] != flips[4]
    n = graph.num_detectors
    tied = np.unpackbits(packed[3:, :-1], axis=1, bitorder="little")
    singles = np.unpackbits(
        effects[choices[3:].ravel(), :-1], axis=1, bitorder="little"
    )
    for backend in ("native", "pymatching"):
        matcher = _CostCache(graph, backend == "native").get(0, n, n)
        _, optimum = matcher.decode(tied, return_weights=True)
        _, edge_costs = matcher.decode(singles, return_weights=True)
        np.testing.assert_allclose(
            edge_costs.reshape(2, 6).sum(axis=1), optimum, rtol=0, atol=1e-9
        )
        decoder = _Stream(graph, len(packed), 100, 1, backend=backend)
        predicted = decoder.decode_packed_record(
            packed[:, :-1].copy(), program.detector_widths
        )
        decoded = predicted[:, 1] ^ (packed[:, -1] >> 1)
        np.testing.assert_array_equal(decoded[:3], flips[:3])
        assert decoded[3] != decoded[4]

    # Both halves also excite four detectors in the other component.
    # The full detector records must agree before cancelling opposite labels.
    mixed = (
        (
            (1306, 1422),
            (1411,),
            (1422, 1529),
            (1512, 1620, 1621, 1631),
            (1528, 1539, 1540, 1647),
            (1647, 1756),
        ),
        (
            (1306, 1411),
            (1512, 1620, 1631, 2761),
            (1528, 1529, 1539, 1540),
            (1621, 1732),
            (1732, 1743),
            (1743, 1756),
        ),
    )
    selected = np.empty((2, 6), dtype=np.int64)
    for j, row in enumerate(mixed):
        for k, signature in enumerate(row):
            effect = np.zeros(effects.shape[1] * 8, dtype=np.uint8)
            effect[list(signature)] = 1
            matches = np.all(effects == np.packbits(effect, bitorder="little"), axis=1)
            selected[j, k] = np.flatnonzero(matches & (rates > 0))[0]
    packed = np.bitwise_xor.reduce(effects[selected], axis=1)
    np.testing.assert_array_equal(packed[0, :-1], packed[1, :-1])
    assert packed[0, -1] ^ packed[1, -1] == 2
    detectors = np.unpackbits(packed[0, :-1], bitorder="little")
    assert detectors[[1528, 1539, 1620, 1631]].all()
    mask.fill(0)
    mask[np.arange(1, 3)[:, None], selected] = 1
    replay = layout._replay_flips(
        plan, events, np.packbits(mask[:3], axis=1, bitorder="little"), [0]
    )()
    expected = replay[1:, 0] ^ replay[0, 0]
    assert expected.sum() == 1
    for backend in ("native", "pymatching"):
        decoder = _Stream(graph, len(packed), 100, 1, backend=backend)
        predicted = decoder.decode_packed_record(
            packed[:, :-1].copy(), program.detector_widths
        )
        np.testing.assert_array_equal(predicted[:, 1] ^ (packed[:, -1] >> 1), expected)
