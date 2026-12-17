"""Tensor proposal laws and exact replay of device-generated fault IDs."""

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery.accelerators import device_sampling
from flagquantum.qec._surgery.accelerators.device_sampling import (
    _DeviceSampler,
    _select,
)
from flagquantum.qec._surgery.cache import management as cache
from flagquantum.qec._surgery.estimation import replay as strata_execution
from flagquantum.qec._surgery.estimation import strata
from flagquantum.qec._surgery.sampling.paths import _Count

pytestmark = pytest.mark.unit


def test_conditional_cdf() -> None:
    cdf = torch.tensor(
        [[0.0, 0.3, 0.3, 0.5, 1.0], [0.2, 0.2, 0.8, 1.0, 1.0]], dtype=torch.double
    )
    u = torch.tensor([0.0, 0.3, 0.5, 0.999], dtype=torch.double)
    for i in range(2):
        assert torch.equal(
            _select(cdf, torch.full((4,), i), u),
            torch.searchsorted(cdf[i], u, right=True),
        )


def _options():
    return dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 32, 32, 64, 1025, 2049),
        direct_five=True,
        batch_shots=255,
        seed=2041,
    )


def test_tensor_law(monkeypatch):
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(7, 2)
    opts = _options()
    run = strata.estimate_surgery_stratified
    with pytest.raises(ValueError, match="sampling_kernel"):
        run(plan, **opts, sampling_kernel="triton")
    for invalid in (
        dict(sampling_workers=2),
        dict(adaptive=True),
        dict(refine_four="direct"),
        dict(decoder_devices=(0,), sampling_workers=1),
    ):
        with pytest.raises(ValueError, match="sampling_device"):
            run(
                plan,
                **opts,
                matching_backend="native",
                sampling_device="cuda",
                decoder_device="cuda",
                **invalid,
            )

    build = strata._build_five
    laws = []

    def capture(*args):
        law = build(*args)
        laws.append(law)
        return law

    from flagquantum.qec._surgery.cache import preparation
    from flagquantum.qec._surgery.cache.byte_cache import _ByteCache

    monkeypatch.setattr(preparation, "_preparations", _ByteCache())
    monkeypatch.setattr(strata, "_build_five", capture)
    run(plan, **opts)
    five = laws[0]
    four = five.four
    effects = np.random.default_rng(123).integers(
        0, 256, (len(four.ids), 5), dtype=np.uint8
    )
    before = device_sampling._sampling_tables.info()
    sampler = _DeviceSampler(four, five, effects, torch.device("cpu"))
    assert device_sampling._sampling_tables.info() == before
    assert sampler.tables.size == sum(t.nbytes for t in sampler.tables.tensors)
    assert all(
        any(t is edge for t in sampler.tables.tensors)
        for edge in sampler.tables.next_edge
    )
    # Rejection history in other batches must not change a batch's draws.
    state = torch.get_rng_state()
    packed = sampler.draw_batch(31, 2041, (5, 1), 7)
    other = sampler.draw_batch(31, 2041, (5, 1), 8)
    assert not torch.equal(packed, other)
    assert torch.equal(packed, sampler.draw_batch(31, 2041, (5, 1), 7))
    assert sampler.records == 93
    assert torch.equal(state, torch.get_rng_state())
    sampler.generator.manual_seed(21)
    for order, group in [(4, 1), (4, 3), (5, 1)]:
        ids = sampler.draw(2048, order, group).numpy()
        assert ids.shape == (2048, order)
        edges = four.ids[ids]
        assert (np.diff(np.sort(edges, axis=1), axis=1) > 0).all()
        if order == 5:
            hidden = edges[:, -1] < 0
            assert abs(hidden.mean() - five.mix[1:].sum() / five.mix.sum()) < 0.03
            assert (five.eight.terminal(edges[~hidden]) < 0).all()
        elif group == 3:
            assert five.eight.contains(edges).all()
        else:
            assert four.support.contains(edges).all()
            assert not five.eight.contains(edges).any()
            path = np.take_along_axis(
                edges, np.argsort(four.steps[edges], axis=1), axis=1
            )
            assert not four.after[path[:, :-1], path[:, 1:]].all(axis=1).any()

    six = strata._Six(five)
    assert six.shares.sum() == pytest.approx(1)
    assert (six.shares > 0).all()
    directed = _DeviceSampler(four, five, effects, torch.device("cpu"), six=six)
    directed.generator.manual_seed(483)
    for ids in (
        six.other(8192, np.random.default_rng(483)),
        directed.draw(8192, 6, 1).numpy(),
    ):
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        edges = four.ids[ids]
        visible = (edges >= 0).sum(1)
        assert visible.min() >= 4
        expected = np.array([six.mix[2:].sum(), six.mix[1], six.mix[0]]) / six.mix.sum()
        np.testing.assert_allclose(
            np.bincount(visible, minlength=7)[4:] / len(ids), expected, atol=0.025
        )
        assert (five.eight.terminal(edges[visible == 5, :5]) < 0).all()
        assert four.support.contains(edges[visible == 4, :4]).all()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("d", [9, 11])
def test_wide_device_replay(d: int, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.qec._surgery.sampling.wide_sampling import _WideLaw
    from tests.qec.test_surgery_checkpoint import _plan

    k = (d + 1) // 2
    plan = _plan(d, 2)
    opts = dict(
        expected="0",
        noise=1e-8,
        matching_backend="native",
        shots_by_order=(1,) + (8,) * (k - 1) + (4097,),
        batch_shots=2048,
        window=24 if d == 11 else 11,
        commit=3,
        direct_five=True,
        direct_six=d == 11,
        seed=2041,
    )
    run = strata.estimate_surgery_stratified
    saved: list[NDArray[np.int64]] = []
    draw = _DeviceSampler.draw

    def record(self: _DeviceSampler, n: int, order: int, subgroup: int) -> torch.Tensor:
        ids = draw(self, n, order, subgroup)
        assert ids.is_cuda
        saved.append(ids.cpu().numpy())
        return ids

    monkeypatch.setattr(_DeviceSampler, "draw", record)
    gpu = dict(decoder_device="cuda", sampling_device="cuda", decoder_pipeline=True)
    state = torch.cuda.get_rng_state()
    result = run(plan, **opts, **gpu)
    assert result["sampling_records"] == 4097 and result["decoder_records"] == 4098
    assert result["device_counted_records"] + result["resident_retry_records"] == 4097
    first = saved.copy()
    assert [len(ids) for ids in first] == [2048, 2048, 1]
    for kernel in ("torch", "triton"):
        saved.clear()
        check = run(plan, **opts, **gpu, sampling_kernel=kernel)
        assert check["strata"] == result["strata"]
        for a, b in zip(first, saved, strict=True):
            np.testing.assert_array_equal(a, b)
    assert torch.equal(state, torch.cuda.get_rng_state())

    def replay(self: _WideLaw, n: int, rng: np.random.Generator) -> NDArray[np.int64]:
        ids = saved.pop(0)
        assert ids.shape == (n, k)
        return ids

    # Extending the cutoff preserves the leading stream even on a cache hit.
    saved.clear()
    extended = dict(opts, shots_by_order=opts["shots_by_order"] + (257,))
    extra = run(plan, **extended, **gpu)
    assert extra["sampling_records"] == 4097 + 257
    assert extra["strata"][-1]["order"] == k + 1
    assert extra["strata"][-1]["shots"] == 257
    assert extra["strata"][-1]["packed_effects"]
    assert extra["tail_mass"] < result["tail_mass"]
    assert extra["tail_mass"] + extra["strata"][-1]["mass"] == pytest.approx(
        result["tail_mass"], rel=1e-10, abs=0
    )
    assert np.isclose(
        extra["upper"],
        sum(row["upper"] for row in extra["strata"]) + extra["tail_mass"],
        rtol=1e-14,
        atol=0,
    )
    next_ids = saved.pop()
    assert next_ids.shape == (257, k + 1) and (np.diff(next_ids, axis=1) > 0).all()
    for a, b in zip(first, saved, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="certified directed"):
        run(
            plan,
            **dict(extended, shots_by_order=extended["shots_by_order"] + (8,)),
            **gpu,
        )

    monkeypatch.setattr(_WideLaw, "other", replay)
    ref = run(plan, **opts)
    assert not saved

    def force(self: _Count, bits: NDArray[np.uint8], rng: np.random.Generator) -> None:
        assert self.k == k + 1
        bits.fill(0)
        np.bitwise_or.at(
            bits,
            (np.arange(len(bits))[:, None], next_ids // 8),
            (1 << (next_ids % 8)).astype(np.uint8),
        )

    monkeypatch.setattr(_Count, "force", force)
    saved.extend(first)
    host = run(plan, **extended)
    assert not saved
    assert extra["strata"][-1].pop("packed_effects")
    assert not host["strata"][-1].pop("packed_effects")
    for field in ("strata", "lower", "upper", "tail_mass"):
        assert extra[field] == host[field]
    for field in ("strata", "lower", "upper", "tail_mass"):
        assert result[field] == ref[field]


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(
    "order,directed,refine",
    [
        (4, False, False),
        (5, False, False),
        (6, False, False),
        (6, True, False),
        (4, False, True),
        (6, True, "pair"),
    ],
)
def test_cuda_replay(monkeypatch, order, directed, refine):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(7, 2)
    opts = dict(_options(), matching_backend="native", decoder_workers=2)
    opts["refine_four"] = refine
    if directed:
        opts["direct_six"] = True
    if order == 6:
        opts["shots_by_order"] += (4097,)
    if order == 4:
        opts.update(
            direct_five=False,
            direct_four=True,
            shots_by_order=opts["shots_by_order"][:-1],
        )
    run = strata.estimate_surgery_stratified
    draw = _DeviceSampler.draw
    saved = []

    def record(self, *args):
        ids = draw(self, *args)
        assert ids.is_cuda
        saved.append(ids.cpu().numpy())
        return ids

    monkeypatch.setattr(_DeviceSampler, "draw", record)
    gpu = dict(decoder_device="cuda", sampling_device="cuda", decoder_pipeline=True)
    store = device_sampling._sampling_tables
    store.clear()
    before = store.info()
    state = torch.cuda.get_rng_state()
    result = run(plan, **opts, **gpu)
    after = store.info()
    if refine:
        assert result["refine_four"]
    if refine == "pair":
        assert result["paired_four"]
    assert after["misses"] == before["misses"] + 1
    assert after["entries"] == 1 and 0 < after["bytes"] <= after["budget"]
    first = saved.copy()
    saved.clear()
    assert result == run(plan, **opts, **gpu)
    for a, b in zip(first, saved, strict=True):
        np.testing.assert_array_equal(a, b)
    saved.clear()
    with torch.cuda.stream(torch.cuda.Stream()):
        fused = run(plan, **opts, **gpu, sampling_kernel="triton")
    assert store.info()["hits"] == before["hits"] + 2
    assert store.info()["bytes"] == after["bytes"]
    assert fused.pop("sampling_kernel") == "triton"
    assert fused == result
    assert torch.equal(state, torch.cuda.get_rng_state())
    assert len(first) == len(saved)
    for a, b in zip(first, saved, strict=True):
        np.testing.assert_array_equal(a, b)

    def replay(draw, n, batch, *args):
        for start in range(0, n, batch):
            ids = saved.pop(0)
            assert len(ids) == min(batch, n - start)
            yield ids

    monkeypatch.setattr(strata_execution, "_draw_batches", replay)
    if order == 6 and not directed:

        def force(self, bits, rng):
            assert self.k == 6
            ids = saved.pop(0)
            assert ids.shape == (len(bits), 6) and (np.diff(ids, axis=1) > 0).all()
            bits.fill(0)
            np.bitwise_or.at(
                bits,
                (np.arange(len(bits))[:, None], ids // 8),
                (1 << (ids % 8)).astype(np.uint8),
            )

        monkeypatch.setattr(_Count, "force", force)
    ref = run(plan, **opts)
    if order == 6 and not directed:
        assert result["strata"][6].pop("packed_effects")
        assert not ref["strata"][6].pop("packed_effects")
    assert not saved
    # The single-device decoder also evaluates the exact zero-fault row.
    assert result.pop("sampling_records") == ref["total_shots"] - 1
    assert result.pop("decoder_records") == ref["total_shots"]
    assert result.pop("sampling_stream") == "torch-cuda-group-v1"
    for key in (
        "decoder_device",
        "sampling_device",
        "decoder_pipeline",
        "decoder_fallback_records",
    ):
        result.pop(key)
    assert result == ref


@pytest.mark.gpu
@pytest.mark.triton
def test_stable_device_groups_and_compaction():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    triton = pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators.triton_sampling import (
        _compact,
        _TritonSampler,
    )

    for values in ([2], [0, 0, 0], [2, 0, 2, 0], [1, 2, 0, 1, 2] * 53):
        kind = torch.tensor(values, device="cuda")
        for k, rows in enumerate(_TritonSampler._groups(kind)):
            assert rows.tolist() == [i for i, x in enumerate(values) if x == k]
    for order in (4, 5):
        for counts in ([0], [1], [128], [0, 128, 0, 37, 1], [128, 0, 1]):
            n = (len(counts) - 1) * 128 + max(counts[-1], 1)
            ids = torch.arange(n * order, device="cuda").view(n, order)
            ends = torch.tensor(counts, device="cuda").cumsum(0)
            result = torch.full_like(ids, -1)
            _compact[(triton.cdiv(n, 128),)](ids, ends, result, order, 128)
            expected = torch.cat(
                [ids[i * 128 : i * 128 + c] for i, c in enumerate(counts)]
            )
            assert torch.equal(result[: len(expected)], expected)
            assert (result[len(expected) :] == -1).all()


@pytest.mark.gpu
def test_sampling_table_lifetime(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from types import SimpleNamespace

    from flagquantum.qec._surgery.cache.byte_cache import _ByteCache

    store = _ByteCache(limit=1)
    monkeypatch.setattr(device_sampling, "_sampling_tables", store)
    monkeypatch.setattr(cache, "_sampling_tables", store)
    monkeypatch.delenv("FQ_SURGERY_CACHE_DIR", raising=False)
    edge = np.arange(4)
    four = SimpleNamespace(
        first=edge,
        ids=edge,
        steps=edge,
        after=np.zeros((4, 4), dtype=bool),
        acceptance=1.0,
        support=None,
        eight=None,
        blocks=[(edge, np.full(4, 0.25), 4, 1.0)],
    )
    effects = np.arange(8, dtype=np.uint8).reshape(4, 2)

    def make(key, device="cuda"):
        return _DeviceSampler(
            four, None, effects, torch.device(device), partition_key=key
        )

    first = make("a")
    first.records = 77
    explicit = make("a", str(first.device))
    assert first.tables is explicit.tables
    assert first.generator is not explicit.generator and explicit.records == 0
    assert store.info()["bytes"] == sum(t.nbytes for t in first.tables.tensors)
    if torch.cuda.device_count() > 1:
        other = make(
            "a", f"cuda:{1 - first.device.index if first.device.index in (0, 1) else 0}"
        )
        assert other.tables is not first.tables
        assert other.tables.effects.device == other.device
    assert make("b").tables is not first.tables
    assert store.info()["evictions"] >= 1
    version = cache.surgery_cache_info()["version"]
    cache.invalidate_surgery_cache(version=version)
    assert cache.surgery_cache_info()["sampling_tables"]["bytes"] == 0
    np.testing.assert_array_equal(first.tables.effects.cpu().numpy(), effects)
    store.budget = 1
    assert make("a").tables is not make("a").tables
    assert store.info()["entries"] == 0


@pytest.mark.gpu
@pytest.mark.triton
def test_cuda_batch_stream_across_devices(monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(7, 2)
    run = strata.estimate_surgery_stratified
    opts = dict(_options(), matching_backend="native", decoder_workers=2)
    draw = _DeviceSampler.draw
    saved = {}

    def capture(self, *args):
        ids = draw(self, *args)
        assert ids.device == self.device
        key = self.generator.initial_seed()
        assert key not in saved
        saved[key] = ids.cpu().numpy()
        return ids

    monkeypatch.setattr(_DeviceSampler, "draw", capture)
    rng = torch.cuda.get_rng_state_all()
    initial = torch.cuda.current_device()
    results = []
    reference = {}
    for devices, kernel, pipeline in [
        ((0,), "torch", False),
        ((1, 0), "triton", True),
        ((0, 1), "torch", False),
    ]:
        result = run(
            plan,
            **opts,
            decoder_device="cuda",
            sampling_device="cuda",
            decoder_devices=devices,
            sampling_kernel=kernel,
            decoder_pipeline=pipeline,
        )
        assert torch.cuda.current_device() == initial
        shards = result.pop("decoder_distribution")["shards"]
        assert [s["device"] for s in shards] == [f"cuda:{i}" for i in devices]
        assert all(s["sampling_records"] == s["records"] > 0 for s in shards)
        assert sum(s["batches"] for s in shards) == len(saved)
        assert result["sampling_records"] == result["decoder_records"] == 3074
        assert result["sampling_stream"] == "torch-cuda-batch-v1"
        assert result.pop("sampling_kernel", "torch") == kernel
        assert result.pop("decoder_pipeline") == pipeline
        results.append(result)
        if not reference:
            reference = saved.copy()
        assert saved.keys() == reference.keys()
        for k, ids in saved.items():
            np.testing.assert_array_equal(ids, reference[k])
        saved.clear()
    assert results[0] == results[1] == results[2]
    assert all(
        torch.equal(a, b)
        for a, b in zip(rng, torch.cuda.get_rng_state_all(), strict=True)
    )

    def replay(draw, n, batch, seed, key, *args):
        for i, start in enumerate(range(0, n, batch)):
            stream = np.random.SeedSequence(seed, spawn_key=(0, 3, len(key), *key, i))
            ids = reference.pop(int(stream.generate_state(1, dtype=np.uint64)[0]))
            assert len(ids) == min(batch, n - start)
            yield ids

    monkeypatch.setattr(strata_execution, "_draw_batches", replay)
    cpu = run(plan, **opts)
    assert not reference
    for k in (
        "decoder_device",
        "decoder_records",
        "decoder_fallback_records",
        "sampling_device",
        "sampling_stream",
        "sampling_records",
    ):
        results[0].pop(k)
    assert results[0] == cpu


def test_compact_path_cdf_preserves_right_boundaries():
    weights = np.array(
        [[0, 0, 0, 0, 0], [0, 1, 0, 3, 0], [1, 1, 1, 1, 1]], dtype=np.float64
    )
    dense = torch.from_numpy(device_sampling._cdf(weights))
    cdf, offsets, edges = map(torch.from_numpy, device_sampling._compact_cdf(weights))
    assert offsets.tolist() == [0, 0, 2, 7]
    assert edges.tolist() == [1, 3, 0, 1, 2, 3, 4]
    for i in (1, 2):
        u = torch.tensor(
            [0, 0.2, 0.25, 0.4, 0.8, np.nextafter(1.0, 0.0)], dtype=torch.float64
        )
        got = device_sampling._select_edge(
            cdf, offsets, edges, torch.full_like(u, i, dtype=torch.long), u, 3
        )
        assert torch.equal(got, torch.searchsorted(dense[i], u, right=True))


@pytest.mark.gpu
@pytest.mark.triton
def test_fused_effect_packing():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from types import SimpleNamespace

    from flagquantum.qec._surgery.accelerators.triton_sampling import _TritonSampler

    for width in (1, 91, 513):
        effects = (
            torch.arange(9 * width, device="cuda").to(torch.uint8).reshape(9, width)
        )
        sampler = SimpleNamespace(tables=SimpleNamespace(effects=effects))
        for order in (4, 5):
            ids = torch.arange(17 * order, device="cuda").view(order, 17).remainder(9).T
            assert torch.equal(
                _TritonSampler._pack_effects(sampler, ids),
                _DeviceSampler._pack_effects(sampler, ids),
            )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("accepted", [0, 120, 150, 600])
def test_grouped_rejection_preserves_rng_and_tail(accepted):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators.triton_sampling import _TritonSampler

    class Scripted(_TritonSampler):
        def __init__(self):
            self.device = torch.device("cuda")
            self.generator = torch.Generator(device=self.device).manual_seed(81)

        def _propose_round(self, n, order, ids, counts):
            # Force a nonempty partial tile, including a zero-acceptance case.
            ids[:n] = torch.randint(
                10000, (n, order), generator=self.generator, device=self.device
            )
            counts.zero_()
            if accepted:
                tail = n % 128
                counts[-1] = tail
                full, rest = divmod(accepted - tail, 128)
                counts[:full] = 128
                counts[full] = rest

    batched, serial = Scripted(), Scripted()
    n = 517
    result = batched._rejection_step(n, n, 4, 0.055)
    # At 150 accepted per round the fourth draw must shrink. At 600,
    # even the first draw suffices. Both require rewinding the generator.
    rounds = 4 if accepted <= 120 else 1
    expected = torch.cat([serial._candidates(4 * n, 4) for _ in range(rounds)])
    assert torch.equal(result, expected)
    assert torch.equal(batched.generator.get_state(), serial.generator.get_state())


@pytest.mark.parametrize("order", [6, 7])
def test_suffix_matches_host_inverse_cdf(order: int) -> None:
    from flagquantum.qec._surgery.sampling.paths import _Count

    p = np.array(
        [0, 0.2, 0.001, 0, 0.9, 0.1, 0.3, 0, 0.4, 0.05, 0.8, 0.2, 0.01, 0, 0, 0]
    )
    law = _Count(p, order)
    suffix = torch.from_numpy(-np.stack(law.suffix[:0:-1]))
    rng = np.random.default_rng(197)
    uniforms = rng.random((order, 1024))
    uniforms[:, 0] = 0
    uniforms[:, 1] = np.nextafter(1.0, 0.0)
    ids = device_sampling._count_ids(suffix, torch.from_numpy(uniforms)).numpy()

    class Replay:
        def __init__(self):
            self.rows = iter(uniforms)

        def random(self, n):
            return next(self.rows)

    bits = np.zeros((1024, 2), dtype=np.uint8)
    law.force(bits, Replay())
    expected = np.nonzero(np.unpackbits(bits, axis=1, bitorder="little"))[1].reshape(
        -1, order
    )
    np.testing.assert_array_equal(ids, expected)
    assert (p[ids] > 0).all() and (np.diff(ids, axis=1) > 0).all()


def test_six_partition_matches_enumeration():
    """Exhaust all subsets with synthetic known four- and five-edge classes."""
    from itertools import combinations
    from types import SimpleNamespace

    weights = np.arange(1, 12, dtype=float)
    weights /= weights.sum()
    visible = range(7)
    path4 = (0, 1, 2, 3)
    tie4 = (1, 2, 3, 4)
    path5 = (0, 1, 2, 3, 4)

    def weight(ids):
        return np.prod(weights[list(ids)])

    four = np.zeros(4)
    for subset in combinations(range(len(weights)), 4):
        k = (
            2
            if subset[-1] >= 7
            else 0 if subset == path4 else 3 if subset == tie4 else 1
        )
        four[k] += weight(subset)
    five = SimpleNamespace(
        visible_p=weights[:7],
        hidden_p=weights[7:],
        four=SimpleNamespace(shares=four / four.sum()),
        path=weight(path5),
        mix=[sum(weight(ids) for ids in combinations(visible, 5) if ids != path5)],
    )
    law = strata._Six(five)
    masses = np.zeros(3)
    mix = np.zeros(4)
    for subset in combinations(range(len(weights)), 6):
        projected = tuple(i for i in subset if i < 7)
        mass = weight(subset)
        if len(projected) < 4:
            masses[2] += mass
        elif projected in (path4, path5):
            masses[0] += mass
        else:
            masses[1] += mass
            mix[3 if projected == tie4 else 6 - len(projected)] += mass
    np.testing.assert_allclose(law.shares, masses / masses.sum(), rtol=1e-13)
    np.testing.assert_allclose(law.mix, mix, rtol=1e-13)


@pytest.mark.parametrize("refine", [True, "pair"])
def test_anchor_tensor_ownership(monkeypatch, refine):
    from flagquantum.qec._surgery.cache import preparation
    from flagquantum.qec._surgery.cache.byte_cache import _ByteCache
    from tests.qec.test_surgery_checkpoint import _plan

    laws = []
    build = strata._build_five

    def capture(*args):
        law = build(*args)
        laws.append(law)
        return law

    monkeypatch.setattr(preparation, "_preparations", _ByteCache())
    monkeypatch.setattr(strata, "_build_five", capture)
    strata.estimate_surgery_stratified(_plan(7, 2), **_options(), refine_four=refine)
    five = laws[0]
    four = five.four
    assert four.support.paired == (refine == "pair")
    effects = np.zeros((len(four.ids), 1), dtype=np.uint8)
    sampler = _DeviceSampler(four, five, effects, torch.device("cpu"))
    sampler.generator.manual_seed(42)
    edges = sampler._anchor_edges(32768).numpy()
    assert len(edges) / 32768 == pytest.approx(four.acceptance, abs=0.012)
    assert four.support.contains(edges).all()
    assert not five.eight.contains(edges).any()
    assert (np.diff(four.support.rank[edges], axis=1) > 0).all()
    path = np.take_along_axis(edges, np.argsort(four.steps[edges], axis=1), axis=1)
    assert not four.after[path[:, :-1], path[:, 1:]].all(axis=1).any()
    # A retained eight-edge word must resolve to its original projection.
    eight = five.eight
    word = four.ids[eight.draw(1, np.random.default_rng(2026))]
    eight.residual = word.astype(np.uint16)
    eight.cdf = np.array([0.125])
    restricted = _DeviceSampler(four, five, effects, torch.device("cpu"))
    actual = four.ids[restricted.draw(257, 4, 3).numpy()]
    assert (actual == word).all()


@pytest.mark.gpu
@pytest.mark.triton
def test_proof_sampling_table_reuse(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from tests.qec.test_surgery_checkpoint import _plan

    monkeypatch.delenv("FQ_SURGERY_CACHE_DIR", raising=False)
    version = cache.surgery_cache_info()["version"]
    cache.invalidate_surgery_cache(version=version)
    plan = _plan(7, 2)
    opts = dict(
        _options(),
        matching_backend="native",
        decoder_device="cuda",
        sampling_device="cuda",
        refine_four="pair",
        decoder_pipeline=True,
    )
    run = strata.estimate_surgery_stratified
    plain = run(plan, **opts)
    improved = run(plan, **opts, bound_eight=True)
    assert improved["bound_eight"]
    before = cache.surgery_cache_info()["proof_sampling_tables"]
    assert before["entries"] == 1 and 0 < before["bytes"] <= before["budget"]
    with torch.cuda.stream(torch.cuda.Stream()):
        fused = run(plan, **opts, bound_eight=True, sampling_kernel="triton")
    assert fused.pop("sampling_kernel") == "triton" and fused == improved
    assert run(plan, **opts) == plain
    after = cache.surgery_cache_info()["proof_sampling_tables"]
    assert after["hits"] == before["hits"] + 1 and after["bytes"] == before["bytes"]
    assert after["misses"] == before["misses"]
    cache.invalidate_surgery_cache(version=version)
    assert cache.surgery_cache_info()["proof_sampling_tables"]["bytes"] == 0
