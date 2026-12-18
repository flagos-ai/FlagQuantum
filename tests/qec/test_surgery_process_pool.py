"""Persistent CUDA rank lifecycle, batch ownership and report parity."""

import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")

import torch

from flagquantum.experimental import qec
from flagquantum.qec._surgery.accelerators import process_pool
from flagquantum.qec._surgery.accelerators.multi_device import (
    _DeviceGroup,
    _process_rank,
    _Rank,
    _Worker,
)

pytestmark = pytest.mark.unit


def _request(pool, seed=1):
    return pool.estimate(
        {},
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 1, 1, 1, 5),
        seed=seed,
        adaptive=seed == 7,
    )


def _fake_worker(pipe, device, index, width, counter):
    pipe.send(("ready", os.getpid()))
    while (job := pipe.recv()) is not None:
        seed = job["seed"]
        if seed == 2 and index == 1:
            pipe.send(("error", "synthetic failure"))
            return
        if seed == 3:
            os._exit(7)
        if seed == 4:
            time.sleep(20)
            return
        key = (4, index if seed == 5 else 1)
        pipe.send(("reduce", (key, 5, index)))
        hits = pipe.recv()
        rows = 3 - index
        shard = dict(
            device=f"cuda:{device}",
            records=rows,
            sampling_records=rows,
            batches=1,
            fallback_records=index,
        )
        report = dict(
            total_shots=6,
            hits=hits,
            decoder_distribution=dict(shards=[shard]),
            sampling_records=rows,
            decoder_records=rows,
            decoder_fallback_records=index,
        )
        if job["decoder_workers"] > 1:
            report["decoder_workers"] = job["decoder_workers"]
        if seed == 6:
            report["hits"] = index
        pipe.send(("done", report))


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(process_pool, "_worker", _fake_worker)


@pytest.mark.distributed_cpu
def test_pool_lifecycle(fake):
    before = {p.pid for p in mp.active_children()}
    pool = qec.SurgeryProcessPool((1, 0), decoder_workers=3)
    with pytest.raises(RuntimeError, match="open"):
        _request(pool)
    with pool:
        pids = [p.pid for p in pool._children]
        assert len(set(pids)) == 2
        with pytest.raises(ValueError, match="shots_by_order"):
            pool.estimate({}, expected="0", noise=0, shots_by_order=(1,))
        with ThreadPoolExecutor(2) as callers:
            a, b = callers.map(_request, [pool, pool])
        assert a == b and a["hits"] == 1 and a["sampling_records"] == 5
        assert a["decoder_fallback_records"] == 1 and a["decoder_workers"] == 3
        d = a["decoder_distribution"]
        assert d["world_size"] == d["local_world_size"] == 2 and d["node_count"] == 1
        assert d["workers_per_rank"] == [2, 1]
        assert d["distribution_semantics"] == "data_parallel_replicated"
        assert not d["scalability_claim_allowed"] and d["blockers"]
        assert [s["device"] for s in d["shards"]] == ["cuda:1", "cuda:0"]
        assert [p.pid for p in pool._children] == pids
    pool.close()
    assert not set(pids) & {p.pid for p in mp.active_children()} - before
    with pytest.raises(RuntimeError, match="reopened"):
        pool.__enter__()


@pytest.mark.distributed_cpu
@pytest.mark.parametrize(
    "seed,match",
    [
        (2, "synthetic failure"),
        (3, "exited"),
        (4, "timed out"),
        (5, "subgroup mismatch"),
        (6, "reports disagree"),
        (7, "incomplete adaptive batch coverage"),
    ],
)
def test_abort(fake, seed, match):
    with qec.SurgeryProcessPool((0, 1)) as pool:
        pids = [p.pid for p in pool._children]
        if seed == 4:
            pool._timeout = 0.2
        with pytest.raises((RuntimeError, TimeoutError), match=match):
            _request(pool, seed)
        assert not set(pids) & {p.pid for p in mp.active_children()}
        with pytest.raises(RuntimeError, match="open"):
            _request(pool)


def test_options(fake):
    for value in (0, -1, False, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="timeout"):
            qec.SurgeryProcessPool((0,), timeout=value)
    for workers in (1, True, 21):
        with pytest.raises(ValueError, match="decoder_workers"):
            qec.SurgeryProcessPool((0, 1), decoder_workers=workers)
    with pytest.raises(ValueError, match="decoder_devices"):
        qec.SurgeryProcessPool((0, 0))


@pytest.mark.distributed_cpu
def test_rank_ranges(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    seen = []
    reductions = []
    for rank in range(4):

        def record(size, seed, key, index, owner=rank):
            seen.append((owner, key, index, size))
            return size

        def reduce(key, shots, hits, owner=rank):
            reductions.append((owner, key, hits))
            return shots

        token = _process_rank.set(_Rank(rank, 4, reduce))
        try:
            with ThreadPoolExecutor(1) as lane, ThreadPoolExecutor(1) as retries:
                matcher = SimpleNamespace(
                    device=rank, submit_count=lambda data, *a, **kw: lambda: data
                )
                group = _DeviceGroup([_Worker(matcher, lane)], retries, 1, True)
                samplers = {rank: SimpleNamespace(draw_batch=record)}
                tasks = [
                    group.submit_device(samplers, n, 3, 11, key, 0)
                    for key, n in [((4, 1), 5), ((4, 3), 1), ((5, 1), 13)]
                ]
                assert [task() for task in tasks] == [5, 1, 13]
        finally:
            _process_rank.reset(token)
    assert len(reductions) == 12 and sum(hit == 0 for _, _, hit in reductions) == 5
    assert sorted(seen) == sorted(
        [
            (0, (4, 1), 0, 3),
            (1, (4, 1), 1, 2),
            (2, (4, 3), 0, 1),
            (3, (5, 1), 0, 3),
            (0, (5, 1), 1, 3),
            (1, (5, 1), 2, 3),
            (2, (5, 1), 3, 3),
            (3, (5, 1), 4, 1),
        ]
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.distributed_accel
def test_real_pool():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from tests.qec.test_surgery_checkpoint import _plan

    devices = (1, 0)
    with qec.SurgeryProcessPool(devices, decoder_workers=3) as pool:
        pids = [p.pid for p in pool._children]
        for seed, kernel, budgets in [
            (19, "torch", (1, 32, 32, 64, 127)),
            (20, "triton", (1, 32, 32, 64, 257, 513)),
            (31, "triton", (1, 32, 32, 64, 127, 129)),
            (32, "triton", (1, 32, 32, 64, 129, 257, 513)),
        ]:
            plan = _plan(distance=7, gates=2)
            opts = dict(
                expected="1",
                noise=1e-6,
                seed=seed,
                batch_shots=128,
                sampling_kernel=kernel,
                shots_by_order=budgets,
            )
            ref = qec.estimate_surgery_stratified(
                plan,
                **opts,
                direct_four=True,
                direct_five=len(budgets) >= 6,
                matching_backend="native",
                decoder_device="cuda",
                decoder_devices=devices,
                decoder_workers=3,
                decoder_pipeline=True,
                sampling_device="cuda",
            )
            report = pool.estimate(plan, **opts)
            actual = report.pop("decoder_distribution")
            assert actual["shards"] == ref.pop("decoder_distribution")["shards"]
            assert report == ref
            assert [p.pid for p in pool._children] == pids
        for policy in (
            dict(adaptive=True),
            dict(target_width=1.0),
            dict(target_width=1e-30),
        ):
            opts.update(shots_by_order=(1, 32, 32, 64, 1025, 2049), expected="0")
            ref = qec.estimate_surgery_stratified(
                plan,
                **opts,
                **policy,
                direct_five=True,
                matching_backend="native",
                decoder_device="cuda",
                decoder_devices=devices,
                decoder_workers=3,
                decoder_pipeline=True,
                sampling_device="cuda",
            )
            report = pool.estimate(plan, **opts, **policy)
            dist = report.pop("decoder_distribution")
            assert "on demand" in dist["rank_ownership"]
            ref.pop("decoder_distribution")
            assert report == ref
            if "adaptive" in policy:
                assert report["pilot_shots"] > 0
            elif policy["target_width"] == 1:
                assert report["target_met"] and report["total_shots"] < 3075
            else:
                assert report["stop_reason"] == "budget_exhausted"
                assert report["total_shots"] == 3075
        sixth = dict(opts, shots_by_order=(1, 32, 32, 64, 1025, 1024, 1025))
        for policy in (
            {},
            {"adaptive": True},
            {"target_width": 1e-19},
            {
                "target_width": 1e-19,
                "refine_four": "pair",
                "bound_eight": True,
                "tilted": True,
            },
        ):
            report6 = pool.estimate(plan, **sixth, direct_six=True, **policy)
            ref6 = qec.estimate_surgery_stratified(
                plan,
                **sixth,
                **policy,
                direct_six=True,
                matching_backend="native",
                decoder_device="cuda",
                decoder_devices=devices,
                decoder_workers=3,
                decoder_pipeline=True,
                sampling_device="cuda",
            )
            for row in (report6, ref6):
                row.pop("decoder_distribution")
                assert (
                    row["directed_six"]
                    and row["strata"][6]["subgroups"][1]["shots"] > 0
                )
            assert report6 == ref6
            if policy.get("bound_eight"):
                assert report6["paired_four"] and report6["bound_eight"]
                assert report6["interval_method"] == "tilted_odds_cs"
        explicit = pool.estimate(plan, **sixth, target_width=1e-19)
        assert explicit["strata"][6]["packed_effects"]
        assert explicit["tail_mass"] < 1e-19 < report["tail_mass"]
        for width in (explicit["tail_mass"], 1e-22):
            with pytest.raises(ValueError, match="order-six tail_mass"):
                pool.estimate(plan, **opts, target_width=width, auto_extend=True)
        explicit.pop("decoder_distribution")
        explicit.pop("shots_by_order")
        for budget in ((1, 32, 32, 64, 3074), opts["shots_by_order"]):
            promoted = pool.estimate(
                plan,
                **dict(opts, shots_by_order=budget),
                target_width=1e-19,
                auto_extend=True,
            )
            assert promoted.pop("cutoff")["final"] == 6
            promoted.pop("decoder_distribution")
            promoted.pop("shots_by_order")
            assert promoted == explicit
        manual = pool.estimate(plan, **opts, target_width=6e-18)
        fourth = dict(opts, shots_by_order=(1, 32, 32, 64, 3074))
        extended = pool.estimate(plan, **fourth, target_width=6e-18, auto_extend=True)
        cutoff = extended.pop("cutoff")
        assert cutoff["initial"] == 4 and cutoff["final"] == 5
        assert cutoff["sampled_budget"] == 3074
        assert cutoff["initial_tail"] > 6e-18 > extended["tail_mass"]
        for row in (manual, extended):
            row.pop("decoder_distribution")
            row.pop("shots_by_order")
        assert extended == manual
        unchanged = pool.estimate(plan, **fourth, target_width=1.0, auto_extend=True)
        assert unchanged["cutoff"]["final"] == 4 and unchanged["target_met"]
        assert [p.pid for p in pool._children] == pids
        with pytest.raises(RuntimeError, match="requires certified directed orders"):
            pool.estimate(_plan(distance=7, gates=4), **opts)
        assert not pool._children


@pytest.mark.distributed_cpu
def test_dynamic_ranges(monkeypatch):
    """A fast rank can consume the tail before a slow rank asks for work."""
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    seen = []
    claims = iter([0, 2, 3, 1, 3, 3])
    counts = []

    def claim(count):
        assert count == 3
        return next(claims)

    def reduce(key, shots, hits):
        assert key == (5, 2, 3, 1) and shots == 7
        counts.append(hits)
        return 7

    for rank in range(3):

        def draw(size, seed, key, index, owner=rank):
            seen.append((owner, index, size))
            return size

        token = _process_rank.set(_Rank(rank, 3, reduce, claim))
        try:
            with ThreadPoolExecutor(1) as lane, ThreadPoolExecutor(1) as retries:
                matcher = SimpleNamespace(
                    device=rank, submit_count=lambda data, *a, **kw: lambda: data
                )
                group = _DeviceGroup([_Worker(matcher, lane)], retries, 1, True)
                samplers = {rank: SimpleNamespace(draw_batch=draw)}
                assert group.submit_device(samplers, 7, 3, 11, (5, 2, 3, 1), 0)() == 7
                assert group.lanes[0].batches == 2 - rank
        finally:
            _process_rank.reset(token)
    assert seen == [(0, 0, 3), (0, 2, 1), (1, 1, 3)]
    assert counts == [4, 3, 0]


@pytest.mark.parametrize(
    "budget",
    [(1, 32, 32, 64, 512), (1, 32, 32, 64, 256, 256), (1, 32, 32, 64, 256, 128, 128)],
)
def test_tail_rejected_before_certificate_or_sampling(monkeypatch, budget):
    from flagquantum.qec._surgery.estimation import strata
    from tests.qec.test_surgery_checkpoint import _plan

    def forbidden(*args, **kwargs):
        pytest.fail(
            "unreachable tail should be detected before certification or replay"
        )

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(strata, "_certify", forbidden)
    monkeypatch.setattr(strata._Layout, "_replay_flips", forbidden)
    with pytest.raises(ValueError, match="order-six tail_mass=.*target_width=1e-22"):
        qec.estimate_surgery_stratified(
            _plan(7, 2),
            expected="0",
            noise=1e-6,
            shots_by_order=budget,
            target_width=1e-22,
            auto_extend=True,
            direct_four=True,
            matching_backend="native",
            decoder_device="cuda",
            decoder_devices=(0,),
            sampling_device="cuda",
        )
