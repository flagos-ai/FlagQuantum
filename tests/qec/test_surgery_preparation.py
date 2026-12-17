"""Directed preparation reuse, configuration boundaries and live state isolation."""

import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.experimental import qec
from flagquantum.qec._surgery.cache import preparation
from flagquantum.qec._surgery.cache.preparation import _preparations, _storage
from flagquantum.qec._surgery.estimation import strata

pytestmark = pytest.mark.unit

# Patch model construction where the lane replay looks it up.
_lane_module = sys.modules[strata._Layout.__module__]


def _plan():
    from tests.qec.test_surgery_checkpoint import _plan as make

    return make(distance=7, gates=2)


def _run(plan, **kw):
    opts = dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 32, 32, 64, 257, 513),
        direct_five=True,
        batch_shots=63,
    )
    return qec.estimate_surgery_stratified(plan, **(opts | kw))


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.delenv("FQ_SURGERY_CACHE_DIR", raising=False)
    _preparations.clear()
    yield
    _preparations.clear()


def test_reports_and_seeds(monkeypatch):
    plan = _plan()
    first = _run(plan, seed=1)
    original = deepcopy(first)
    first["triple_certificate"]["lanes"][0]["windows"].clear()
    first["strata"][4]["cost_margins"].append(-1)
    before = qec.surgery_cache_info()["preparations"]
    assert before["entries"] == 4 and 0 < before["bytes"] <= before["budget"]

    def fail(*args):
        pytest.fail("recomputed static data")

    with monkeypatch.context() as patch:
        patch.setattr(_lane_module, "_model", fail)
        patch.setattr(_lane_module, "_probabilities", fail)
        for name in (
            "_masses",
            "_certify",
            "_effects",
            "_build_four",
            "_build_five",
        ):
            patch.setattr(strata, name, fail)
        assert _run(plan, seed=1) == original
        changed = _run(plan, seed=2, sampling_workers=2, batch_shots=41, expected="1")
    assert _preparations.info()["hits"] == before["hits"] + 8
    _preparations.clear()
    assert (
        _run(plan, seed=2, sampling_workers=2, batch_shots=41, expected="1") == changed
    )


def test_boundaries_and_public_invalidation():
    plan = _plan()
    ref = _run(plan)
    start = _preparations.info()["misses"]
    _run(plan, direct_five=False, bound_four=True, shots_by_order=(1, 32, 32, 64, 257))
    assert _preparations.info()["misses"] == start + 2
    for options in (dict(noise=2e-6), dict(window=6), dict(commit=2)):
        before = _preparations.info()["misses"]
        altered = _run(plan, **options)
        assert _preparations.info()["misses"] > before
        assert altered != ref
    version = qec.surgery_cache_info()["version"]
    qec.invalidate_surgery_cache(version="another")
    assert _preparations.info()["entries"] > 0
    qec.invalidate_surgery_cache(version=version)
    assert _preparations.info()["bytes"] == 0
    assert _run(plan) == ref


def test_concurrent_estimates():
    plan = _plan()
    references = [_run(plan, seed=i) for i in range(4)]
    _preparations.clear()
    start = _preparations.info()["misses"]
    gate = Barrier(4, timeout=10)

    def estimate(i):
        gate.wait()
        return _run(plan, seed=i)

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(estimate, range(4))) == references
    info = _preparations.info()
    assert info["misses"] == start + 4 and info["pending"] == 0


def test_storage_and_oversize(monkeypatch):
    array = np.zeros(32768, dtype=np.uint8)
    view = array[::3]
    assert array.nbytes <= _storage((array, view, view)) < 2 * array.nbytes
    monkeypatch.setattr(_preparations, "budget", 128)
    for _ in range(2):
        assert preparation._prepare(("large",), lambda: view) is view
    assert _preparations.info()["entries"] == 0


def test_failed_partition_can_retry(monkeypatch):
    plan = _plan()

    def fail(*args):
        raise RuntimeError("bad preparation")

    with monkeypatch.context() as patch:
        patch.setattr(strata, "_build_four", fail)
        with pytest.raises(RuntimeError, match="bad preparation"):
            _run(plan)
    assert _preparations.info()["pending"] == 0
    assert _run(plan)["directed_five"]


def test_changed_program_and_cutoff(monkeypatch):
    from tests.qec.test_surgery_checkpoint import _plan as make

    plan = _plan()
    _run(plan)
    model = _lane_module._model
    masses = strata._masses
    calls = []

    def record_model(program):
        calls.append("model")
        return model(program)

    def record_masses(p, stop):
        calls.append(stop)
        return masses(p, stop)

    monkeypatch.setattr(_lane_module, "_model", record_model)
    monkeypatch.setattr(strata, "_masses", record_masses)
    short = dict(
        direct_five=False, bound_four=True, shots_by_order=(1, 32, 32, 64, 257)
    )
    _run(plan, **short)
    assert calls == [4]
    other = make(distance=7, gates=4)
    changed = _run(other, **short)
    assert calls == [4, "model", 4]
    _preparations.clear()
    assert _run(other, **short) == changed


def test_lane_copies_are_private(monkeypatch):
    plan = _plan()
    reference = _run(plan)
    prepare = strata._Layout.prepare_models

    def corrupt(layout, reuse_lane):
        values = prepare(layout, reuse_lane)
        values.fill(0)
        layout.models[0][1].clear()
        raise RuntimeError("discard this call")

    with monkeypatch.context() as patch:
        patch.setattr(strata._Layout, "prepare_models", corrupt)
        with pytest.raises(RuntimeError, match="discard this call"):
            _run(plan)
    assert _run(plan) == reference


def test_proof_reuses_partition_without_mutating_base_laws(monkeypatch):
    plan = _plan()
    opts = dict(
        refine_four="pair",
        direct_six=True,
        shots_by_order=(1, 32, 32, 64, 257, 513, 257),
    )
    plain = _run(plan, **opts)

    def forbidden(*args, **kwargs):
        pytest.fail("rebuilt the shared partition")

    with monkeypatch.context() as patch:
        for name in ("_effects", "_build_four", "_build_five"):
            patch.setattr(strata, name, forbidden)
        improved = _run(plan, **opts, bound_eight=True)
        assert improved["bound_eight"] and improved["directed_six"]
        for k in (4, 5, 6):
            assert (
                improved["strata"][k]["subgroups"][2]["share"]
                > plain["strata"][k]["subgroups"][2]["share"]
            )
        assert plain == _run(plan, **opts)
        assert improved == _run(plan, **opts, bound_eight=True)
    _preparations.clear()
    assert improved == _run(plan, **opts, bound_eight=True)
    assert plain == _run(plan, **opts)
