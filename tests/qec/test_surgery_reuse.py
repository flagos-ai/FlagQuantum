"""Bounded reuse of VM compilation across independent executions."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
)
from flagquantum.qec._surgery.decoding.probe import _Probe, _Program, _ProgramCache
from flagquantum.qec._surgery.execution import continuous

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def test_lru_weight_and_failed_build() -> None:
    p = _Program.gate("storage", 3, 0.001)
    size = len(p.graph.edges) + p.graph.num_detectors + len(p.rounds)
    cache = _ProgramCache(limit=2, budget=2 * size)
    for name in "abac":
        cache.get((name,), lambda: p)
    assert list(cache.entries) == [("a",), ("c",)]
    assert cache.retained == 2 * size
    small = _ProgramCache(budget=size - 1)
    assert small.get(("a",), lambda: p) is p
    assert not small.entries

    def fail() -> _Program:
        raise ValueError("compile failed")

    with pytest.raises(ValueError, match="compile failed"):
        cache.get(("b",), fail)
    assert not cache.pending and ("b",) not in cache.entries
    assert cache.get(("b",), lambda: p) is p


def test_concurrent_compilation() -> None:
    cache = _ProgramCache()
    ready = Barrier(4)
    builds = []

    def compile_one() -> _Program:
        builds.append(1)
        return _Program.gate("inject", 3, 0.001)

    def fetch(_: int) -> _Program:
        ready.wait(timeout=15)
        return cache.get(("inject",), compile_one)

    with ThreadPoolExecutor(4) as workers:
        programs = list(workers.map(fetch, range(4)))
    assert len(builds) == 1
    assert all(p is programs[0] for p in programs)


@pytest.mark.parametrize("backend", ["native", "fused"])
def test_matcher_checkout_and_correction_isolation(backend: str) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    if backend == "fused":
        pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")

    def build() -> _Program:
        p = _Program.gate("inject", 3, 0.003)
        p.backend = backend
        return p

    p = _ProgramCache().get(("lane", backend), build)
    probes = [_Probe(p, 32, 42, 9, 3, Counter()) for _ in range(3)]
    handles = [s.decoder.cache.local.native for s in probes]
    assert len(set(map(id, handles))) == len(probes)
    assert p.idle is not None and not p.idle
    for probe in probes:
        probe.advance(len(p.rounds), {})
        expected = probe.finish()
    assert len(p.idle) == 2
    first = probes[0].decoder.component_stats()
    assert first["component_solves"] > 0

    def replay() -> None:
        s = _Probe(p, 32, 42, 9, 3, Counter())
        assert s.decoder.cache.local.native is handles[-1]
        assert s.decoder.cache.local.builds == 0
        s.advance(len(p.rounds), {})
        np.testing.assert_array_equal(s.finish(), expected)
        assert s.decoder.component_stats() == first
        assert s.decoder.cache.local.builds == 0

    with ThreadPoolExecutor(1) as pool:
        pool.submit(replay).result()


def test_independent_jobs_and_noise_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    cache = _ProgramCache()
    monkeypatch.setattr(continuous, "_programs", cache)
    circuit = fq.Circuit(1).h(0)
    plan = compile_surgery_execution(
        circuit,
        optimize_surgery_resources(
            circuit,
            distances=(3,),
            parallelism=(1,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )

    def run(noise: float, seed: int, backend: str = "native") -> dict:
        return run_surgery_vm(
            plan,
            mode="hybrid",
            noise=noise,
            shots=32,
            seed=seed,
            workers=1,
            matching_backend=backend,
            trace=True,
        )

    original = run(0.001, 1)
    assert cache.entries
    initial = [p for p, _ in cache.entries.values()]
    run(0.001, 2)
    assert [p for p, _ in cache.entries.values()] == initial
    assert run(0.001, 1) == original
    run(0.0, 1)
    assert len(cache.entries) == 2 * len(initial)
    run(0.001, 1, "pymatching")
    assert len(cache.entries) == 3 * len(initial)
