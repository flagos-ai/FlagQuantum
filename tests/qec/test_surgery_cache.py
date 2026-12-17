"""Committed-window reuse and parallel native decoder conformance."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from examples.qec.surgery_throughput import _inputs
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
)
from flagquantum.qec._surgery.decoding.probe import _Program
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _run(cache, rows, backend="pymatching", commit=3, capacity=None):
    s = _Stream(
        cache.graph, len(rows[0]), 9, commit, capacity, cache=cache, backend=backend
    )
    for row in rows:
        s.push(row)
    return s.finish()


def test_reuse_capacity_and_graph_identity():
    p = _Program.gate("inject", 3, 0.001)
    rows = _inputs(p, 64, 951)
    cold = _WindowCache(p.graph, edge_budget=0)
    expected = _run(cold, rows)
    assert not cold.local.windows
    np.testing.assert_array_equal(expected, _run(p.cache, rows))
    builds = p.cache.local.builds
    assert builds > 1
    np.testing.assert_array_equal(
        expected[:1],
        _run(p.cache, [r[:1] for r in rows], capacity=p.graph.num_detectors),
    )
    assert p.cache.local.hits == builds == p.cache.local.builds
    np.testing.assert_array_equal(
        _run(cold, rows, commit=1), _run(p.cache, rows, commit=1)
    )
    assert p.cache.local.builds > builds
    tiny = _WindowCache(p.graph, edge_budget=1)
    np.testing.assert_array_equal(expected, _run(tiny, rows))
    assert tiny.local.edges <= 1
    with pytest.raises(ValueError, match="another graph"):
        _Stream(_Program.gate("inject", 3, 0.003).graph, 1, 9, 3, cache=p.cache)


@pytest.mark.parametrize("backend", ["native", "pymatching"])
def test_thread_local_solvers(backend):
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    p = _Program.gate("inject", 3, 0.003)
    rows = _inputs(p, 512, 23)
    reference = _run(_WindowCache(p.graph, edge_budget=0), rows)
    barrier = Barrier(4, timeout=20)

    def task(i):
        barrier.wait()
        for j in range(4):
            k = 128 * ((i + j) % 4)
            actual = _run(p.cache, [r[k : k + 128] for r in rows], backend)
            np.testing.assert_array_equal(actual, reference[k : k + 128])
        return p.cache.local.builds, p.cache.local.hits

    with ThreadPoolExecutor(max_workers=4) as pool:
        for builds, hits in pool.map(task, range(4)):
            assert builds and hits == 3 * builds
    assert p.cache.local.builds == 0


def test_native_wide_carry_labels():
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    p = _Program.gate("inject", 5, 0.001)
    rows = _inputs(p, 1024, 123)
    np.testing.assert_array_equal(_run(p.cache, rows, "native"), _run(p.cache, rows))


def test_same_native_capsule_and_error_recovery():
    ext = pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    solver = ext.create(2, 1, ((0, 1, 1.0, (0,)),))
    with pytest.raises(ValueError, match="perfect matching"):
        ext.decode_batch(solver, bytes([1, 0]))
    bits = bytes([1, 1, 0, 0]) * 1024
    with ThreadPoolExecutor(max_workers=4) as pool:
        for out in pool.map(lambda _: ext.decode_batch(solver, bits), range(20)):
            assert out == bytes([1, 0]) * 1024


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("backend", ["native", "fused"])
def test_native_hybrid_parity(elastic, backend):
    if backend == "fused":
        pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    c = fq.Circuit(2).h(0).cx(0, 1).t(0).tdg(1).cx(0, 1).h(0)
    p = compile_surgery_execution(
        c,
        optimize_surgery_resources(
            c,
            distances=(3,),
            parallelism=(2,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )
    options = dict(
        mode="hybrid",
        noise=0.001,
        shots=128,
        seed=51,
        workers=2,
        elastic=elastic,
        factory_noise=0,
        trace=True,
    )
    reference = run_surgery_vm(p, **options)
    actual = run_surgery_vm(p, matching_backend=backend, **options)
    assert actual.pop("matching_backend") == backend
    assert actual == reference
    with pytest.raises(ValueError, match="hybrid"):
        run_surgery_vm(p, matching_backend=backend)


@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_boolean_detector_blocks(backend):
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    p = _Program.gate("inject", 5, 0.003)
    rows = _inputs(p, 128, 903)
    expected = _run(p.cache, rows)
    boolean = [r.astype(bool) for r in rows]
    np.testing.assert_array_equal(_run(p.cache, boolean, backend), expected)
    for original, row in zip(rows, boolean, strict=True):
        np.testing.assert_array_equal(original, row)
