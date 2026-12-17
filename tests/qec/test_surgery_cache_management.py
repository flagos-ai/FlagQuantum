"""Exercise the public surgery cache controls across compilation paths."""

import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.decoding import probe
from flagquantum.qec._surgery.execution import continuous

pytestmark = pytest.mark.unit
stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")
_ENV = "FQ_SURGERY_CACHE_DIR"


def _plan(width: int = 2) -> dict:
    circuit = fq.Circuit(2).h(0).cx(0, 1).t(0).tdg(1)
    return qec.compile_surgery_execution(
        circuit,
        qec.optimize_surgery_resources(
            circuit,
            distances=(3,),
            parallelism=(width,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )


@pytest.mark.parametrize(
    ("mode", "backend", "width"),
    [
        ("statevector", "pymatching", 2),
        ("continuous", "pymatching", 1),
        ("continuous", "pymatching", 2),
        ("parallel", "pymatching", 2),
        ("hybrid", "pymatching", 2),
        ("hybrid", "native", 2),
        ("hybrid", "fused", 2),
    ],
)
def test_precompile(
    mode: str, backend: str, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if backend != "pymatching":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    if backend == "fused":
        pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")
    monkeypatch.delenv(_ENV, raising=False)
    plan = _plan(width)
    options = dict(mode=mode, matching_backend=backend, noise=0.001)
    version = qec.surgery_cache_info()["version"]
    qec.invalidate_surgery_cache(version=version)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected VM sampling or recompilation")

    with monkeypatch.context() as guard:
        guard.setattr(probe._Probe, "__init__", forbidden)
        report = qec.precompile_surgery(plan, **options)
    assert report["requests"] > 0
    if backend != "pymatching":
        assert report["window_builds"] > 0
        assert qec.precompile_surgery(plan, **options)["window_hits"] > 0
    before = qec.surgery_cache_info()["memory"]
    monkeypatch.setattr(continuous, "_window", forbidden)
    monkeypatch.setattr(probe, "_channel", forbidden)
    qec.run_surgery_vm(plan, shots=32, seed=12, **options)
    after = qec.surgery_cache_info()["memory"]
    assert after["hits"] > before["hits"]
    assert after["misses"] == before["misses"]
    assert 0 < after["units"] <= after["budget"]
    assert 0 < after["entries"] <= after["limit"]
    assert not after["pending"]


def test_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    sentinel = tmp_path / "keep"
    sentinel.write_text("untouched")
    plan = _plan()
    before = qec.surgery_cache_info()
    version = before["version"]
    qec.precompile_surgery(plan)
    first = qec.surgery_cache_info()
    json.dumps(first)
    for layer in ("graphs", "templates"):
        assert first[layer]["misses"] > before[layer]["misses"]
        assert 0 < first[layer]["files"] <= first[layer]["slots"]
        assert first[layer]["bytes"] > 0
    assert not qec.invalidate_surgery_cache(version="other")["released"]
    qec.precompile_surgery(plan)
    assert qec.surgery_cache_info()["memory"]["misses"] == first["memory"]["misses"]
    assert qec.invalidate_surgery_cache(version=version)["released"] > 0
    assert qec.surgery_cache_info()["memory"]["units"] == 0
    qec.precompile_surgery(plan)
    second = qec.surgery_cache_info()
    for layer in ("graphs", "templates", "memory"):
        assert second[layer]["misses"] > first[layer]["misses"]
    assert sentinel.read_text() == "untouched"


def test_control(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    plan = _plan()
    assert not qec.precompile_surgery(plan, mode="control")["requests"]
    with pytest.raises(ValueError):
        qec.invalidate_surgery_cache(version="")
    with pytest.raises(ValueError):
        qec.precompile_surgery(plan, window=3, commit=3)


def test_generation_visible_to_running_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys

    monkeypatch.setenv(_ENV, str(tmp_path))
    circuit = fq.Circuit(1).h(0)
    plan = qec.compile_surgery_execution(
        circuit,
        qec.optimize_surgery_resources(
            circuit,
            distances=(3,),
            parallelism=(1,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )
    qec.precompile_surgery(plan)
    first = qec.surgery_cache_info()
    child = """
import sys,json
sys.path.insert(0,sys.argv[1])
from flagquantum.experimental import qec
qec.precompile_surgery(json.loads(sys.stdin.read()))
info=qec.surgery_cache_info()
assert info["templates"]["hits"]==info["graphs"]["hits"]==1,info
qec.invalidate_surgery_cache(version=info["version"])
"""
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            child,
            str(Path(fq.__file__).resolve().parent.parent),
        ],
        input=json.dumps(plan),
        text=True,
        check=True,
    )
    qec.precompile_surgery(plan)
    second = qec.surgery_cache_info()
    for layer in ("memory", "templates", "graphs"):
        assert second[layer]["misses"] == first[layer]["misses"] + 1


def test_invalidate_during_compilation(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    monkeypatch.delenv(_ENV, raising=False)
    plan = _plan()
    version = qec.surgery_cache_info()["version"]
    qec.invalidate_surgery_cache(version=version)
    started, resume = Event(), Event()
    build = probe._channel

    def pause(gate: str, d: int, p: float) -> stim.Circuit:
        started.set()
        assert resume.wait(timeout=30)
        return build(gate, d, p)

    monkeypatch.setattr(probe, "_channel", pause)
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(qec.precompile_surgery, plan)
        try:
            assert started.wait(timeout=30)
            assert qec.surgery_cache_info()["memory"]["pending"] == 1
            qec.invalidate_surgery_cache(version=version)
        finally:
            resume.set()
        requests = job.result()["requests"]
    current = qec.surgery_cache_info()["memory"]
    assert current["pending"] == 0
    assert current["entries"] == requests - 1
    qec.precompile_surgery(plan)
    assert qec.surgery_cache_info()["memory"]["misses"] == current["misses"] + 1
