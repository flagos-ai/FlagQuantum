"""Check continuous detector history, finite inventory and branch timing."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from examples.qec.surgery_channel import _window
from examples.qec.surgery_runtime import _run, _sample, _Supply

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


def test_queue_retries_and_backpressure() -> None:
    supply = _Supply(np.array([[2, 1, 1], [1, 2, 1]]), 2, 10)
    wait, age = supply.take(np.array([5, 15]))
    assert wait.tolist() == [5, 0] and age.tolist() == [0, 5]
    # The second trajectory starts its replacement at consumption (15),
    # even though that factory finished its first state at 10.
    wait, age = supply.take(np.array([19, 21]))
    assert wait.tolist() == [1, 0] and age.tolist() == [0, 1]
    wait, age = supply.take(np.array([22, 22]))
    assert wait.tolist() == [0, 3] and age.tolist() == [2, 0]
    with pytest.raises(RuntimeError, match="demand"):
        supply.take(np.array([25, 25]))


def test_continuous_history_crosses_h_boundary() -> None:
    c = _window(1, (("h", (0,)), ("h", (0,))), 3, 0.001)
    assert c.num_ticks == 6
    assert len(c.shortest_graphlike_error()) == 3
    before = 0
    across = 0
    ticks = 0
    count = 0
    for op in c.flattened():
        if op.name == "TICK":
            ticks += 1
            if ticks == 3:
                before = count
        if op.name == "MPP":
            assert ticks == 6
        if op.name == "DETECTOR" and ticks == 3:
            refs = [count + t.value for t in op.targets_copy()]
            across += int(min(refs) < before <= max(refs))
        count += op.num_measurements
    assert across == 8


@pytest.mark.parametrize("d", [3, 5])
def test_wait_history_and_destructive_injection(d: int) -> None:
    gates = (("h", (0,)), ("cx", (0, 1)))
    c = _window(2, gates, d, 0.001, inject=1, wait=2, hold=1)
    base = _window(2, gates, d, 0.001, inject=1)
    assert c.num_ticks == 11 * d + 3
    assert c.num_detectors - base.num_detectors == 5 * (d * d - 1)
    assert len(c.shortest_graphlike_error()) == d
    ideal = c.without_noise()
    det, obs = ideal.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=ideal.compile_sampler(seed=12).sample(20),
        separate_observables=True,
    )
    assert not det.any() and not obs.any()


def test_reference_transpose_and_multibyte_observables() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    gates = (("cx", (0, 1)), ("h", (0,)), ("cx", (0, 1)))
    bits, _ = _sample(4, gates, 3, 0.001, 3, 1, 0, 21, 99, None)
    assert bits.shape == (21, 10)
    assert not bits[:, 8].any()


@pytest.mark.parametrize("factories", [1, 2])
def test_timing_of_dependent_t_injections(factories: int) -> None:
    r = _run(
        fq.Circuit(1).h(0).t(0).t(0),
        3,
        0,
        128,
        17,
        factory_distance=5,
        factories=factories,
    )
    first, second = r["feedback"]
    assert r["factory"]["attempts"] == 256
    assert first["mean_wait"] == 27
    assert 0 < first["guard_true"] < 128
    assert second["mean_wait"] == (
        15 * (128 - first["guard_true"]) / 128 if factories == 1 else 0
    )
    assert r["mean_cycles"] == second["mean_end"]
    assert r["mean_state_fidelity"] == pytest.approx(1)


def test_noisy_control_removes_wait_rounds_only() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    source = fq.Circuit(1).h(0).t(0)
    normal = _run(source, 3, 0.001, 80, 3)
    control = _run(source, 3, 0.001, 80, 3, wait_noise=False)
    assert normal["factory"] == control["factory"]
    assert normal["mean_wait_cycles"] == control["mean_wait_cycles"] >= 15
    assert normal["windows"][0]["detectors"] > control["windows"][0]["detectors"]
    assert all(w["wait_cycles"] == 0 for w in control["windows"])


def test_no_factory_for_clifford_block() -> None:
    r = _run(fq.Circuit(2).h(1).x(1).cx(1, 0).h(0), 3, 0, 16, 5)
    assert r["factory"] is None and len(r["windows"]) == 1
    assert r["mean_cycles"] == 21
    assert r["mean_state_fidelity"] == pytest.approx(1)


@pytest.mark.parametrize("d,p,n", [(2, 0.001, 1), (3, 0.01, 1), (3, 0.001, 0)])
def test_bad_config(d: int, p: float, n: int) -> None:
    with pytest.raises(ValueError):
        _run(fq.Circuit(1), d, p, 10, 0, factories=n)
