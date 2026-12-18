"""Check joint logical channel labels, factory handoff and feedback branches."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from examples.qec.surgery_channel import _channel
from examples.qec.surgery_feedback import _inject, _phase, _run
from flagquantum.errors import CapabilityError

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("gate", ["storage", "h", "cx", "inject"])
@pytest.mark.parametrize("d", [3, 5])
def test_reference_channel_distance_and_labels(gate: str, d: int) -> None:
    c = _channel(gate, d, 0.001)
    assert len(c.shortest_graphlike_error()) == d
    ideal = c.without_noise()
    convert = ideal.compile_m2d_converter(skip_reference_sample=True)
    cut = next(i for i, op in enumerate(ideal) if op.name == "MPP")
    for label in [-1, *range(c.num_observables)]:
        if gate == "inject" and label == 2:
            continue
        probe = ideal[:cut]
        if label >= 0:
            base = (label // 2) * d * d
            if label % 2:
                probe.append("X", range(base, base + d * d, d))
            else:
                probe.append("Z", range(base, base + d))
        records = (probe + ideal[cut:]).compile_sampler(seed=5).sample(16)
        det, obs = convert.convert(measurements=records, separate_observables=True)
        assert not det.any()
        assert (obs == (np.arange(c.num_observables) == label)).all()


@pytest.mark.parametrize("d", [3, 5, 7])
def test_entangled_t_and_adjoint(d: int) -> None:
    ir = fq.Circuit(3).h(0).cx(0, 1).t(1).cx(1, 2).s(0).tdg(2).h(2).sdg(0)
    result = _run(ir, d, 0, 128, 5)
    assert result["mean_state_fidelity"] == pytest.approx(1)
    assert result["factory"]["accepted"] == 256
    assert result["factory"]["rejected"] == 0
    guards = [step["conditional_s"] for step in result["trace"] if step["gate"] == "t"]
    assert len(guards) == 2 and all(0 < item < 128 for item in guards)


def test_decoded_readout_changes_guard_only() -> None:
    state = np.ones((64, 2), dtype=np.complex128) / np.sqrt(2)
    a = np.tile([1, np.exp(1j * np.pi / 4)], (64, 1)) / np.sqrt(2)
    other = state.copy()
    clean = _inject(state, 1, a, np.zeros(64, dtype=np.uint8), np.random.default_rng(5))
    flipped = _inject(
        other, 1, a, np.full(64, 8, dtype=np.uint8), np.random.default_rng(5)
    )
    assert np.array_equal(flipped, ~clean)
    assert np.allclose(other, state)
    assert clean.any() and not clean.all()


@pytest.mark.parametrize("mask", [0, 1, 2, 3])
def test_phase_y_memory_pauli(mask: int) -> None:
    state = np.ones((64, 2), dtype=np.complex128) / np.sqrt(2)
    _phase(
        state,
        1,
        np.zeros(64, dtype=np.uint8),
        np.full(64, mask, dtype=np.uint8),
        np.random.default_rng(13),
    )
    assert np.allclose(state[:, 1] / state[:, 0], 1j if mask in (0, 3) else -1j)


def test_decoded_factory_and_counts() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    r = _run(fq.Circuit(2).h(0).t(0).cx(0, 1), 3, 0.001, 513, 8, factory_distance=5)
    factory = r["factory"]
    assert factory["distance"] == 5
    assert factory["attempts"] == 513 + factory["rejected"]
    assert 0 < factory["acceptance"] < 1
    assert 0 < r["mean_state_fidelity"] <= 1
    for channel in r["channels"].values():
        assert sum(channel["joint_residual_counts"]) == channel["probes"]
    assert r["channels"]["inject"]["probes"] == 1026
    assert all(
        n == 0
        for i, n in enumerate(r["channels"]["inject"]["joint_residual_counts"])
        if i & 4
    )


def test_phase_only_needs_no_factory() -> None:
    r = _run(fq.Circuit(1).h(0).s(0).h(0), 3, 0, 1, 42)
    assert r["factory"] is None and r["standard_error"] is None
    assert r["mean_state_fidelity"] == pytest.approx(1)


def test_invalid_feedback_configuration() -> None:
    with pytest.raises(ValueError, match="odd"):
        _run(fq.Circuit(1).t(0), 3, 0, 1, 0, factory_distance=4)
    with pytest.raises(ValueError, match="noise"):
        _run(fq.Circuit(1).t(0), 3, 0.01, 1, 0)
    with pytest.raises(CapabilityError, match="six"):
        _run(fq.Circuit(7).t(0), 3, 0, 1, 0)
