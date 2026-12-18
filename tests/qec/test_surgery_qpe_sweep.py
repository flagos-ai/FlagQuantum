"""Phase estimation controls, routing equivalence and sampling uncertainty."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")


from examples.qec.surgery_benchmark import _links
from examples.qec.surgery_qpe_sweep import _contrast, _summarize, _trial
from flagquantum.qec._surgery.decoding.channel import _window
from flagquantum.qec._surgery.execution.program import _Register
from flagquantum.qec._surgery.planning.transport import _Hardware, _relocate, _transfer

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("d, target", [(3, 1), (5, 2), (7, 3)])
def test_map_checks_matches_explicit_relocation(d: int, target: int) -> None:
    hw = _Hardware(links=frozenset(_links(3)), swap_error=0.001)
    r = _Register(4, d, 0.001, initialize=False)
    ref = _Register(4, d, 0.001, initialize=False)
    for register in (r, ref):
        for q in range(4):
            for i in range(len(register.checks)):
                register.history[q, i] = set()
    path = hw.path(3, 0, target)
    scratch = r.bridge.stop + 1 + r.aux
    positions = [target * r.n] + [scratch + (7 * y + x) * r.n for x, y in path[1:]]
    assert len(positions) > 1
    _transfer(r, 3, 0, target, hw)
    ref.cx(0, target)

    def moves(addresses: list[int]) -> stim.Circuit:
        c = stim.Circuit()
        for a, b in zip(addresses, addresses[1:], strict=False):
            pairs = [q for j in range(r.n) for q in (a + j, b + j)]
            c.append("SWAP", pairs, tag="transfer")
            c.append("DEPOLARIZE2", pairs, 0.001)
            c.append("TICK")
        return c

    expected = (
        moves(positions)
        + _relocate(ref.c, positions[0], positions[-1], r.n)
        + moves(positions[::-1])
    )
    assert r.c == expected
    assert r.locations == ref.locations
    assert r.frame == ref.frame
    assert r.history == ref.history


def test_injection_only_preserves_upstream_noise_and_transfers() -> None:
    def probe(gates=(), swap_error=0.0):
        return _window(
            3,
            gates,
            3,
            0.001,
            inject=0,
            hold=3,
            hardware=_Hardware(ideal_injection=True, swap_error=swap_error),
        )

    assert probe().detector_error_model().num_errors == 0
    assert probe((("h", (0,)),)).detector_error_model().num_errors > 0
    assert probe(swap_error=0.001).detector_error_model().num_errors > 0


def test_fixed_timing_controls() -> None:
    pytest.importorskip("pymatching")
    result = _trial(3, "ideal_feedback", 6, 0.001)
    windows = [w for w in result["windows"] if w.get("controller_cycles")]
    assert windows and all(w["nonzero_residuals"] == 0 for w in windows)
    assert result["mean_controller_cycles"] > 0
    assert result["decoder"] == "full_pymatching"
    assert result["expected"] == "011"
    assert result["factory"]["accepted"] == 36


def test_contrast_units_and_order() -> None:
    base = dict(
        distance=3, mode="baseline", mean_state_fidelity=0.7, standard_error=0.03
    )
    other = dict(base, distance=5, mean_state_fidelity=0.8, standard_error=0.04)
    variant = dict(other, mode="ideal_feedback", mean_state_fidelity=0.79)
    summary = _summarize([other, variant, base])
    assert summary["distance_gains"] == [_contrast(base, other)]
    assert summary["distance_gains"][0]["standard_error"] == pytest.approx(0.05)
    assert summary["distance_gains"][0]["approximate_95_interval"] == pytest.approx(
        [0.002, 0.198]
    )
    assert summary["noise_ablations"][0]["gain"] == pytest.approx(-0.01)
    with pytest.raises(ValueError, match="at least two"):
        _trial(3, "baseline", 1, 0.001)
    with pytest.raises(ValueError, match="window=0"):
        _Hardware(full_pymatching=True, window=9, commit=3)


def test_factory_output_preserves_retries_and_injection_noise() -> None:
    pytest.importorskip("pymatching")
    import flagquantum as fq
    from flagquantum.qec._surgery.execution.runtime import _run

    def trial(ideal: bool):
        return _run(
            fq.Circuit(1).t(0),
            3,
            0.001,
            100,
            123,
            hardware=_Hardware(full_pymatching=True, ideal_factory_output=ideal),
        )

    baseline, variant = trial(False), trial(True)
    assert baseline["factory"] == variant["factory"]
    assert baseline["factory"]["attempts"] > 100
    assert baseline["mean_wait_cycles"] == variant["mean_wait_cycles"]
    assert baseline["windows"][0] == variant["windows"][0]


def test_upgrade_is_not_a_noise_ablation() -> None:
    baseline = dict(
        distance=3, mode="baseline", mean_state_fidelity=0.7, standard_error=0.02
    )
    upgrade = dict(baseline, mode="factory_d5", mean_state_fidelity=0.9)
    report = _summarize([baseline, upgrade])
    assert report["noise_ablations"] == []
    assert report["factory_upgrades"][0]["gain"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="larger code distance"):
        _trial(5, "factory_d5", 10, 0.001)
