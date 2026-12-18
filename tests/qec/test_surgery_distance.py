"""Check merge geometry, logical signs, circuit distance and matching."""

from __future__ import annotations

import pytest

from examples.qec.surgery_distance import _bell, _decode, _geometry, _wilson

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("d", [3, 5, 7, 9, 13])
@pytest.mark.parametrize("axis", ["Z", "X"])
def test_merge_boundaries(d: int, axis: str) -> None:
    checks, seams = _geometry(d, axis)
    assert len(checks) == 3 * (d * d - 1)
    assert len(seams) == d + 1
    assert sum(max(w) >= 3 * d * d for _, w in checks) == d - 1
    for a, w in seams:
        assert len(w) in (2, 4)
        assert a == axis
        assert all(len(set(w).intersection(v)) % 2 == 0 for b, v in checks if a != b)
    for q in range(3 * d * d, 3 * d * d + d):
        assert sum(q in w for _, w in seams) == 2


@pytest.mark.parametrize("d", [3, 5, 7])
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_bell_distance_and_sign(d: int, basis: str) -> None:
    c = _bell(d, basis, 0.002)
    assert c.num_qubits == 3 * d * d + d + 1
    assert c.num_ticks == 5 * d
    assert len(c.shortest_graphlike_error()) == d
    ideal = c.without_noise()
    # Use absolute parities so a deterministic wrong sign cannot be hidden
    # by subtraction of Stim's reference sample.
    convert = ideal.compile_m2d_converter(skip_reference_sample=True)
    for flip in (False, True):
        prep = ideal[:2]
        assert [op.name for op in prep] == ["RX", "R"]
        if flip:
            if basis == "X":
                prep.append("Z", range(d))
            else:
                prep.append("X", range(2 * d * d, 3 * d * d, d))
        measurements = (prep + ideal[2:]).compile_sampler(seed=7).sample(32)
        det, obs = convert.convert(measurements=measurements, separate_observables=True)
        assert not det.any()
        assert (obs == flip).all()


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_mwpm_batch_tail(basis: str) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    c = _bell(3, basis, 0.002)
    result = _decode(c, 2101, 42)
    assert result["shots"] == 2101
    assert 0 <= result["failures"] < result["raw_flips"] < 2101
    assert result["rate"] == result["failures"] / 2101
    lo, hi = result["wilson95"]
    assert lo < result["rate"] < hi


def test_no_failures_has_nonzero_upper_limit() -> None:
    lo, hi = _wilson(0, 10000)
    assert lo == pytest.approx(0)
    assert 0 < hi < 0.001


@pytest.mark.parametrize("d", [1, 2, 4, -3, 3.5])
def test_invalid_distance(d: int) -> None:
    with pytest.raises(ValueError, match="odd"):
        _bell(d, "X", 0)
