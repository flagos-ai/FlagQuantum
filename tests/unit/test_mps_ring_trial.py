"""Keep capped QAOA protocols independent and preserve failed cases."""

from __future__ import annotations

import pytest
import torch

from benchmarks.mps_forward_parity import gate_digest, cycle_stop
from benchmarks.mps_ring_audit import aggregate, score, timings
from benchmarks.mps_ring_trial import CASES, METHODS, REPEATS, gates_for_ring, rotation

pytestmark = pytest.mark.unit


def test_ring_freezes_matching_cap_pairs() -> None:
    assert len(CASES) == 13
    distinct = set()
    for a, b in zip(CASES[1::2], CASES[2::2], strict=True):
        assert (a.cap, b.cap) == (6, 8)
        x, y = gates_for_ring(a), gates_for_ring(b)
        assert gate_digest(x) == gate_digest(y)
        assert cycle_stop(a, x) == cycle_stop(b, y) == 2 * a.wires
        distinct.add(gate_digest(x))
    assert len(distinct) == 6


def test_ring_rejects_changed_protocol_or_short_trial() -> None:
    row = dict(
        samples={k: [1.0] * REPEATS for k in METHODS},
        errors={},
        order=[list(rotation(0, t)) for t in range(REPEATS + 1)],
    )
    assert set(timings(row, 0)) == set(METHODS)
    with pytest.raises(ValueError, match="rotation"):
        timings(row, 1)
    row["samples"]["cycle_gesvd"].pop()
    with pytest.raises(ValueError, match="samples"):
        timings(row, 0)


def test_ring_anchor_failure_cannot_borrow_another_profile() -> None:
    case = CASES[1]
    zero = torch.tensor([1, 0], dtype=torch.complex64).reshape(1, 2, 1)
    sites = [zero] * case.wires
    outputs = dict.fromkeys(METHODS, sites)
    outputs["fixed_gesvd"] = [zero.flip(1), *sites[1:]]
    ideal = torch.zeros(2**case.wires, dtype=torch.complex128)
    ideal[0] = 1
    times = dict.fromkeys(METHODS, 2.0)
    times.update(fq=1.0, cycle_gesvdp=1.5)
    high = [s.to(torch.complex128) for s in sites]
    result = score(case, outputs, times, high, ideal)
    assert result["comparisons"]["fixed"]["speedup"] is None
    assert result["comparisons"]["absolute"]["speedup"] == 2
    assert result["comparisons"]["cycle"]["speedup"] == 1.5
    assert "fixed_gesvd" not in result["independent_pass"]
    rows = [dict(result, case=c.name) for c in CASES[1:]]
    assert aggregate(rows)["protocols"]["fixed"]["geomean"] is None
    with pytest.raises(ValueError, match="paired cases"):
        aggregate(rows[:-1])
    with pytest.raises(ValueError, match="boundary|site"):
        score(
            case,
            dict(outputs, fq=[zero] * 7 + [zero.expand(1, 2, 2)]),
            times,
            high,
            ideal,
        )
