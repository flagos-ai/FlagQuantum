"""Check the small-cap paired performance and accuracy gates."""

from __future__ import annotations

import os

import pytest

from benchmarks.mps_forward_parity import gate_digest
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_small_bonds import ORDER, PAIRS, REPEATS, select_previous
from benchmarks.mps_small_bonds_audit import abba, latency, summarize

pytestmark = pytest.mark.unit


def test_cap_pairs_reuse_frozen_operators() -> None:
    assert len(PAIRS) == 28
    for offset in range(0, len(PAIRS), 7):
        group = PAIRS[offset : offset + 7]
        assert [c.cap for _, c in group] == list(range(2, 9))
        assert len({gate_digest(trial_gates(s)) for s, _ in group}) == 1


def test_previous_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = ("FQ_MPS_GROUP_ADJACENT_REPORTS", "FQ_MPS_GROUP_SWAP_REPORTS")
    for key in keys:
        monkeypatch.setenv(key, "0")
    for cap in range(2, 9):
        select_previous(True, cap)
        for key in keys:
            assert os.getenv(key) == (None if cap in (6, 8) else "0")
        select_previous(False, cap)
        assert not any(key in os.environ for key in keys)


def test_timing_and_route_checks() -> None:
    source, case = PAIRS[0]
    gates = trial_gates(source)
    swaps = sum(2 * (abs(w[0] - w[1]) - 1) for w, _ in gates if len(w) == 2)
    blocks = [
        dict(
            mode=m,
            swaps=swaps,
            grouped_swaps=0 if m == "previous" else 4,
            grouped_adjacent=0,
            samples=[t] * REPEATS,
        )
        for m, t in zip(ORDER, (1.0, 2.0, 8.0, 9.0), strict=True)
    ]
    assert abba(case, gates, blocks) == pytest.approx((3, 4))
    with pytest.raises(ValueError, match="order"):
        abba(case, gates, blocks[:-1])
    blocks[0]["grouped_swaps"] = 4
    with pytest.raises(ValueError, match="baseline"):
        abba(case, gates, blocks)
    for bad in (True, 0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="samples"):
            latency([bad] * REPEATS)


def test_per_case_regression_and_missing_driver_fail_closed() -> None:
    rows = [
        dict(
            case=c.name,
            cap=c.cap,
            latency_ratio=1.05,
            identical=True,
            fq_pass=True,
            speedup=2.0,
        )
        for _, c in PAIRS
    ]
    assert summarize(rows)["passed"]
    rows[-1]["latency_ratio"] = 1.05001
    result = summarize(rows)
    assert not result["passed"] and result["regressions"] == [PAIRS[-1][1].name]
    rows[-1]["latency_ratio"] = 1
    rows[0]["speedup"] = None
    result = summarize(rows)
    assert not result["passed"] and result["cuq_geomean"] is None
    rows[0]["speedup"] = 2.0
    rows[1]["identical"] = False
    assert not summarize(rows)["passed"]
    with pytest.raises(ValueError, match="coverage"):
        summarize(rows[1:])


def test_topology_uses_each_remote_matrix() -> None:
    import torch

    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.mps.controlled import simple_pair_topology

    def instructions(i: int) -> tuple[Instruction, ...]:
        return tuple(
            Instruction("prebuilt", w, matrix=m) for w, m in trial_gates(PAIRS[i][0])
        )

    assert not simple_pair_topology(instructions(0), 10)
    assert simple_pair_topology(instructions(14), 12)
    assert simple_pair_topology(instructions(21), 10)
    ring = instructions(7)
    assert simple_pair_topology(ring, 12)
    last = next(g for g in reversed(ring) if g.wires == (0, 11))
    assert isinstance(last.matrix, torch.Tensor)
    last.matrix[0, 1] = 1
    assert not simple_pair_topology(ring, 12)


def test_double_scope_resets_after_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import flagquantum as fq
    from flagquantum.simulation.mps import entrypoints, svd_dispatch, local

    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "auto")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.delenv("FQ_MPS_CYCLE_RANK", raising=False)
    monkeypatch.setattr(entrypoints, "_auto_enabled", lambda device: True)
    monkeypatch.setattr(local, "_auto_enabled", lambda device: True)

    def fail(*args: object, **kwargs: object) -> None:
        assert svd_dispatch._jacobi_dtype_enabled(torch.complex128)
        assert local._cycle_rank_enabled(torch.device("cpu"), torch.complex128, "gesvd")
        raise RuntimeError("reject")

    monkeypatch.setattr(entrypoints, "run_local_mps", fail)
    assert not svd_dispatch._jacobi_dtype_enabled(torch.complex128)
    with torch.no_grad(), pytest.raises(RuntimeError, match="reject"):
        entrypoints.run_mps(fq.Circuit(6, dtype=torch.complex128), max_bond=3)
    assert not svd_dispatch._jacobi_dtype_enabled(torch.complex128)


def test_double_requires_matching_storage_and_anchor() -> None:
    import torch

    from benchmarks.mps_small_bonds_audit import assess_double
    from benchmarks.mps_forward_parity import DRIVERS

    _, case = PAIRS[0]
    zero = torch.tensor([1, 0], dtype=torch.complex128).reshape(1, 2, 1)
    ref = [zero] * case.wires
    methods = ("fq", *DRIVERS)
    outputs = dict.fromkeys(methods, ref)
    row = dict(
        dtype="complex128",
        errors={},
        counts=dict(swaps=0, adjacent=0, cycles=0),
        samples={key: [2.0] * REPEATS for key in methods},
    )
    result = assess_double(case, [], ref, row, dict(outputs=outputs))
    assert result["speedup"] == 1
    outputs["gesvd"] = [zero.flip(1), *ref[1:]]
    failed = assess_double(case, [], ref, row, dict(outputs=outputs))
    assert failed["fq_pass"] and failed["speedup"] is None
    outputs["fq"] = [zero.cfloat()] * case.wires
    with pytest.raises(ValueError, match="site"):
        assess_double(case, [], ref, row, dict(outputs=outputs))
