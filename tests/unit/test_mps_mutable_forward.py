"""Validate resident updates and catch stale output on any timed pass."""

import pytest
import torch

from benchmarks.mps_forward_parity import Case, gate_digest
from benchmarks.mps_mutable_audit import score, validate
from benchmarks.mps_mutable_forward import DRIVERS, PAIRS, schedule, update, variants
from benchmarks.mps_small_bonds import REPEATS

pytestmark = pytest.mark.unit


def test_resident_updates():
    events = []

    class Net:
        def update_tensor_operator(self, i, m, *, unitary):
            events.append((i, m, unitary))

        def compute_output_state(self):
            return len(events)

    net = Net()
    for i in range(2):
        assert update(net, [8, 2], [((0,), i), ((1,), i + 2)]) == 2 * (i + 1)
    assert events == [(8, 0, True), (2, 2, True), (8, 1, True), (2, 3, True)]
    with pytest.raises(ValueError):
        update(net, [1], [])


def test_coverage():
    s, c = PAIRS[0]
    inputs = variants(s)
    records = [(j, v, k, 1.0, None, []) for j, v, order in schedule() for k in order]
    data = dict(
        name=c.name,
        digests=[gate_digest(g) for g in inputs],
        builds=dict.fromkeys(("graph", *DRIVERS), 1.0),
        records=records,
    )
    validate(data, c, inputs)
    with pytest.raises(ValueError, match="identity"):
        validate(data, c, inputs[::-1])
    records[-1] = records[0]
    with pytest.raises(ValueError, match="order"):
        validate(data, c, inputs)


def test_late_stale_state():
    case = Case("random", 2, 1, 2)
    x = torch.tensor([1, 1j], dtype=torch.complex128) / 2**0.5
    y = torch.tensor([1, 0], dtype=torch.complex128)
    ref = [t.reshape(1, 2, 1) for t in (x, y)]
    gates = [
        ((0,), torch.stack([x, x.conj()], 1)),
        ((0, 1), torch.eye(4, dtype=x.dtype)),
    ]
    graph = dict(reason="accepted", invalid=0, infidelity=0.0, norm_delta=0.0)
    guard = dict(
        prefix=0,
        digits=0,
        infidelity=0.0,
        norm_delta=0.0,
        checkpoint=0,
        checkpoint_agreed=False,
        checkpoint_infidelity=None,
        checkpoint_norm_delta=None,
    )
    records = [
        (j, v, k, 1.0, {"graph": graph, "guard": guard}.get(k), ref)
        for j, v, order in schedule()
        if v == 0
        for k in order
    ]
    assert score(case, gates, ref, records)["speedup"] == 1
    index = next(
        i for i, r in enumerate(records) if r[0] == REPEATS and r[2] == "graph"
    )
    records[index] = (*records[index][:-1], [t.conj() for t in ref])
    result = score(case, gates, ref, records)
    assert not result["passed"] and result["speedup"] is None


def test_suffix_policy_requires_monotonic_capture():
    from benchmarks.mps_mutable_audit import check_policy

    inputs = [[((0, 1), None)] * 128]
    report = dict(
        reason="invalid",
        invalid=1,
        infidelity=None,
        norm_delta=None,
        suffix_pending=True,
    )
    record = (0, 0, "graph", 1.0, report, [])
    data = dict(
        errors={},
        early_check=True,
        checkpoint=64,
        records=[record],
        suffix_pending=True,
    )
    check_policy(data, inputs, True)
    with pytest.raises(ValueError, match="early check"):
        check_policy(data, inputs, False)
    data["records"].insert(0, (0, 0, "graph", 1.0, dict(suffix_pending=False), []))
    with pytest.raises(ValueError, match="prefix rejection"):
        check_policy(data, inputs, True)


def test_retry_schedule_across_variants():
    from benchmarks.mps_mutable_audit import verify_retries

    def row(i, reason):
        report = dict(
            reason=reason,
            invalid=int(reason == "invalid"),
            infidelity=None,
            norm_delta=None,
        )
        if reason == "accepted":
            report.update(infidelity=0.0, norm_delta=0.0)
        return (i // 2, i % 2, "graph", 1.0, report, [])

    rows = [
        row(i, name)
        for i, name in enumerate(
            [
                "invalid",
                "invalid",
                "backoff",
                "backoff",
                "invalid",
                "backoff",
                "backoff",
                "invalid",
            ]
        )
    ]
    verify_retries(rows, 3)
    with pytest.raises(ValueError):
        verify_retries(rows, 2)
    for i, name in ((0, "backoff"), (2, "invalid"), (4, "backoff"), (7, "accepted")):
        with pytest.raises(ValueError):
            verify_retries(rows[:i] + [row(i, name)] + rows[i + 1 :], 3)
    verify_retries([row(i, r) for i, r in enumerate(["invalid", "accepted"] * 4)], 3)
    for value in [0, False, 1.0]:
        with pytest.raises(ValueError):
            verify_retries([], value)


def test_job_requires_common_driver_and_charges_warmups():
    from benchmarks.mps_mutable_audit import job

    data = dict(
        name="pair",
        builds=dict(graph=3.0, gesvd=1.0, gesvdj=2.0),
        records=[
            (j, v, k, t, None, [])
            for j in (0, 1)
            for v in (0, 1)
            for k, t in (
                ("graph", 3.0 if j == 0 else 1.0),
                ("guard", 4.0),
                ("gesvd", 4.0),
                ("gesvdj", 2.0),
            )
        ],
    )
    a = dict(qualified=["graph", "gesvd"])
    b = dict(qualified=["graph", "gesvdj"])
    assert job(data, [a, b])["speedup"] is None
    b["qualified"].append("gesvd")
    result = job(data, [a, b])
    assert result["speedup"] == 17 / 11 and result["best"] == "gesvd"
    assert result["guard_calls_ratio"] == 2 and result["guard_job_ratio"] == 16 / 11


def test_unbuilt_suffix_during_backoff():
    from benchmarks.mps_mutable_audit import check_policy

    inputs = [[((0, 1), None)] * 128]
    report = dict(
        reason="backoff",
        invalid=0,
        infidelity=None,
        norm_delta=None,
        suffix_pending=True,
    )
    data = dict(
        errors={},
        early_check=True,
        checkpoint=64,
        records=[(0, 0, "graph", 1.0, report, [])],
        suffix_pending=True,
    )
    check_policy(data, inputs, True)
    report["suffix_pending"] = False
    with pytest.raises(ValueError, match="backoff capture"):
        check_policy(data, inputs, True)


def test_frame_preserves_zero_input_state():
    from benchmarks.mps_forward_parity import dense
    from benchmarks.mps_frame_diagnostic import CASES, GRID, schmidt, transform

    seen = set()
    for source, case in PAIRS + GRID:
        if case.name not in CASES:
            continue
        seen.add(case.name)
        for original in variants(source):
            changed = transform(case, original)
            torch.testing.assert_close(
                dense(case.wires, changed),
                dense(case.wires, original),
                atol=1e-12,
                rtol=1e-12,
            )
    assert seen == set(CASES)
    ops = [((i,), torch.eye(2, dtype=torch.complex128)) for i in range(3)]
    with pytest.raises(ValueError, match="disjoint"):
        schmidt(3, ops + [((0, 1), torch.eye(4, dtype=torch.complex128))] * 2)
