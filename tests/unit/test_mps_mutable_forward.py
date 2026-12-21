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


@pytest.mark.parametrize("gesvdr", [False, True])
def test_late_stale_state(gesvdr):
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
        for j, v, order in schedule(gesvdr)
        if v == 0
        for k in order
    ]
    assert score(case, gates, ref, records, gesvdr=gesvdr)["speedup"] == 1
    if gesvdr:
        broken = [
            (
                (*r[:-1], [t.conj() for t in ref])
                if r[2] == "gesvd" and r[0] == REPEATS
                else r
            )
            for r in records
        ]
        extra = score(case, gates, ref, broken, gesvdr=True)
        assert extra["speedup"] is None
        assert extra["direct"]["best"] == "gesvdj" and extra["direct"]["speedup"] == 1
    index = next(
        i for i, r in enumerate(records) if r[0] == REPEATS and r[2] == "graph"
    )
    records[index] = (*records[index][:-1], [t.conj() for t in ref])
    result = score(case, gates, ref, records, gesvdr=gesvdr)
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


def test_control_inputs_require_both_cycle_proofs():
    from benchmarks.mps_mutable_forward import control_cases, control_spec

    cases = control_cases()
    assert len(cases) == 8
    for source, case in cases:
        base, other = variants(source)
        spec = control_spec(case, (base, other))
        if case.family == "random":
            assert spec == dict(kind="absolute-floor", cutoff=1e-14, stop=None)
        else:
            assert spec == dict(kind="cycle", cutoff=None, stop=24)
            with pytest.raises(ValueError, match="cycle"):
                control_spec(case, (base, other[:23]))


def test_cycle_handoff_uses_current_prefix_and_unmodified_suffix(monkeypatch):
    from benchmarks import mps_mutable_forward as m

    case = Case("qaoa", 3, 2, 6)
    seen = []
    current = torch.ones(2, 1, dtype=torch.complex128)

    class Prefix:
        def update_tensor_operator(self, i, matrix, *, unitary):
            assert i == 9 and unitary
            current.copy_(matrix[:, :1])

        def compute_output_state(self):
            return [current, current.view(1, 2, 1), current.T]

    def suffix(c, ops, driver, check, *, initial, double):
        assert c == case and driver == "gesvd" and check and double
        assert len(ops) == 1 and ops[0][0] == [2]
        assert torch.equal(ops[0][1], torch.eye(2))
        assert all(x.shape == (1, 2, 1) for x in initial)
        seen.append(initial)
        return 0, initial

    monkeypatch.setattr(m, "run_cuquantum", suffix)
    for i in (1, -1):
        ops = [((0,), i * torch.eye(2)), ((2,), torch.eye(2))]
        assert m.cycle_update(Prefix(), [9], ops, case, "gesvd", 1) is seen[-1]
    assert seen[0][0][0, 0, 0] == 1
    assert seen[1][0][0, 0, 0] == -1


@pytest.mark.parametrize("controls", [True, False])
def test_control_protocol_mismatch_precedes_scoring(tmp_path, monkeypatch, controls):
    import hashlib
    import json

    from benchmarks import mps_mutable_audit as audit

    source, case = audit.control_cases()[0]
    monkeypatch.setattr(audit, "control_cases", lambda: ((source, case),))
    monkeypatch.setattr(audit, "PAIRS", ((source, case),))
    monkeypatch.setattr(audit, "GRID", ())
    blob = tmp_path / (case.name + ".pt")
    spec = {} if controls else audit.control_spec(case, variants(source))
    torch.save(dict(errors={}, control=spec), blob)
    row = dict(
        name=case.name,
        errors={},
        sha256=hashlib.sha256(blob.read_bytes()).hexdigest(),
        host_token="host",
        device_token="device",
        device_model="NVIDIA A800",
        torch_version="test",
        cuquantum="test",
    )
    (tmp_path / "rows.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="parallel retry protocol"):
        audit.audit(tmp_path, controls=controls, parallel_retry=True)
    with pytest.raises(ValueError, match="probe protocol"):
        audit.audit(tmp_path, controls=controls, overlap_probe=True)
    with pytest.raises(ValueError, match="control protocol"):
        audit.audit(tmp_path, controls=controls)


@pytest.mark.parametrize("variant", [0, 1])
def test_four_driver_rotation(variant):
    from benchmarks.mps_mutable_forward import methods

    orders = [order for j, v, order in schedule(True) if j and v == variant]
    assert len(orders) == REPEATS
    for method in methods(True):
        assert {order.index(method) for order in orders} == set(range(6))
    assert methods(True) == (*methods(False), "gesvdr")


def test_four_driver_evidence_is_not_interchangeable():
    source, c = PAIRS[0]
    inputs = variants(source)
    data = dict(
        name=c.name,
        digests=[gate_digest(g) for g in inputs],
        builds=dict.fromkeys(("graph", *DRIVERS, "gesvdr"), 1.0),
        records=[
            (j, v, k, 1.0, None, []) for j, v, order in schedule(True) for k in order
        ],
    )
    validate(data, c, inputs, gesvdr=True)
    with pytest.raises(ValueError, match="build"):
        validate(data, c, inputs)
    data["records"].pop()
    with pytest.raises(ValueError, match="order"):
        validate(data, c, inputs, gesvdr=True)


def test_direct_driver_selection_cannot_hide_disagreement():
    from benchmarks.mps_mutable_audit import direct_comparison

    common = dict(norm2=0.7, reference=0.8, vs_graph=1.0)
    times = dict(graph=2.0, gesvd=1.0, gesvdj=6.0, gesvdr=4.0)
    check = dict.fromkeys(("graph", "gesvdj", "gesvdr"), common)
    late = dict(check, gesvdr=dict(common, vs_graph=0.999))
    row = dict(independent=list(check), checks=[check, late])
    result = direct_comparison([row], times)
    assert result["best"] == "gesvdr" and result["speedup"] is None
    other = dict(independent=["graph", "gesvdj"], checks=[check])
    assert direct_comparison([row, other], times)["speedup"] == 3
    other["independent"] = ["graph"]
    assert direct_comparison([row, other], times)["best"] is None
    row["independent"].remove("graph")
    row["checks"] = [check]
    assert direct_comparison([row], times)["speedup"] is None
