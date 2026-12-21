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
