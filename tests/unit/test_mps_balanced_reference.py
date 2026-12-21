"""Check the capped complex128 benchmark reference against dense states."""

import pytest
import torch

from benchmarks.mps_balanced_reference import balanced_norm2, balanced_sites
from benchmarks.mps_forward_parity import Case, dense, flatten, gates_for

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


@pytest.mark.parametrize("n", [2, 5, 8])
def test_lossless_checkerboard(n: int) -> None:
    case = Case("brickwork", n, 7, 32)
    gates = gates_for(case)
    expected = dense(n, gates)
    torch.testing.assert_close(
        flatten(balanced_sites(case, gates)), expected, rtol=1e-12, atol=1e-12
    )
    assert balanced_norm2(case, gates) == pytest.approx(
        expected.abs().square().sum().item(), abs=1e-12, rel=0
    )


def test_truncated_pair_keeps_leading_schmidt_weight() -> None:
    case = Case("brickwork", 2, 1, 1)
    gates = gates_for(case)
    pair = dense(2, gates).reshape(2, 2)
    u, s, vh = torch.linalg.svd(pair)
    assert s[1] > 0.01
    expected = u[:, :1] * s[0] @ vh[:1]
    torch.testing.assert_close(
        flatten(balanced_sites(case, gates)), expected.flatten(), rtol=1e-12, atol=1e-12
    )
    assert balanced_norm2(case, gates) == pytest.approx(
        s[0].square().item(), abs=1e-12, rel=0
    )


def test_reference_rejects_wrong_trajectory() -> None:
    case = Case("brickwork", 4, 3, 2)
    gates = gates_for(case)
    for invalid in (
        gates[:-1],
        gates + gates[:1],
        gates[1:],
        gates[:4] + [((0, 1), torch.eye(4))] + gates[5:],
    ):
        with pytest.raises(ValueError):
            balanced_norm2(case, invalid)
    gates[0][1][0, 0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        balanced_norm2(case, gates)


@pytest.mark.parametrize(
    "key",
    [
        "balanced_reference_fidelity",
        "balanced_reference_norm2",
        "norm2",
        "balanced",
        "other_norm",
    ],
)
@pytest.mark.parametrize("invalid", [0.8, float("nan"), True, None])
def test_capped_evidence_both_backends(key, invalid):
    from benchmarks.mps_strong_scaling import _check_projection_policy

    case = Case("brickwork", 8, 7, 4)
    other = {"norm2": 0.94, "balanced": 1.0}
    row = dict(
        norm2=0.94,
        balanced_reference_norm2=0.94,
        balanced_reference_fidelity=1.0,
        cuquantum_mps={"metrics": {"gesvd": other}},
    )
    _check_projection_policy(row, case)
    if key in ("balanced", "other_norm"):
        other["norm2" if key == "other_norm" else key] = invalid
    else:
        row[key] = invalid
    with pytest.raises(ValueError, match="capped"):
        _check_projection_policy(row, case)


def test_same_norm_orthogonal_state_rejected():
    from benchmarks.mps_forward_parity import fidelity, inner
    from benchmarks.mps_strong_scaling import _check_projection_policy

    case = Case("brickwork", 2, 1, 1)
    ref = balanced_sites(case, gates_for(case))
    x = ref[0].conj().flip(1).clone()
    x[:, 0].neg_()
    other = [x, ref[1]]
    norm = inner(ref, ref).real
    assert inner(other, other).real == pytest.approx(norm)
    score = fidelity(ref, other)
    assert score < 1e-12
    with pytest.raises(ValueError, match="capped"):
        _check_projection_policy(
            dict(
                norm2=norm,
                balanced_reference_norm2=norm,
                balanced_reference_fidelity=score,
            ),
            case,
        )


def test_balanced_audit_identifies_reference_disagreement() -> None:
    from dataclasses import asdict

    from benchmarks.mps_balanced_audit import diagnose

    actual, local = 0.71225, 0.71218
    row = dict(
        case=asdict(Case("brickwork", 512, 14, 64, 777)),
        passed=False,
        norm2=actual,
        local_norm2=local,
        norm2_delta=abs(actual - local),
        fidelity_vs_local=1.0,
        balanced_reference_norm2=0.71233,
        balanced_reference_fidelity=1.0,
        fidelity_vs_untruncated=0.76,
        cuquantum_mps=dict(
            passed=True,
            metrics=dict(
                sharded=dict(norm2=actual, reference=0.76, strict=1.0),
                gesvd=dict(norm2=0.71217, reference=0.76, strict=1.0, balanced=1.0),
            ),
        ),
    )
    result = diagnose(row)
    assert result["failures"] == ["gesvd_vs_capped"]
    assert not result["passed"] and not result["release_gate_allowed"]
    assert not diagnose(dict(row, passed=True))["passed"]
    assert diagnose(dict(row, cuquantum_mps=None))["failures"] == ["other_source_check"]
    assert diagnose(dict(row, cuquantum_mps={"error": "unavailable"}))["failures"] == [
        "cuquantum_unavailable"
    ]
    assert diagnose(dict(row, cuquantum_mps=None, passed=True))["passed"]
    for key, value in (
        ("norm2_delta", 0),
        ("norm2", True),
        ("balanced_reference_fidelity", float("nan")),
    ):
        with pytest.raises(ValueError):
            diagnose({**row, key: value})


@pytest.mark.parametrize(
    "family", ["random", "qaoa", "tfim", "qft", "ghz", "swap", "brickwork"]
)
def test_capped_reference_recovers_dense_when_lossless(family):
    from benchmarks.mps_balanced_reference import capped_sites

    case = Case(family, 6, 4, 8, 777)
    gates = gates_for(case)
    torch.testing.assert_close(
        flatten(capped_sites(case, gates)), dense(6, gates), atol=1e-11, rtol=1e-11
    )


@pytest.mark.parametrize("pair", [(0, 4), (4, 0), (0, 5), (5, 0)])
def test_capped_reference_reverses_both_axes(pair):
    from benchmarks.mps_balanced_reference import capped_sites

    case = Case("random", 6, 5, 2)
    prefix = gates_for(Case("brickwork", 6, 5, 2, 777))
    swap = torch.eye(4)[[0, 2, 1, 3]]
    cx = torch.eye(4)[[0, 1, 3, 2]]
    path = [0, 1, 3] if max(pair) == 4 else [0, 1, 4, 3]
    swaps = [((i, i + 1), swap) for i in path]
    oriented = cx if pair[0] == 0 else swap @ cx @ swap
    explicit = prefix + swaps + [((2, 3), oriented)] + swaps[::-1]
    torch.testing.assert_close(
        flatten(capped_sites(case, prefix + [(pair, cx)])),
        flatten(capped_sites(case, explicit)),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "wires,gate",
    [
        ((0, 0), torch.eye(4)),
        ((-1,), torch.eye(2)),
        ((3,), torch.eye(2)),
        ((0, 1), torch.eye(2)),
        ((0,), torch.full((2, 2), float("nan"))),
    ],
)
def test_capped_reference_rejects_malformed_gate(wires, gate):
    from benchmarks.mps_balanced_reference import capped_sites

    with pytest.raises(ValueError):
        capped_sites(Case("random", 3, 1, 2), [(wires, gate)])


def test_gate_digest_includes_order_operands_and_rounded_values():
    from benchmarks.mps_forward_parity import gate_digest

    gates = gates_for(Case("ghz", 3, 1, 2))
    original = gate_digest(gates)
    assert original == gate_digest([(w, m.clone()) for w, m in gates])
    assert original != gate_digest(gates[::-1])
    assert original != gate_digest([(w[::-1], m) for w, m in gates])
    gates[0][1][0, 0] += 1e-7
    assert original != gate_digest(gates)


def test_extra_precision_preserves_centered_route_and_context():
    from mpmath import mp

    from benchmarks.mps_balanced_reference import capped_sites, checked_sites

    case = Case("random", 5, 2, 2, 777)
    gates = gates_for(case)
    before = mp.dps
    actual = checked_sites(case, gates)
    assert mp.dps == before
    torch.testing.assert_close(
        flatten(actual), flatten(capped_sites(case, gates)), atol=1e-10, rtol=1e-10
    )


def test_unconverged_reference_cannot_rank(monkeypatch):
    from benchmarks import mps_balanced_reference as reference

    calls = []

    def fake(case, gates, *, digits):
        calls.append(digits)
        return [torch.tensor([1.0, float(digits == 90)]).reshape(1, 2, 1)]

    monkeypatch.setattr(reference, "capped_sites", fake)
    with pytest.raises(ValueError, match="convergence"):
        reference.checked_sites(Case("random", 5, 2, 2), [])
    assert calls == [50, 90]
