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
