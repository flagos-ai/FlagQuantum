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
