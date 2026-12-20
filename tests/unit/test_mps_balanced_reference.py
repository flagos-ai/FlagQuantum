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
