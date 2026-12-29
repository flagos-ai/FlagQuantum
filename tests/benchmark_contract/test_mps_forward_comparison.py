"""Check the single-device comparator against the sharded workload contract."""

import math

import pytest
import torch

from benchmarks import mps_forward_comparison as comparison
from benchmarks import mps_forward_scaling_core as core

pytestmark = pytest.mark.unit


def test_open_boundary_normalization_keeps_the_chain() -> None:
    case = core.CircuitCase("three", "ghz", 3, 1, 2, 1, "precision")
    raw = [torch.eye(2), torch.ones(2, 2, 2), torch.eye(2)]
    sites = comparison.normalize_sites(raw, case)
    assert [tuple(t.shape) for t in sites] == [(1, 2, 2), (2, 2, 2), (2, 2, 1)]
    assert all(t.dtype == torch.complex128 for t in sites)
    torch.testing.assert_close(sites, comparison.normalize_sites(sites, case))
    for bad in [
        raw[1:],
        [*raw[:2], torch.ones(2, 2, 2)],
        [raw[0], torch.ones(1, 2, 2), raw[2]],
        [torch.ones(2, 3), torch.ones(3, 2, 2), raw[2]],
    ]:
        with pytest.raises(ValueError):
            comparison.normalize_sites(bad, case)


def test_qualified_median_needs_complete_samples_and_two_passing_checks() -> None:
    checks = [{"passed": True}, {"passed": True}]
    assert comparison.qualified_median([2.0, 4.0, 1.0], 3, checks) == 2.0
    for bad in ([1.0], [0.0, 2.0], [math.nan, 2.0], [math.inf, 2.0]):
        assert comparison.qualified_median(bad, 2, checks) is None
    assert comparison.qualified_median([1.0], 1, checks[:1]) is None
    assert comparison.qualified_median([1.0], 1, [checks[0], {"passed": False}]) is None
