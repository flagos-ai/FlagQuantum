"""Regression checks for independent, one-based MPS prefix traces."""

import pytest
import torch

from benchmarks.mps_balanced_reference import capped_sites
from benchmarks.mps_forward_parity import Case, Sites, dense, flatten, gates_for
from benchmarks.mps_prefix_audit import measure, references

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def test_prefixes_include_restored_long_range_gates() -> None:
    pytest.importorskip("mpmath")
    case = Case("qaoa", 4, 1, 4)
    gates = gates_for(case)
    trace = references(case, gates)
    assert list(trace) == list(range(1, len(gates) + 1))
    for i, sites in trace.items():
        torch.testing.assert_close(
            flatten(sites), dense(4, gates[:i]), atol=1e-12, rtol=1e-12
        )


def test_prefix_mutation_cannot_change_the_trajectory() -> None:
    case = Case("qaoa", 4, 2, 2)
    gates = gates_for(case)

    def mutate(index: int, sites: Sites) -> None:
        for site in sites:
            site.zero_()

    clean = capped_sites(case, gates)
    actual = capped_sites(case, gates, observe=mutate)
    torch.testing.assert_close(flatten(clean), flatten(actual))


def test_prefix_failure_distinguishes_phase_norm_and_overlap() -> None:
    zero = torch.tensor([1.0, 0.0], dtype=torch.complex128).reshape(1, 2, 1)
    assert measure([1j * zero], [zero])["passed"]
    assert not measure([1.001 * zero], [zero])["passed"]
    assert not measure([zero.flip(1)], [zero])["passed"]


def test_disagreement_before_final_gate_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mpmath")
    case = Case("qaoa", 3, 1, 2)
    gates = gates_for(case)

    def perturbed(case, gates, *, digits, observe):
        def record(i, sites):
            if digits == 50 and i == 2:
                sites[0] *= 2
            observe(i, sites)

        return capped_sites(case, gates, digits=digits, observe=record)

    monkeypatch.setattr("benchmarks.mps_prefix_audit.capped_sites", perturbed)
    with pytest.raises(ValueError, match="prefix 2"):
        references(case, gates)
