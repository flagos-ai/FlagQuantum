"""Byte-exact gate replay and audit validation for the paired MPS suites."""

from dataclasses import replace

import pytest
import torch

from benchmarks.mps_forward_parity import STRESS, SUITES, Case, gate_digest, gates_for
from benchmarks.mps_frozen_inputs import FIXTURE, _decode, frozen_gates

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def test_archive_covers_fixed_and_held_cases() -> None:
    cases = [c for suite in SUITES.values() for c in suite] + [
        replace(STRESS[-2], seed=s) for s in (124, 125, 126)
    ]
    assert set(_decode(FIXTURE.read_bytes())) == {c.name for c in cases}
    for case in cases:
        frozen = frozen_gates(case)
        assert len(frozen) == len(gates_for(case))
        assert all(
            m.dtype == torch.complex64
            and m.shape == (2 ** len(w),) * 2
            and len(set(w)) == len(w)
            and all(0 <= i < case.wires for i in w)
            for w, m in frozen
        )


def test_archive_rejects_changes_and_unknown_cases() -> None:
    blob = FIXTURE.read_bytes()
    with pytest.raises(ValueError, match="archive"):
        _decode(blob[:-1])
    with pytest.raises(ValueError, match="archive"):
        _decode(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ValueError, match="No frozen"):
        frozen_gates(Case("random", 11, 3, 32, 99))


def test_mutation_does_not_contaminate_replay() -> None:
    case = STRESS[-2]
    expected = "33073fb49ed421a15276e711c02aa069ce9d111b6379c1fcc18389bfd8cad030"
    a = frozen_gates(case)
    assert gate_digest(a) == expected
    a[0][1].zero_()
    assert gate_digest(a) != expected
    assert gate_digest(frozen_gates(case)) == expected
