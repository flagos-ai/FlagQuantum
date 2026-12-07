"""Conformance for the numeric RX/RZ/CZ commutation pass."""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.unit


def test_z_rotations_merge_across_cz_but_x_rotations_keep_the_barrier() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    operations = [
        ("rz", [0], [0.3]),
        ("rx", [1], [0.4]),
        ("cz", [0, 1], []),
        ("rz", [0], [0.2]),
        ("rx", [1], [0.5]),
    ]
    assert rust.cancel_static_commutations(2, operations) == [
        0.5,
        0.4,
        0.0,
        None,
        0.5,
    ]


def test_commutation_preserves_full_turn_phase_and_checks_large_angles() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    full_turn = [("rx", [0], [math.pi]), ("rx", [0], [math.pi])]
    assert rust.cancel_static_commutations(1, full_turn) == [2 * math.pi, None]
    extreme = [("rz", [0], [1e50]), ("rz", [0], [1.0])]
    assert rust.cancel_static_commutations(1, extreme) == [1e50, 1.0]


def test_reversed_cz_operands_cancel_only_across_commuting_gates() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    forward = ("cz", [0, 1], [])
    reverse = ("cz", [1, 0], [])
    assert rust.cancel_static_commutations(2, [forward, ("rz", [1], [0.4]), reverse]) == [
        None, 0.4, None
    ]
    assert rust.cancel_static_commutations(2, [forward, ("rx", [1], [0.4]), reverse]) == [
        0.0, 0.4, 0.0
    ]


def test_physical_rotation_rounds_keep_absolute_full_turns() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    gates = [
        (2, 0, 1, 0.0),
        (1, 0, 0, math.pi),
        (1, 0, 0, math.pi),
        (2, 0, 1, 0.0),
        (0, 1, 1, math.pi),
        (0, 1, 1, math.pi),
    ]
    native = rust.compact_physical_rotations(2, gates)
    assert native == [(1, 0, 0, 2 * math.pi), (0, 1, 1, 2 * math.pi)]
    assert rust.compact_physical_rotations(2, native) == native
    with pytest.raises(ValueError, match="invalid static native rotation"):
        rust.compact_physical_rotations(2, [(2, 1, 2, 0.0)])


def test_physical_roundoff_removal_uses_a_word_wide_budget() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    word = [(1, wire, wire, 8e-14) for wire in range(20)] + [
        (1, 20, 20, 2 * math.pi)
    ]
    assert rust.compact_physical_rotations(21, word) == word
    compacted = rust.compact_physical_rotations(21, word, True)
    assert 0 < len(word) - len(compacted) < 20
    assert sum(gate[3] for gate in word if gate not in compacted) <= 1e-12
    assert compacted[-1] == word[-1]
