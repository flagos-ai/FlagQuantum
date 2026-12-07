"""Exercise the phased numeric RX/RZ/CZ synthesis ABI."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit


def _operator(word: list[tuple[int, int, int, float]], phase: float) -> np.ndarray:
    identity = np.eye(2)
    cz = np.diag([1, 1, 1, -1])
    pauli = (np.array([[0, 1], [1, 0]]), np.diag([1, -1]))
    result = np.eye(4, dtype=complex)
    for opcode, wire, _, angle in word:
        if opcode == 2:
            gate = cz
        else:
            local = (
                np.cos(angle / 2) * identity - 1j * np.sin(angle / 2) * pauli[opcode]
            )
            gate = np.kron(local, identity) if wire == 0 else np.kron(identity, local)
        result = gate @ result
    return result * np.exp(1j * phase)


def test_cz_synthesis_replays_absolute_phase_and_asymmetric_operands() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    cx = np.eye(4)[[0, 1, 3, 2]]
    reverse_cx = np.eye(4)[[0, 3, 2, 1]]
    swap = np.eye(4)[[0, 2, 1, 3]]
    matrices = [1j * np.eye(4), 1j * cx, -1j * reverse_cx, swap]
    compiled = rust.synthesize_static_cz([matrix.tolist() for matrix in matrices])
    for matrix, (word, phase), expected_cz in zip(
        matrices, compiled, [0, 1, 1, 3], strict=True
    ):
        assert sum(opcode == 2 for opcode, *_ in word) == expected_cz
        np.testing.assert_allclose(_operator(word, phase), matrix, atol=2e-12, rtol=0)


def test_cz_synthesis_refuses_nonunitary_and_nonfinite_operators() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    nonfinite = np.eye(4)
    nonfinite[0, 0] = float("inf")
    for invalid in (2 * np.eye(4), nonfinite):
        with pytest.raises(ValueError, match="could not verify operator 0"):
            rust.synthesize_static_cz([invalid.tolist()])


def test_physical_peephole_can_trade_local_rotations_for_fewer_cz_gates() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    pi = np.pi
    word = [
        (2, 0, 1, 0.0),
        (1, 1, 1, -pi),
        (0, 1, 1, pi / 8),
        (2, 0, 1, 0.0),
        (0, 1, 1, 3 * pi / 8),
        (1, 1, 1, 5 * pi / 2),
        (0, 0, 0, pi / 2),
        (2, 1, 0, 0.0),
        (0, 1, 1, pi / 2),
        (0, 0, 0, pi / 2),
        (2, 1, 0, 0.0),
        (0, 1, 1, pi / 2),
        (0, 0, 0, pi / 2),
        (2, 1, 0, 0.0),
    ]
    result = rust.compact_physical_rotations(2, word, True)
    assert sum(opcode == 2 for opcode, *_ in result) == 3
    assert len(result) > len(word)
    expected = _operator(word, 0.0)
    actual = _operator(result, 0.0)
    overlap = np.vdot(expected, actual)
    np.testing.assert_allclose(
        actual * np.conj(overlap / abs(overlap)), expected, atol=2e-12, rtol=0
    )
