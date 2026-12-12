"""Exercise the phased numeric RX/RZ/CZ synthesis ABI."""

from __future__ import annotations

import cmath
import math

import pytest
import torch

pytestmark = pytest.mark.unit


def _operator(word: list[tuple[int, int, int, float]], phase: float) -> torch.Tensor:
    identity = torch.eye(2, dtype=torch.complex128)
    cz = torch.diag(torch.tensor([1, 1, 1, -1], dtype=torch.complex128))
    pauli = (
        torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128),
        torch.diag(torch.tensor([1, -1], dtype=torch.complex128)),
    )
    result = torch.eye(4, dtype=torch.complex128)
    for opcode, wire, _, angle in word:
        if opcode == 2:
            gate = cz
        else:
            local = (
                math.cos(angle / 2) * identity
                - 1j * math.sin(angle / 2) * pauli[opcode]
            )
            gate = (
                torch.kron(local, identity)
                if wire == 0
                else torch.kron(identity, local)
            )
        result = gate @ result
    return result * cmath.exp(1j * phase)


def test_cz_synthesis_replays_absolute_phase_and_asymmetric_operands() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    cx = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    reverse_cx = torch.eye(4, dtype=torch.complex128)[[0, 3, 2, 1]]
    swap = torch.eye(4, dtype=torch.complex128)[[0, 2, 1, 3]]
    matrices = [
        1j * torch.eye(4, dtype=torch.complex128),
        1j * cx,
        -1j * reverse_cx,
        swap,
    ]
    compiled = rust.synthesize_static_cz([matrix.tolist() for matrix in matrices])
    for matrix, (word, phase), expected_cz in zip(
        matrices, compiled, [0, 1, 1, 3], strict=True
    ):
        assert sum(opcode == 2 for opcode, *_ in word) == expected_cz
        torch.testing.assert_close(_operator(word, phase), matrix, atol=2e-12, rtol=0)


def test_cz_synthesis_refuses_nonunitary_and_nonfinite_operators() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    nonfinite = torch.eye(4, dtype=torch.complex128)
    nonfinite[0, 0] = float("inf")
    for invalid in (2 * torch.eye(4, dtype=torch.complex128), nonfinite):
        with pytest.raises(ValueError, match="could not verify operator 0"):
            rust.synthesize_static_cz([invalid.tolist()])


def test_physical_peephole_can_trade_local_rotations_for_fewer_cz_gates() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    pi = math.pi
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
    overlap = torch.vdot(expected.flatten(), actual.flatten())
    torch.testing.assert_close(
        actual * (overlap / abs(overlap)).conj(), expected, atol=2e-12, rtol=0
    )
