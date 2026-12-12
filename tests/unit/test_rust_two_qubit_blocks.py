"""Conformance for the native static two-qubit collection boundary."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.unit


def test_block_retains_trailing_wire_and_preserves_reversed_cx() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    ops = [
        ("cx", [0, 1], []),
        ("cx", [1, 2], []),
        ("rz", [0], [0.3]),
        ("cx", [2, 1], []),
        ("rx", [3], [0.4]),
    ]
    blocks, untouched, _, _ = rust.collect_static_two_qubit_blocks(4, ops)
    assert [(a, b, positions) for a, b, positions, _ in blocks] == [
        (0, 1, [0, 2]),
        (1, 2, [1, 3]),
    ]
    assert untouched == [4]
    identity = torch.eye(4, dtype=torch.complex128)
    forward = identity[[0, 1, 3, 2]]
    reverse = identity[[0, 3, 2, 1]]
    z = torch.exp(torch.tensor([-0.15j, 0.15j], dtype=torch.complex128))
    diagonal = torch.diag(z.repeat_interleave(2))
    torch.testing.assert_close(
        torch.tensor(blocks[0][3], dtype=torch.complex128), diagonal @ forward
    )
    torch.testing.assert_close(
        torch.tensor(blocks[1][3], dtype=torch.complex128), reverse @ forward
    )


@pytest.mark.parametrize(
    "ops",
    [
        [("cx", [0, 0], [])],
        [("cx", [0, 2], [])],
        [("rx", [1], [float("nan")])],
        [("measure", [0], [])],
        [("rx", [0], [])],
    ],
)
def test_static_block_input_rejects_unsupported_shapes_and_values(ops) -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    with pytest.raises(ValueError):
        rust.collect_static_two_qubit_blocks(2, ops)


def test_selective_blocks_keep_two_qubit_singletons_in_original_order() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    operations = [
        ("cx", [1, 0], []),
        ("rz", [1], [0.2]),
        ("cx", [0, 1], []),
        ("cx", [0, 2], []),
        ("cx", [0, 2], []),
    ]
    selected, untouched, _, _ = rust.collect_static_two_qubit_blocks(
        3, operations, entangling_profit=True
    )
    assert untouched == [0, 1, 2]
    assert [(left, right, members) for left, right, members, _ in selected] == [
        (0, 2, [3, 4])
    ]
    witnesses = [
        (wires, [index], None) for index, (_, wires, _) in enumerate(operations[:3])
    ]
    left, right, members, matrix = selected[0]
    witnesses.append(([left, right], members, matrix))
    rust.verify_static_two_qubit_blocks(3, operations, witnesses)
    with pytest.raises(ValueError, match="source evidence does not replay"):
        rust.verify_static_two_qubit_blocks(3, operations, witnesses[::-1])
