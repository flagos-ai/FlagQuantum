"""Check zero-state product prefixes for the Triton CUDA route."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.triton_product import (
    _product_partition,
    materialize_product_prefix,
    materialize_product_subsystem,
    prepare_product_prefix,
    prepare_product_subsystem,
    product_prefix_word,
)

pytestmark = pytest.mark.unit


def test_uniform_prefix_uses_scalar_fill() -> None:
    circuit = fq.Circuit(8, dtype=torch.complex64)
    for wire in range(8):
        circuit.h(wire)
    circuit.rx(5, 0.37)
    instructions = circuit.to_ir().instructions
    count, prefix = prepare_product_prefix(instructions, 8, torch.device("cpu"))

    assert count == 9
    assert isinstance(prefix, complex)
    actual = materialize_product_prefix(prefix, 8, "cpu")
    torch.testing.assert_close(actual.reshape(-1), circuit.state().reshape(-1))


def test_nonuniform_prefix_preserves_order_and_untouched_wires() -> None:
    circuit = fq.Circuit(9, dtype=torch.complex64)
    for wire in reversed(range(9)):
        if wire != 4:
            circuit.ry(wire, 0.14 + 0.08 * wire)
    circuit.rz(1, -0.7)
    circuit.rx(1, 0.9)
    expected = circuit.state().reshape(-1)
    unary = circuit.to_ir().instructions
    word = (*unary, Instruction("cx", (1, 4)), Instruction("x", (3,)))
    device = torch.device("cpu")

    count, prefix = prepare_product_prefix(word, 9, device)
    _, cached = prepare_product_prefix(word, 9, device)
    assert count == len(unary)
    assert isinstance(prefix, tuple)
    assert cached is prefix
    torch.testing.assert_close(
        materialize_product_prefix(prefix, 9, "cpu").reshape(-1), expected
    )


def test_product_prefix_leaves_tensor_bindings_on_existing_path() -> None:
    word = tuple(Instruction("h", (wire,)) for wire in range(8))
    bound = Instruction(
        "ry", (7,), params={"theta": torch.tensor(0.3, requires_grad=True)}
    )
    assert prepare_product_prefix(
        (*word, Instruction("cx", (0, 7)), bound), 8, torch.device("cpu")
    ) == (0, None)


@pytest.mark.parametrize(
    ("active", "nonuniform"),
    [((6, 7, 8), False), ((6, 7, 8), True), ((0, 4, 8), False), ((3, 8), False)],
)
def test_product_subsystem_matches_full_state(active, nonuniform) -> None:
    circuit = fq.Circuit(9, dtype=torch.complex64)
    for wire in range(9):
        if nonuniform or wire in active:
            circuit.ry(wire, 0.12 + 0.07 * wire).rz(wire, 0.13 - 0.02 * wire)
        else:
            circuit.h(wire)
    for i in range(8):
        circuit.cx(active[-1], active[0]).ry(active[1], 0.2 + i * 0.03)
        circuit.rzz(active[0], active[-1], -0.37).rz(active[-1], 0.12)

    instructions = circuit.to_ir().instructions
    prefix = product_prefix_word(instructions)
    subsystem = prepare_product_subsystem(
        prefix, instructions[len(prefix) :], 9, torch.device("cpu")
    )
    assert subsystem is not None
    expected = circuit.state().reshape(1, -1)
    actual = materialize_product_subsystem(subsystem, 9, "cpu")
    torch.testing.assert_close(actual, expected)
    actual.zero_()
    torch.testing.assert_close(
        materialize_product_subsystem(subsystem, 9, "cpu"), expected
    )


def test_product_subsystem_keeps_unsupported_layouts_on_existing_path() -> None:
    circuit = fq.Circuit(9, dtype=torch.complex64)
    for wire in range(9):
        circuit.ry(wire, 0.15 + 0.1 * wire)
    prefix = product_prefix_word(circuit.to_ir().instructions)
    tail = (Instruction("cx", (4, 1)), Instruction("cx", (1, 8))) * 8
    device = torch.device("cpu")
    assert prepare_product_subsystem(prefix, tail, 9, device) is None
    assert (
        prepare_product_subsystem(prefix, (*tail, Instruction("cx", (7, 8))), 9, device)
        is None
    )


def test_product_components_preserve_interleaved_wire_and_gate_order() -> None:
    circuit = fq.Circuit(11, dtype=torch.complex64)
    for wire in range(11):
        circuit.ry(wire, 0.12 + 0.06 * wire).rz(wire, 0.14 - 0.025 * wire)
    for step in range(6):
        circuit.cx(3, 0).ry(0, 0.23 + 0.01 * step)
        circuit.rzz(4, 1, -0.63).rx(4, 0.32)
        circuit.cx(8, 5).rz(8, 0.41)
        circuit.ry(10, -0.18).rxx(9, 6, 0.29)
    instructions = circuit.to_ir().instructions
    prefix = product_prefix_word(instructions)
    tail = instructions[len(prefix) :]
    device = torch.device("cpu")
    recipe = prepare_product_subsystem(prefix, tail, 11, device)
    assert isinstance(recipe, tuple)
    assert prepare_product_subsystem(prefix, tail, 11, device) is recipe
    expected = circuit.state().reshape(1, -1)
    actual = materialize_product_subsystem(recipe, 11, "cpu")
    torch.testing.assert_close(actual, expected)
    actual.zero_()
    torch.testing.assert_close(
        materialize_product_subsystem(recipe, 11, "cpu"), expected
    )


def test_product_partition_moves_cut_without_splitting_a_component() -> None:
    partition = _product_partition(24, ((2, 3), (8, 9), (11, 12), (14, 15)))
    assert partition is not None
    assert partition.cut == 11
    assert partition.owners[11] == partition.owners[12]
    assert _product_partition(24, ((8, 18), (0, 1), (21, 22))) is None
    assert _product_partition(24, tuple((i, i + 1) for i in range(23))) is None
