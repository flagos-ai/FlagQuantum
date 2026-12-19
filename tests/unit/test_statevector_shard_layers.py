"""Rank boundaries and register programs for local statevector fusion."""

from dataclasses import replace

import pytest

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
    layer_word,
)

pytestmark = pytest.mark.unit


def _word(circuit, *, mapping=(0, 1, 2, 3, 4), swaps=(), multilayer=True, mixed=True):
    return layer_word(
        circuit.to_ir().instructions,
        0,
        list(mapping),
        4,
        swaps,
        multilayer=multilayer,
        mixed=mixed,
    )


def test_gate_order_and_controls_follow_the_live_mapping():
    circuit = fq.Circuit(5).ry(4, 0.1).rx(1, 0.5).cx(1, 4).rx(4, 0.3).cx(4, 1)
    assert not _word(circuit)
    assert _word(circuit, mapping=(4, 1, 2, 3, 0)) == ((3,), (2,), (2, 3), (3,), (3, 2))
    assert not _word(circuit, mapping=(4, 1, 2, 3, 0), swaps=(2,))


def test_multiple_layers_stop_at_barriers_and_preserve_long_permutations():
    circuit = fq.Circuit(5).ry(0, 0.3).rx(1, 0.4).rz(0, 0.8).h(1)
    assert len(_word(circuit)) == 4
    assert len(_word(circuit, swaps=(3,))) == 3
    assert not _word(circuit, multilayer=False)
    circuit.cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 0)
    assert len(_word(circuit)) == 4
    assert len(_word(circuit, mixed=False)) == 4


def test_custom_metadata_and_rank_bits_are_barriers():
    circuit = fq.Circuit(5).ry(1, 0.1).rx(2, 0.3).cx(1, 2).h(4)
    assert len(_word(circuit)) == 3
    gates = circuit.to_ir().instructions
    assert not layer_word(
        (*gates[:2], replace(gates[2], metadata={"tag": 1})),
        0,
        list(range(5)),
        4,
        (),
        multilayer=True,
        mixed=True,
    )


def test_large_rotation_and_mixed_runs_have_bounded_lookahead():
    circuit = fq.Circuit(5)
    for _ in range(36):
        circuit.ry(0, 0.3).rx(1, 0.5)
    assert len(_word(circuit)) == 64
    circuit = fq.Circuit(5)
    for _ in range(8):
        circuit.ry(0, 0.3).rx(1, 0.5).cx(0, 1)
    assert len(_word(circuit)) == 12
