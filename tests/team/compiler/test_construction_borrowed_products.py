"""Shared nonlinear terms must preserve arbitrary XOR data and final limits."""

from itertools import product

import pytest

from benchmarks.synthesis.verification import classical_apply, encode
from flagquantum.compiler.construction.codegen.boolean import (
    BooleanCandidateError,
    _borrowed_output_gates,
)
from flagquantum.core.ir import CircuitIR

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("stored", [True, False])
def test_shared_prefix_all_inputs_and_arbitrary_destinations(stored: bool) -> None:
    # x0*x1 is either required on output 0 or temporarily borrowed.
    masks = (
        frozenset({3}) if stored else frozenset(),
        frozenset({7}),
        frozenset({11}),
        frozenset({19}),
    )
    gates = _borrowed_output_gates(range(5), range(5, 9), masks, 256)
    old_cost = (12 + int(stored)) * 6
    assert sum(6 if g.name == "ccx" else int(g.name == "cx") for g in gates) < old_cost
    circuit = CircuitIR(9, gates)
    for x, z in product(range(32), range(16)):
        prefix = int((x & 3) == 3)
        expected = prefix * (int(stored) + ((x >> 2) << 1))
        registers = ((4, 3, 2, 1, 0), (5, 6, 7, 8))
        initial = encode((x, z), registers)
        final = encode((x, z ^ expected), registers)
        assert classical_apply(circuit, initial) == final
    assert gates == _borrowed_output_gates(range(5), range(5, 9), masks, len(gates))
    with pytest.raises(BooleanCandidateError, match="budget"):
        _borrowed_output_gates(range(5), range(5, 9), masks, len(gates) - 1)


def test_conflicting_product_target_cannot_serve_as_pivot() -> None:
    masks = (frozenset({3, 7, 11, 15}), frozenset({7, 11}), frozenset({3, 15}))
    gates = _borrowed_output_gates(range(4), range(4, 7), masks, 256)
    circuit = CircuitIR(7, gates)
    for basis in range(128):
        expected = basis
        for wire, terms in zip((6, 5, 4), masks, strict=True):
            for term in terms:
                if basis & term == term:
                    expected ^= 1 << wire
        assert classical_apply(circuit, basis) == expected


@pytest.mark.parametrize("degree", [4, 5, 6, 7, 8])
def test_single_borrowed_bit_restores_both_control_groups(degree: int) -> None:
    # Both outputs need the high-degree term. The borrowed bit must
    # retain its arbitrary initial value through the pivot update.
    mask = (1 << degree) - 1
    terms = (frozenset({mask, 1}), frozenset({mask, 2}))
    gates = _borrowed_output_gates(range(degree), (degree, degree + 1), terms, 256)
    circuit = CircuitIR(degree + 2, gates)
    for basis in range(1 << (degree + 2)):
        high = int(basis & mask == mask)
        expected = basis ^ ((high ^ (basis & 1)) << (degree + 1))
        expected ^= (high ^ ((basis >> 1) & 1)) << degree
        assert classical_apply(circuit, basis) == expected
