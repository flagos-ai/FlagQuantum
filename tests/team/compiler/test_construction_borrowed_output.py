"""Exact low-space product synthesis, including nonzero and entangled output bits."""

from itertools import product

import pytest
import torch

import flagquantum as fq
from benchmarks.synthesis.verification import classical_apply, encode
from flagquantum import synth
from flagquantum.compiler.construction.codegen.boolean import (
    BooleanCandidateError,
    lower_boolean_value,
)
from flagquantum.compiler.frontends.python.python import capture
from flagquantum.synth import Output, QNum, allocate, hadamard_transform, qfunc

pytestmark = pytest.mark.unit


def polynomial(a: int, b: int) -> int:
    return (a + 1) * (a + b) + 3


def test_complete_permutation_on_permuted_wires() -> None:
    graph = capture(polynomial, {"a": 2, "b": 2})
    a, b = graph.body.blocks[0].arguments
    wires = ((5, 1), (2, 6), (0, 4, 8, 3, 7))
    candidate = lower_boolean_value(
        (graph,),
        {a.id: wires[0], b.id: wires[1]},
        wires[2],
        entry=graph.name,
        n_qubits=9,
        _borrow_output=True,
    )
    assert not candidate.workspace
    index = torch.arange(512, dtype=torch.float64)
    state = torch.complex(index - 203, index % 17)
    expected = torch.zeros_like(state)
    for x, y, z in product(range(4), range(4), range(32)):
        initial = encode((x, y, z), wires)
        final = encode((x, y, z ^ polynomial(x, y)), wires)
        assert classical_apply(candidate.circuit, initial) == final
        # The basis interpreter uses wire zero as LSB. State tensors use
        # wire zero as the first (most significant) axis.
        source_index = int(f"{initial:09b}"[::-1], 2)
        target_index = int(f"{final:09b}"[::-1], 2)
        expected[target_index] = state[source_index]
    norm = state.norm()
    result = fq.Circuit.from_ir(
        candidate.circuit, inputs=state / norm, dtype=torch.complex128
    ).state()
    torch.testing.assert_close(result.flatten(), expected / norm, atol=1e-12, rtol=0)


def test_borrowing_does_not_bypass_construction_limits() -> None:
    for width in (2, 5):
        graph = capture(polynomial, {"a": width, "b": width})
        a, b = graph.body.blocks[0].arguments
        start = 2 * width
        size = polynomial(2**width - 1, 2**width - 1).bit_length()
        with pytest.raises(BooleanCandidateError) as caught:
            lower_boolean_value(
                (graph,),
                {a.id: tuple(range(width)), b.id: tuple(range(width, start))},
                tuple(range(start, start + size)),
                entry=graph.name,
                n_qubits=start + size,
                _borrow_output=True,
                max_operations=1,
            )
        assert caught.value.exhausted == (width == 2)


@qfunc
def shared_product(x: Output[QNum], y: Output[QNum], z: Output[QNum]) -> None:
    allocate(3, x)
    allocate(3, y)
    hadamard_transform(x)
    hadamard_transform(y)
    z |= (x + y) * (x + y + 1)


def test_full_state_uses_only_declared_registers_and_honors_limits() -> None:
    program = synth.synthesize(shared_product, max_workspace=0, max_qubits=14)
    assert program.report["workspace_qubits"] == 0
    assert program.circuit.n_wires == 14
    actual = fq.run(program).statevector().flatten()
    expected = torch.zeros_like(actual)
    for x, y in product(range(8), repeat=2):
        expected[(x << 11) | (y << 8) | ((x + y) ** 2 + x + y)] = 1 / 8
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    with pytest.raises(synth.SynthesisError):
        synth.synthesize(shared_product, max_qubits=13)
    with pytest.raises(synth.SynthesisError):
        synth.synthesize(
            shared_product,
            max_workspace=0,
            max_operations=len(program.circuit.instructions) - 1,
        )


@qfunc
def quotient(x: Output[QNum], y: Output[QNum], z: Output[QNum]) -> None:
    allocate(2, x)
    allocate(3, y)
    z |= (x * x + x + 2) // (y + 5)


@qfunc
def residue(x: Output[QNum], y: Output[QNum], z: Output[QNum]) -> None:
    allocate(3, x)
    allocate(3, y)
    z |= (7 * x + 4 * y + 6) % (y + 7)


@qfunc
def choice(x: Output[QNum], y: Output[QNum], z: Output[QNum]) -> None:
    allocate(2, x)
    allocate(3, y)
    z |= 7 * x + 7 if 6 * x + y >= 17 else y + 7


@pytest.mark.parametrize(
    "function, oracle",
    [
        (quotient, lambda x, y: (x * x + x + 2) // (y + 5)),
        (residue, lambda x, y: (7 * x + 4 * y + 6) % (y + 7)),
        (choice, lambda x, y: 7 * x + 7 if 6 * x + y >= 17 else y + 7),
    ],
)
def test_zero_workspace_selection_preserves_xor(function, oracle) -> None:
    program = synth.synthesize(function, max_workspace=0)
    registers = tuple(program.registers[name] for name in ("x", "y", "z"))
    assert program.circuit.n_wires == sum(map(len, registers))
    assert program.report["workspace_qubits"] == 0
    for x, y, z in product(*(range(1 << len(reg)) for reg in registers)):
        initial = encode((x, y, z), registers)
        expected = encode((x, y, z ^ oracle(x, y)), registers)
        assert classical_apply(program.circuit, initial) == expected


@qfunc
def weighted_sum_product(x: Output[QNum], y: Output[QNum], z: Output[QNum]) -> None:
    allocate(3, x)
    allocate(2, y)
    z |= (x + 7) * (y + 6) + 7 * x


def test_compare_fitting_zero_workspace_schedules() -> None:
    program = synth.synthesize(weighted_sum_product, max_workspace=0)
    assert program.circuit.n_wires == 13
    gates = program.circuit.instructions
    assert sum(6 if g.name == "ccx" else int(g.name == "cx") for g in gates) <= 429
