"""Check the signed SELECT against an independent logical reference."""

from dataclasses import replace
from itertools import product

import pytest
import torch

from examples.circuits.controlled_select_levels import op
from flagquantum import Circuit
from flagquantum.algorithms.primitives.multiplexers import SelectedMajoranaFermion
from flagquantum.compiler.resource_analysis.call_graph import summarize_components
from flagquantum.compiler.resource_analysis.component_ranges import component_trace
from flagquantum.core.ir import CircuitIR, Instruction
from tests.unit.measurement_checks import forced_branch

pytestmark = pytest.mark.unit


def test_exact_emission_and_nested_accounting() -> None:
    ir = Circuit(12).append(op).to_ir()
    left, right = (
        SelectedMajoranaFermion.make_bounded_on(
            selection=(orbital, 4),
            target=(5, 6, 7, 8),
            control=(0,),
            target_gate=pauli,
            workspace=(9, 10, 11),
            classical_bits=(0, 1),
        ).emit()
        for orbital, pauli in ((2, "Y"), (3, "X"))
    )
    first, *tail = ir.instructions
    assert replace(first, metadata={}) == left[0]
    assert tuple(tail) == (
        *left[1:],
        Instruction("s", (0,)),
        Instruction("z", (1,)),
        *right,
    )
    trace = component_trace(ir)
    (root,) = trace.calls
    assert (root.name, root.start, root.stop) == ("ControlledSelect", 0, 148)
    assert [(c.name, c.start, c.stop) for c in root.children] == [
        ("MajoranaY", 0, 73),
        ("S", 73, 74),
        ("Z", 74, 75),
        ("MajoranaX", 75, 148),
    ]
    _, counts = summarize_components(ir, trace)
    assert sum(counts.values()) == len(ir.instructions)
    assert (
        sum(n for (_, gate, active), n in counts.items() if gate == "cz" and active)
        == 6
    )


def test_coherent_state_and_clean_workspace_on_all_histories() -> None:
    data = torch.randn(
        512, generator=torch.Generator().manual_seed(13), dtype=torch.complex128
    )
    data /= data.norm()
    expected = torch.zeros(4096, dtype=data.dtype)
    for basis in range(512):
        sign = (-1) ** ((basis >> 7) & 1)
        output = basis
        if basis >= 256:
            spin = (basis >> 4) & 1
            for orbital, pauli in ((6, "Y"), (5, "X")):
                target = 2 * ((basis >> orbital) & 1) + spin
                sign *= (-1) ** ((output & 15) >> (4 - target)).bit_count()
                if pauli == "Y":
                    sign *= -((-1) ** ((output >> (3 - target)) & 1))
                output ^= 1 << (3 - target)
        expected[output << 3] = sign * data[basis] / 8
    state = torch.zeros_like(expected)
    state[::8] = data
    gates = Circuit(12).append(op).to_ir().instructions
    for bits in product((0, 1), repeat=6):
        torch.testing.assert_close(
            forced_branch(state, gates, bits), expected, atol=2e-12, rtol=0
        )


def test_remap_prefix_repetition_and_failed_append() -> None:
    part = Circuit(12).append(op)
    circuit = Circuit(13).h(0).compose(part, qubits=tuple(range(1, 13))).append(op)
    ir = circuit.to_ir()
    restored = CircuitIR.from_json(ir.to_json())
    assert restored == ir
    assert [(call.start, call.stop) for call in component_trace(restored).calls] == [
        (1, 149),
        (149, 297),
    ]
    for invalid in (
        replace(op, q=(2,)),
        replace(op, workspace=(9,)),
        replace(op, target=(5, 6, 7)),
    ):
        with pytest.raises(ValueError):
            circuit.append(invalid)
        assert circuit.to_ir() == ir


def test_dynamic_execution_after_drawing() -> None:
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.experimental.dynamic import run_dynamic

    inputs = torch.zeros((2, 4096), dtype=torch.complex64)
    inputs[0, 0] = inputs[1, 2048] = 1
    circuit = DynamicCircuit(12, bsz=2, inputs=inputs)
    circuit.append(op)
    circuit.draw(format="latex", level="register")
    result = run_dynamic(circuit, shots=4, seed=3)
    expected = inputs.clone()
    expected[1] *= -1
    torch.testing.assert_close(
        result.final_states,
        expected[:, None].expand_as(result.final_states),
        atol=2e-6,
        rtol=1e-5,
    )
