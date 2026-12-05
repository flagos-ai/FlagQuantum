"""Compare nested arithmetic dependencies with frozen total-control calls."""

from collections import Counter
from hashlib import sha1
from importlib import import_module
from importlib.metadata import version
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
    import torch

    import_module("cirq")
    import_module("kickmix")
    from qualtran import DecomposeTypeError
    from qualtran.bloqs.arithmetic.comparison import LinearDepthGreaterThan
    from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value
except ModuleNotFoundError as error:
    unavailable_reference(error)

from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum.compiler.registers.arithmetic.constant_addition_component import (
    constant_addition_program,
)
from flagquantum.compiler.registers.comparison.controlled_linear_component import (
    controlled_linear_greater_program,
)
from flagquantum.compiler.registers.component_definition_match import (
    matches_component_definition,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program import verify_program_record
from flagquantum.core.ir.program.register_types import (
    signed_register_type,
    unsigned_register_type,
)
from flagquantum.dynamic import DynamicCircuit
from flagquantum.runtime.dynamic.execution import run_dynamic
from tests.unit.measurement_checks import forced_branch
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_ecc_symbolic_multiplication_window import _reachable
from tests.unit.test_multi_control_component import MeasurementSlots, atomic_leaves
from tests.unit.test_nested_controlled_constant_component import base_for_always
from tests.unit.test_register_constant_addition import reference_arithmetic_gates
from tests.unit.test_register_subtraction import assert_source

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.fixture(scope="module", autouse=True)
def frozen_sources() -> None:
    for name, digest in (
        (
            "qualtran.bloqs.arithmetic.comparison",
            "ae1f0275d081eae99fcf7786659dd33873083f18",
        ),
        (
            "qualtran.bloqs.mod_arithmetic.mod_multiplication",
            "c0242f9735bf269564c9480c14c008d5f9621fd7",
        ),
        (
            "qualtran.bloqs.mcmt.multi_control_pauli",
            "2953333a1cdd9408b03cdec844b5907af091d5a5",
        ),
        (
            "qualtran.bloqs.basic_gates.toffoli",
            "a007be2ef25aa7dc5fda4d793498041a8f6b5a48",
        ),
        ("qualtran._infra.controlled", "6fabe760e793f1b39f825d76f80e92b6e5fa5c28"),
    ):
        module = import_module(name)
        assert module.__file__ is not None
        raw = Path(module.__file__).read_bytes()
        assert sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == digest
    kickmix = import_module("kickmix")
    assert version("qualtran") == "0.7.0"
    assert kickmix.__version__ == "0.1" and hasattr(kickmix, "Simulator")


def controlled(source: Any, count: int) -> Any:
    for _ in range(count):
        source = source.controlled()
    return source


@pytest.mark.parametrize("width", (2, 3))
@pytest.mark.parametrize("signed", (False, True))
@pytest.mark.parametrize("inverse", (False, True))
@pytest.mark.parametrize("count", (2, 3))
def test_nested_comparison_available_layers_and_true_refusals(
    width: int, signed: bool, inverse: bool, count: int
) -> None:
    source = LinearDepthGreaterThan(width, signed=signed)
    source = controlled(source.adjoint() if inverse else source, count)
    record = controlled_linear_greater_program(
        width, signed=signed, adjoint=inverse, control_count=count
    )
    assert verify_program_record(record) == ()
    pairs = compare_layers(record, source, atomic_leaves(record))
    assert len(record.functions[0].blocks[0].operations) == len(
        tuple(source.decompose_bloq().iter_bloqsoqs())
    )
    declarations = [
        pairs[f.name] for f in record.functions if not f.blocks and f.name in pairs
    ]
    assert declarations
    for child in declarations:
        with pytest.raises(DecomposeTypeError, match="non-thru"):
            child.decompose_bloq()
    logical = count + 2 * width + 1
    with pytest.raises(ValueError, match="component bodies"):
        bind_register_program(
            record,
            (
                *((i,) for i in range(count)),
                tuple(range(count, count + width)),
                tuple(range(count + width, count + 2 * width)),
                (logical - 1,),
            ),
            clean=tuple(range(logical, logical + 32)),
        )


@pytest.mark.parametrize("count", (2, 3))
@pytest.mark.parametrize("signed", (False, True))
@pytest.mark.parametrize("inverse", (False, True))
def test_one_bit_comparison_full_primitives_complex_histories_and_append(
    count: int, signed: bool, inverse: bool
) -> None:
    source = LinearDepthGreaterThan(1, signed=signed)
    source = controlled(source.adjoint() if inverse else source, count)
    record = controlled_linear_greater_program(
        1, signed=signed, adjoint=inverse, control_count=count
    )
    compare_layers(record, source, atomic_leaves(record))
    logical = count + 3
    inputs = tuple((i,) for i in range(logical))
    clean = tuple(range(logical, logical + count + 1))
    bound = bind_register_program(record, inputs, clean=clean)
    ports: dict[str, tuple[int, ...]] = {
        r.name: wires
        for r, wires in zip(record.functions[0].registers or (), inputs, strict=True)
    }
    allocations = tuple(
        w for event in bound.events if event.kind == "allocate" for w in event.qubits
    )
    assert_source(
        bound.circuit.instructions,
        reference_arithmetic_gates(
            source,
            ports,
            allocations,
            MeasurementSlots(bound.circuit.instructions),
            reuse_allocations=False,
            preserve_components=True,
            keep_exchange_leaves=True,
        ),
    )
    counts = Counter(g.name for g in bound.circuit.instructions)
    model = get_cost_value(source, QECGatesCost())
    assert counts["measure"] == model.measurement
    assert counts["t"] + counts["tdg"] + 4 * counts["ccx"] == model.total_t_count()
    physical = bound.circuit.n_wires
    work = physical - logical
    assert physical == get_cost_value(source, QubitCount())
    matrix = torch.as_tensor(
        np.asarray(source.tensor_contract()), dtype=torch.complex128
    )
    values = torch.arange(1, (1 << logical) + 1, dtype=torch.float64)
    amplitudes = torch.complex(values, 3 - 2 * values)
    amplitudes /= amplitudes.norm()
    initial = torch.zeros(1 << physical, dtype=torch.complex128)
    expected = torch.zeros_like(initial)
    initial[:: 1 << work] = amplitudes
    expected[:: 1 << work] = matrix @ amplitudes
    measured = counts["measure"]
    for history in product((0, 1), repeat=measured):
        torch.testing.assert_close(
            forced_branch(initial, bound.circuit.instructions, history),
            expected / 2 ** (measured / 2),
            rtol=0,
            atol=3e-12,
        )
    circuit = DynamicCircuit(physical, inputs=initial, dtype=torch.complex128)
    circuit.append(FieldOperation(physical, bound.circuit.instructions))
    result = run_dynamic(circuit, shots=2, seed=19, strategy="trajectory")
    torch.testing.assert_close(
        result.final_states.reshape(2, -1), expected.expand(2, -1), rtol=0, atol=3e-12
    )


@pytest.mark.parametrize("count", (2, 3))
@pytest.mark.parametrize("inverse", (False, True))
@pytest.mark.parametrize("montgomery", (False, True))
def test_doubling_complete_available_graph(
    count: int, inverse: bool, montgomery: bool
) -> None:
    from qualtran import QMontgomeryUInt, QUInt
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import ModDbl

    from flagquantum.compiler.registers.modular.controlled_doubling_component import (
        controlled_modular_doubling_program,
    )
    from flagquantum.core.ir.program.register_types import montgomery_register_type

    width, modulus = (3, 7) if montgomery else (2, 3)
    dtype = (
        montgomery_register_type(width) if montgomery else unsigned_register_type(width)
    )
    source = ModDbl(QMontgomeryUInt(width) if montgomery else QUInt(width), modulus)
    source = controlled(source.adjoint() if inverse else source, count)
    record = controlled_modular_doubling_program(
        dtype, modulus, adjoint=inverse, control_count=count
    )
    assert verify_program_record(record) == ()
    record = _reachable(record, record.functions[0].name)
    leaves = atomic_leaves(record)
    for function in record.functions:
        if "constant_always" in function.name:
            candidates = (
                signed_register_type(width + 2),
                unsigned_register_type(width + 1),
            )
            assert any(
                matches_component_definition(
                    record,
                    function.name,
                    base_for_always(constant_addition_program(t, 0, adjoint=inverse)),
                )
                for t in candidates
            )
            leaves.add(function.name)
    pairs = compare_layers(record, source, leaves)
    assert pairs and len(record.functions[0].blocks[0].operations) == 15


@pytest.mark.parametrize("count", (2, 3))
@pytest.mark.parametrize("inverse", (False, True))
@pytest.mark.parametrize("depth", (0, 1))
@pytest.mark.parametrize("symbolic", (False, True))
def test_doubling_constructor_transport(
    count: int, inverse: bool, depth: int, symbolic: bool
) -> None:
    import sys
    from unittest.mock import patch

    import sympy
    from qualtran import QUInt
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import ModDbl

    from flagquantum.compiler.formats.legacy_component_library import (
        deserialize_component_library,
        serialize_component_library,
    )
    from flagquantum.compiler.formats.legacy_component_resolution import (
        resolve_component_program,
    )
    from flagquantum.compiler.formats.legacy_modular_multiplication_factories import (
        modular_multiplication_factories,
    )
    from flagquantum.compiler.formats.legacy_symbolic_modular_controls import (
        symbolic_controlled_modular_doubling_program,
    )
    from flagquantum.compiler.registers.modular.controlled_doubling_component import (
        controlled_modular_doubling_program,
    )
    from tests.unit.test_legacy_arithmetic_factories import _library

    modulus = sympy.Symbol("p") if symbolic else 3
    source = ModDbl(QUInt(2), modulus)
    source = controlled(source.adjoint() if inverse else source, count)
    encoded = serialize_component_library(_library(source, depth))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    record = resolve_component_program(library, 0, modular_multiplication_factories())
    expected = (
        symbolic_controlled_modular_doubling_program
        if symbolic
        else controlled_modular_doubling_program
    )(unsigned_register_type(2), modulus, adjoint=inverse, control_count=count)
    assert matches_component_definition(record, record.functions[0].name, expected)
    calls = record.functions[0].blocks[0].operations
    compare_layers(record, source, {op.callee for op in calls if op.callee is not None})
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        assert (
            resolve_component_program(library, 0, modular_multiplication_factories())
            == record
        )


@pytest.mark.parametrize("count", (2, 3))
@pytest.mark.parametrize("inverse", (False, True))
def test_doubling_literal_gate_stream_all_histories(count: int, inverse: bool) -> None:
    from qualtran import QUInt
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import ModDbl

    from flagquantum.compiler.registers.modular.controlled_doubling_component import (
        controlled_modular_doubling_program,
    )
    from tests.unit.measurement_checks import certified_and_monomial_map
    from tests.unit.sparse_register_execution import execute_sparse_register

    source = ModDbl(QUInt(2), 3)
    source = controlled(source.adjoint() if inverse else source, count)
    record = controlled_modular_doubling_program(
        unsigned_register_type(2), 3, adjoint=inverse, control_count=count
    )
    logical = count + 2
    inputs = (*((i,) for i in range(count)), (count, count + 1))
    bound = bind_register_program(
        record,
        inputs,
        clean=tuple(range(logical, logical + 16)),
        input_ownership=((count, False), (count + 1, False)),
        allow_workspace_outputs=True,
    )
    # Observe primitive owners in their actual local ports after full graph
    # comparison. A flattened physical-qid stream cannot express nested source
    # RIGHT-output replacement allocations across the caller's reused pool.
    composed_counts = _assert_doubling_source_composition(record, source)
    assert composed_counts == Counter(g.name for g in bound.circuit.instructions)
    counts = Counter(g.name for g in bound.circuit.instructions)
    model = get_cost_value(source, QECGatesCost())
    assert counts["measure"] == model.measurement
    assert counts["t"] + counts["tdg"] + 4 * counts["ccx"] == model.total_t_count()

    def pack(words: tuple[int, ...], layout: tuple[tuple[int, ...], ...]) -> int:
        return sum(
            ((word >> (len(wires) - index - 1)) & 1)
            << (bound.circuit.n_wires - wire - 1)
            for word, wires in zip(words, layout, strict=True)
            for index, wire in enumerate(wires)
        )

    # The source's full composite tensor independently exposes its inactive
    # layout defect; unsafe clean-release sectors are not a promised unitary.
    literal = torch.as_tensor(
        np.asarray(source.decompose_bloq().tensor_contract()), dtype=torch.complex128
    )
    if not inverse:
        assert literal[2, 1] == 1 and torch.count_nonzero(literal[:, 2]) == 0
    else:
        assert literal[1, 2] == 1 and torch.count_nonzero(literal[:, 1]) == 0

    # Include every inactive zero and the complete active residue sector.
    words = [(*controls, 0) for controls in product((0, 1), repeat=count)]
    words.extend([(*(1 for _ in range(count)), value) for value in (1, 2)])
    basis = [pack(word, inputs) for word in words]
    bits = tuple(
        tuple(
            (value >> (bound.circuit.n_wires - wire - 1)) & 1
            for wire in range(bound.circuit.n_wires)
        )
        for value in basis
    )
    images, phases, measured = certified_and_monomial_map(
        bound.circuit.instructions, bits
    )
    assert measured == counts["measure"]
    torch.testing.assert_close(phases, torch.ones_like(phases), rtol=0, atol=1e-14)
    expected_basis = [
        pack((*word[:-1], 2 * word[-1] % 3), bound.outputs) for word in words
    ]
    actual_basis = [
        sum(bit << (bound.circuit.n_wires - i - 1) for i, bit in enumerate(image))
        for image in images
    ]
    assert actual_basis == expected_basis
    for input_basis, image, phase in zip(basis, images, phases, strict=True):
        column = input_basis >> (bound.circuit.n_wires - logical)
        row = 0
        for word in bound.outputs:
            for wire in word:
                row = (row << 1) | image[wire]
        projected = torch.zeros(1 << logical, dtype=torch.complex128)
        projected[row] = phase
        torch.testing.assert_close(projected, literal[:, column], rtol=0, atol=3e-12)
    if not inverse:
        # Inactive x=2 releases a dirty high input before later scratch reuse.
        # The original tensor projects this column to zero; the physical
        # all-history certificate must refuse the violated clean precondition.
        invalid = pack((*(0 for _ in range(count)), 2), inputs)
        invalid_bits = (
            tuple(
                (invalid >> (bound.circuit.n_wires - wire - 1)) & 1
                for wire in range(bound.circuit.n_wires)
            ),
        )
        with pytest.raises(AssertionError):
            certified_and_monomial_map(bound.circuit.instructions, invalid_bits)

    # The certificate checks exact compute/erase blocks and their Boolean
    # phase invariants, proving this map for every raw outcome history.
    weights = tuple(complex(i + 1, 3 - 2 * i) for i in range(len(words)))
    norm = sum(abs(weight) ** 2 for weight in weights) ** 0.5
    before = {
        value: weight / norm for value, weight in zip(basis, weights, strict=True)
    }
    expected = {
        value: weight / norm
        for value, weight in zip(expected_basis, weights, strict=True)
    }
    for seed in (0, 19):
        actual = execute_sparse_register(bound.circuit, before, seed=seed)
        assert all(
            abs(amplitude) < 1e-14
            for basis, amplitude in actual.items()
            if basis not in expected
        )
        for output_basis in set(actual) | set(expected):
            assert actual.get(output_basis, 0) == pytest.approx(
                expected.get(output_basis, 0), abs=3e-12
            )


def _assert_doubling_source_composition(record: Any, source: Any) -> Counter[str]:
    from flagquantum.core.ir.program.signatures import Signature

    record = _reachable(record, record.functions[0].name)
    terminals = atomic_leaves(record)
    for function in record.functions:
        if "constant_always" in function.name:
            terminals.add(function.name)
    pairs = compare_layers(record, source, terminals)
    functions = {function.name: function for function in record.functions}
    observed: dict[Any, tuple[str, Counter[str]]] = {}
    leaf_costs: dict[str, Counter[str]] = {}
    for name, child in pairs.items():
        if name not in terminals:
            continue
        function = functions[name]
        if child in observed:
            first, costs = observed[child]
            assert matches_component_definition(record, name, _reachable(record, first))
            leaf_costs[name] = costs
            continue
        assert function.registers is not None
        inputs = []
        ports: dict[str, tuple[int, ...]] = {}
        offset = 0
        for register in Signature(function.registers).lefts():
            wires: list[int] = []
            for _ in register.all_idxs():
                word = tuple(range(offset, offset + int(register.bitsize)))
                inputs.append(word)
                wires.extend(word)
                offset += len(word)
            ports[register.name] = tuple(wires)
        local = bind_register_program(
            _reachable(record, name),
            tuple(inputs),
            entry=name,
            clean=tuple(range(offset, offset + 24)),
            input_ownership=tuple((i, False) for i in range(offset)),
            allow_workspace_outputs=True,
        )
        allocations = tuple(
            wire
            for event in local.events
            if event.kind == "allocate"
            for wire in event.qubits
        )
        output_ports: dict[str, tuple[int, ...]] = {}
        # Reassemble named array outputs from the flattened binding contract.
        outputs = iter(local.outputs)
        for register in Signature(function.registers).rights():
            output_ports[register.name] = tuple(
                wire for _ in register.all_idxs() for wire in next(outputs)
            )
        from qualtran.bloqs.bookkeeping._bookkeeping_bloq import _BookkeepingBloq

        if isinstance(child, _BookkeepingBloq):
            cirq = import_module("cirq")

            class Manager:
                def __init__(self, wires: tuple[int, ...]) -> None:
                    self.available = iter(wires)
                    self.qubit = import_module("cirq").LineQubit

                def qalloc(self, n: int, dim: int = 2) -> list[Any]:
                    assert dim == 2
                    return [self.qubit(next(self.available)) for _ in range(n)]

                def qfree(self, qubits: list[Any]) -> None:
                    pass

            quregs = {
                register.name: np.asarray(
                    [cirq.LineQubit(wire) for wire in ports[register.name]]
                ).reshape((*register.shape, int(register.bitsize)))
                for register in child.signature.lefts()
            }
            operation, result = child.as_cirq_op(Manager(allocations), **quregs)
            assert operation is None and not local.circuit.instructions
            assert {
                key: tuple(qubit.x for qubit in np.asarray(value).flat)
                for key, value in result.items()
            } == output_ports
        else:
            assert_source(
                local.circuit.instructions,
                reference_arithmetic_gates(
                    child.as_composite_bloq().flatten(),
                    ports,
                    allocations,
                    MeasurementSlots(local.circuit.instructions),
                    expected_outputs=output_ports,
                    reuse_allocations=False,
                    preserve_components=True,
                    keep_exchange_leaves=True,
                ),
            )
        costs = Counter(g.name for g in local.circuit.instructions)
        leaf_costs[name] = costs
        observed[child] = name, costs
    from flagquantum.compiler._component_trace.program_call_graph import (
        program_component_call_graph,
    )

    graph = program_component_call_graph(record, keep=terminals.__contains__)
    total: Counter[str] = Counter()
    for name, multiplicity in graph.leaf_counts.items():
        total.update(
            {gate: multiplicity * count for gate, count in leaf_costs[name].items()}
        )
    return total


@pytest.mark.parametrize("count", (2, 3))
@pytest.mark.parametrize("cv", (0, 1))
@pytest.mark.parametrize("inverse", (False, True))
@pytest.mark.parametrize("kind", ("uint", "montgomery"))
def test_existing_control_comparison_additional_layers(
    kind: str, inverse: bool, cv: int, count: int
) -> None:
    from qualtran import QMontgomeryUInt, QUInt
    from qualtran.bloqs.arithmetic.comparison import CLinearDepthGreaterThan

    from flagquantum.compiler.registers.comparison.controlled_linear_component import (
        nested_controlled_greater_program,
    )
    from flagquantum.core.ir.program.register_types import montgomery_register_type

    dtype = (
        unsigned_register_type(2) if kind == "uint" else montgomery_register_type(2, 3)
    )
    source_dtype = QUInt(2) if kind == "uint" else QMontgomeryUInt(2, 3)
    source = CLinearDepthGreaterThan(source_dtype, cv=cv)
    source = controlled(source.adjoint() if inverse else source, count)
    record = nested_controlled_greater_program(
        dtype, control_value=cv, adjoint=inverse, control_count=count
    )
    pairs = compare_layers(record, source, atomic_leaves(record))
    assert len(record.functions[0].blocks[0].operations) == len(
        tuple(source.decompose_bloq().iter_bloqsoqs())
    )
    functions = {function.name: function for function in record.functions}
    declared = [child for name, child in pairs.items() if not functions[name].blocks]
    assert len(declared) == 2
    for child in declared:
        with pytest.raises(DecomposeTypeError, match="non-thru"):
            child.decompose_bloq()
