"""Whole classical-vector source audit, including failure side effects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
except ModuleNotFoundError as _reference_import_error:
    unavailable_reference(_reference_import_error)
import pytest

from flagquantum.compiler.registers.component_basis_vectors import (
    integer_basis_function,
)
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.component_classical_vectors import (
    _add_classical_bras,
    _add_classical_kets,
    flank_component_with_classical_vectors,
)
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.types.registers import Register, RegisterSide, RegisterType
from flagquantum.core.types.signatures import Signature

if TYPE_CHECKING:
    from qualtran.simulation.classical_sim import ClassicalValT

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("shape", [(2,), (1, 2), (0,), (2, 0)])
@pytest.mark.parametrize("missing", [False, True])
def test_array_effect_refusal_precedes_definition_consumption_even_when_empty(
    shape: tuple[int, ...], missing: bool
) -> None:
    from qualtran._infra.composite_bloq import BloqBuilder
    from qualtran._infra.data_types import QBit
    from qualtran._infra.registers import Register as SourceRegister
    from qualtran.bloqs.basic_gates.z_basis import IntState
    from qualtran.simulation.xcheck_classical_quimb import (
        _add_classical_bras as source_bras,
    )

    source = BloqBuilder()
    word = source.add(IntState(0, 1))
    native = ComponentProgramBuilder(
        Signature([Register("val", RegisterType("bit", 1), side=RegisterSide.RIGHT)]),
        (integer_basis_function("zero", RegisterType("bit", 1), 0),),
    )
    binding = native.call_dict("zero", {})["val"]
    error = KeyError if missing else ValueError
    with pytest.raises(error):
        source_bras(
            source,
            [SourceRegister("x", QBit(), shape)],
            {"x": np.zeros(shape, dtype=int)},
            {} if missing else {"x": word},
        )
    with pytest.raises(error):
        _add_classical_bras(
            native,
            [Register("x", RegisterType("bit", 1), shape)],
            {"x": np.zeros(shape, dtype=int)},
            {} if missing else {"x": binding},
            "test_",
        )
    # The scalar is still live and no effect was added/defined. Source and
    # native both allow returning that very same word after the error.
    src = source.finalize(val=word)
    record = native.finalize({"val": binding})
    assert len(src.bloq_instances) == 1
    assert [f.name for f in record.functions] == ["main", "zero"]
    assert len(record.functions[0].blocks[0].operations) == 1


@pytest.mark.parametrize("direction", ["ket", "bra"])
@pytest.mark.parametrize("shape", [(2,), (1, 2)])
def test_short_value_array_preserves_successful_prefix(
    direction: str, shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from qualtran._infra.composite_bloq import BloqBuilder
    from qualtran._infra.data_types import QBit
    from qualtran._infra.registers import Register as SourceRegister
    from qualtran.bloqs.basic_gates.z_basis import IntEffect, IntState
    from qualtran.simulation.xcheck_classical_quimb import (
        _add_classical_bras as source_bras,
    )
    from qualtran.simulation.xcheck_classical_quimb import (
        _add_classical_kets as source_kets,
    )

    import flagquantum.compiler.registers.component_classical_vectors as module

    events: dict[str, list[tuple[int, bool]]] = {"source": [], "native": []}
    source_add = BloqBuilder.add

    def observe_source(self: Any, bloq: Any, **bindings: Any) -> Any:
        result = source_add(self, bloq, **bindings)
        if isinstance(bloq, (IntState, IntEffect)):
            events["source"].append((int(bloq.val), isinstance(bloq, IntState)))
        return result

    factory = integer_basis_function

    def observe_native(
        name: str, dtype: RegisterType, value: int, *, state: bool = True
    ) -> Any:
        result = factory(name, dtype, value, state=state)
        events["native"].append((value, state))
        return result

    source = BloqBuilder()
    native = ComponentProgramBuilder(Signature(()))
    source_words = np.empty(shape, dtype=object)
    native_words = np.empty(shape, dtype=object)
    if direction == "bra":
        for i, index in enumerate(np.ndindex(shape)):
            source_words[index] = source.add(IntState(0, 1))
            native.define(integer_basis_function(f"zero{i}", RegisterType("bit", 1), 0))
            native_words[index] = native.call_dict(f"zero{i}", {})["val"]
    short = np.zeros((1,) if shape == (2,) else (1, 1), dtype=int)
    sr = SourceRegister("x", QBit(), shape)
    nr = Register("x", RegisterType("bit", 1), shape)
    with monkeypatch.context() as patch:
        patch.setattr(BloqBuilder, "add", observe_source)
        patch.setattr(module, "integer_basis_function", observe_native)
        with pytest.raises(IndexError):
            if direction == "ket":
                source_kets(source, [sr], {"x": short})
            else:
                source_bras(source, [sr], {"x": short}, {"x": source_words})
        with pytest.raises(IndexError):
            if direction == "ket":
                _add_classical_kets(native, [nr], {"x": short}, "test_")
            else:
                _add_classical_bras(
                    native, [nr], {"x": short}, {"x": native_words}, "test_"
                )
    assert events["source"] == events["native"] == [(0, direction == "ket")]
    # Failure on the second value must not undo the first successful call.


def identity(shape: tuple[int, ...]) -> tuple[ProgramRecord, Any]:
    from qualtran._infra.bloq import Bloq
    from qualtran._infra.data_types import QBit
    from qualtran._infra.registers import Register as SourceRegister
    from qualtran._infra.registers import Signature as SourceSignature

    native = ComponentProgramBuilder(
        Signature([Register("x", RegisterType("bit", 1), shape)])
    )
    record = native.finalize(native.inputs)
    source: Any = type(
        "VectorAuditIdentity",
        (Bloq,),
        {
            "signature": property(
                lambda self: SourceSignature([SourceRegister("x", QBit(), shape)])
            ),
            "on_classical_vals": lambda self, **values: values,
        },
    )()
    return record, source


@pytest.mark.parametrize("shape", [(), (2,), (1, 2), (0,)])
@pytest.mark.parametrize("explicit", [False, True])
def test_complete_wrapper_closed_call_order_and_evaluator_identity(
    shape: tuple[int, ...], explicit: bool
) -> None:
    from qualtran.bloqs.basic_gates.z_basis import IntEffect, IntState
    from qualtran.simulation.xcheck_classical_quimb import flank_with_classical_vectors

    from flagquantum.compiler.registers.component_basis_vectors import (
        integer_basis_function_data,
    )

    record, source = identity(shape)
    inputs: dict[str, ClassicalValT] = {
        "x": np.zeros(shape, dtype=int) if shape else np.int64(0)
    }
    seen: list[object] = []

    def evaluate(values: Any) -> Any:
        seen.append(values)
        return values

    actual = flank_component_with_classical_vectors(
        record, inputs, inputs if explicit else None, evaluate=evaluate
    )
    if shape == (0,) and not explicit:
        with pytest.raises(KeyError, match="RightDangle"):
            flank_with_classical_vectors(source, inputs)
        assert len(actual.functions[0].blocks[0].operations) == 1
        assert actual.functions[0].registers == ()
        return
    original = flank_with_classical_vectors(
        source, inputs, inputs if explicit else None
    )
    assert (not seen) if explicit else (len(seen) == 1 and seen[0] is inputs)
    definitions = {f.name: f for f in actual.functions}
    kinds = []
    for call in actual.functions[0].blocks[0].operations:
        function = definitions[call.callee or ""]
        value = integer_basis_function_data(function)
        kinds.append("child" if value is None else "state" if value[1] else "effect")
    source_kinds = [
        (
            "state"
            if isinstance(i.bloq, IntState)
            else "effect" if isinstance(i.bloq, IntEffect) else "child"
        )
        for i, _, _ in original.iter_bloqsoqs()
    ]
    assert kinds == source_kinds
    assert actual.functions[0].registers == ()


@pytest.mark.parametrize(
    "case", ["float", "symbolic_value", "zero_width", "symbolic_width"]
)
def test_source_constructor_acceptance_is_not_native_executable_admission(
    case: str,
) -> None:
    import sympy
    from qualtran._infra.composite_bloq import BloqBuilder
    from qualtran._infra.data_types import QUInt
    from qualtran._infra.registers import Register as SourceRegister
    from qualtran.simulation.xcheck_classical_quimb import (
        _add_classical_kets as source_kets,
    )

    width: Any = 1
    value: Any = 0
    if case == "float":
        value = 0.5
    elif case == "symbolic_value":
        value = sympy.Symbol("v", integer=True)
    elif case == "zero_width":
        width = 0
    else:
        width = sympy.Symbol("n", integer=True, positive=True)
    source = BloqBuilder()
    result = source_kets(source, [SourceRegister("x", QUInt(width))], {"x": value})
    assert set(result) == {"x"}
    # This checks constructor acceptance only: the upstream graph is neither
    # contracted nor claimed executable for these values or widths.
    native = ComponentProgramBuilder(
        Signature(
            (Register("x", RegisterType("uint", width), side=RegisterSide.RIGHT),)
        )
    )
    bindings = _add_classical_kets(
        native, [Register("x", RegisterType("uint", width))], {"x": value}, "test_"
    )
    assert set(bindings) == {"x"}
    leaf = native.finalize({"x": bindings["x"]})
    assert leaf.functions[-1].basis_vector is not None
    assert leaf.functions[-1].basis_vector.value == value


@pytest.mark.parametrize(
    "value,width,accepted",
    [
        (-1, 3, False),
        (8, 3, False),
        (-0.5, 3, False),
        (4.0, 2, False),
        (1, 0, False),
        ("symbolic_overflow", 3, True),
        ("symbolic_width", 3, True),
    ],
)
def test_basis_value_range_matches_source_constructor_boundary(
    value: int | float | str, width: int, accepted: bool
) -> None:
    import sympy
    from qualtran._infra.composite_bloq import BloqBuilder
    from qualtran._infra.data_types import QUInt
    from qualtran._infra.registers import Register as SourceRegister
    from qualtran.simulation.xcheck_classical_quimb import (
        _add_classical_kets as source_kets,
    )

    resolved_value: int | float | sympy.Expr
    resolved_width: int | sympy.Expr = width
    if value == "symbolic_overflow":
        resolved_value = sympy.Integer(8)
    elif value == "symbolic_width":
        resolved_width = sympy.Integer(width)
        resolved_value = -1
    else:
        assert isinstance(value, (int, float))
        resolved_value = value
    source = BloqBuilder()
    native = ComponentProgramBuilder(Signature(()))
    source_register = SourceRegister("x", QUInt(resolved_width))
    native_register = Register("x", RegisterType("uint", resolved_width))
    values = {"x": resolved_value}
    if accepted:
        assert set(source_kets(source, [source_register], values)) == {"x"}
        assert set(
            _add_classical_kets(native, [native_register], values, "range_")
        ) == {"x"}
    else:
        with pytest.raises(ValueError):
            source_kets(source, [source_register], values)
        with pytest.raises(ValueError):
            _add_classical_kets(native, [native_register], values, "range_")


@pytest.mark.parametrize("value", [False, True])
def test_numpy_boolean_vectors_match_source_execution_and_owned_cleanup(
    value: bool,
) -> None:
    import torch
    from qualtran.bloqs.basic_gates import XGate
    from qualtran.resource_counting import QECGatesCost, get_cost_value
    from qualtran.simulation.xcheck_classical_quimb import flank_with_classical_vectors

    import flagquantum as fq
    from examples.algorithms.binary_field_arithmetic import FieldOperation
    from flagquantum.compiler.registers.component_gate_function import bit_gate_function
    from flagquantum.compiler.registers.layout.register_binding import (
        bind_register_program,
    )
    from flagquantum.core.ir import CircuitIR, Instruction

    signature = Signature([Register("q", RegisterType("bit", 1))])
    leaf = bit_gate_function(
        "flip", tuple(signature), CircuitIR(1, (Instruction("x", (0,)),))
    )
    builder = ComponentProgramBuilder(signature, (leaf,))
    record = builder.finalize(builder.call_dict("flip", builder.inputs))
    inputs = {"q": np.bool_(value)}
    outputs = {"q": np.bool_(not value)}
    native = flank_component_with_classical_vectors(record, inputs, outputs)
    assert native == flank_component_with_classical_vectors(
        record, {"q": int(value)}, {"q": int(not value)}
    )
    source_inputs: dict[str, Any] = inputs
    source_outputs: dict[str, Any] = outputs
    source = flank_with_classical_vectors(XGate(), source_inputs, source_outputs)
    np.testing.assert_allclose(source.tensor_contract(), 1, atol=1e-15, rtol=0)
    bound = bind_register_program(native, (), entry="classical_vectors", clean=(0,))
    assert [op.name for op in bound.circuit.instructions] == ["x", "x"]
    assert bound.outputs == () and all(not event.dirty for event in bound.events)
    initial = torch.tensor([1j, 2 - 3j, 0, 0], dtype=torch.complex128)
    initial /= initial.norm()
    actual = (
        fq.Circuit(2, inputs=initial, dtype=torch.complex128)
        .append(FieldOperation(2, bound.circuit.instructions))
        .state()
        .flatten()
    )
    torch.testing.assert_close(actual, initial, atol=1e-15, rtol=0)
    assert torch.count_nonzero(actual[2:]) == 0
    model = get_cost_value(source, QECGatesCost())
    assert model.clifford == 3 and model.total_t_count() == 0
