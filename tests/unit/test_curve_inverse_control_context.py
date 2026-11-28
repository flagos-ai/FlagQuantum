"""Source-ordered inverse controls retain constructor context and true leaves."""

import sys
from functools import cache
from importlib import import_module
from typing import Any, Literal
from unittest.mock import patch

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import_module("cirq")
    from qualtran import CtrlSpec
    from qualtran._infra.adjoint import Adjoint
    from qualtran.bloqs.cryptography.ecc import ec_add
    from qualtran.bloqs.cryptography.ecc.ec_add_r import ECWindowAddR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
except ModuleNotFoundError as error:
    unavailable_reference(error)

from flagquantum.compiler.formats.legacy_component_library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.compiler.registers.component_definition_match import (
    component_definition_matcher,
)
from flagquantum.core.ir.program import ProgramRecord, verify_program_record
from flagquantum.ecosystem._elliptic_curve_control_library import (
    controlled_curve_arithmetic_stage,
    elliptic_curve_control_factories,
)
from flagquantum.ecosystem._elliptic_curve_inverse_control_library import (
    CurveInverseControls,
)
from tests.unit.test_curve_adjoint_constructor_context import compare_curve_layers
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source
from tests.unit.test_legacy_arithmetic_factories import _library
from tests.unit.test_nested_modular_constructor_context import assert_available
from tests.unit.test_symbolic_modular_doubling_calls import assert_unbound

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@cache
def resolved(kind: str, count: int) -> tuple[Any, ProgramRecord]:
    source = (
        ECWindowAddR(3, ECPoint(0, 1, 3, 0), 1, 1)
        if kind == "window"
        else getattr(
            ec_add,
            {
                "root": "ECAdd",
                "products": "_ECAddStepFour",
                "coordinates": "_ECAddStepThree",
            }[kind],
        )(3, 3, 1)
    )
    source = source.adjoint()
    for _ in range(count):
        source = source.controlled()
    previous = None
    for depth in (0, 1):
        encoded = serialize_component_library(_library(source, depth))
        library = deserialize_component_library(encoded)
        assert serialize_component_library(library) == encoded
        denied = {
            name: None
            for name in sys.modules
            if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
        }
        with patch.dict(sys.modules, denied):
            record = resolve_component_program(
                library, 0, elliptic_curve_control_factories()
            )
        if previous is not None:
            assert component_definition_matcher(record)(
                record.functions[0].name, previous
            )
        previous = record
    return source, record


@pytest.mark.parametrize("kind", ("products", "coordinates", "root", "window"))
@pytest.mark.parametrize("count", (1, 2))
def test_inverse_control_complete_root_source_graph_and_constructor_transport(
    kind: str, count: int
) -> None:
    source, record = resolved(kind, count)
    assert verify_program_record(record) == ()
    assert (
        len(record.functions[0].blocks[0].operations)
        == {"products": 28, "coordinates": 24, "root": 6, "window": 5}[kind]
    )
    assert_available(record, source, compare=compare_curve_layers)
    assert_unbound(record)


@pytest.mark.parametrize("kind", ("products", "coordinates", "root", "window"))
@pytest.mark.parametrize("count", (1, 2))
def test_explicit_reverse_of_controlled_graph_is_not_reordered(
    kind: str, count: int
) -> None:
    original = (
        ECWindowAddR(3, ECPoint(0, 1, 3, 0), 1, 1)
        if kind == "window"
        else getattr(
            ec_add,
            {
                "root": "ECAdd",
                "products": "_ECAddStepFour",
                "coordinates": "_ECAddStepThree",
            }[kind],
        )(3, 3, 1)
    )
    for _ in range(count):
        original = original.controlled()
    source = Adjoint(original)
    encoded = serialize_component_library(_library(source, 1 if count == 2 else 0))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(
            library, 0, elliptic_curve_control_factories()
        )
    assert verify_program_record(record) == ()
    assert_available(record, source, compare=compare_curve_layers)
    assert_unbound(record)


@pytest.mark.parametrize("values", (0, (1, 0)), ids=("negative", "grouped"))
def test_inverse_predicate_controls_retain_exact_source_constructor(
    values: int | tuple[int, ...],
) -> None:
    source = ec_add._ECAddStepFour(3, 3, 1).adjoint().controlled(CtrlSpec(cvs=values))
    encoded = serialize_component_library(_library(source, 0))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(
            library, 0, elliptic_curve_control_factories()
        )
    assert verify_program_record(record) == ()
    assert_available(record, source, compare=compare_curve_layers)
    assert_unbound(record)


def test_inverse_control_context_is_local_and_preserves_numeric_source_types() -> None:
    import sympy

    context = CurveInverseControls()
    first = context.arithmetic("subtract", 3, 3, None, True, 0)
    assert context.arithmetic("subtract", 3, 3, None, True, 0) is first
    other = CurveInverseControls().arithmetic("subtract", 3, 3, None, True, 0)
    assert other is not first
    assert other == first
    symbolic = context.arithmetic("subtract", 3, sympy.Integer(3), None, True, 0)
    assert symbolic is not first
    assert (
        context.arithmetic("subtract", 3, sympy.Integer(3), None, True, 0) is symbolic
    )


def test_inverse_stage_context_retains_storage_type_and_control_validation() -> None:
    import sympy

    context = CurveInverseControls()
    first = context.stage("_ECAddStepOne", 3, 3)
    assert context.stage("_ECAddStepOne", 3, 3) is first
    assert context.stage("_ECAddStepOne", sympy.Integer(3), 3) is not first
    with pytest.raises(ValueError, match="positive integer"):
        context.stage("_ECAddStepOne", 3, 3, control_count=True)
    with pytest.raises(ValueError, match="positive integer"):
        context.addition(3, 3, control_count=False)


@pytest.mark.parametrize(
    "kind,source_kind",
    (("products", "_ECAddStepFour"), ("coordinates", "_ECAddStepThree")),
)
def test_explicit_stored_controlled_stage_reversal_matches_source(
    kind: Literal["products", "coordinates"], source_kind: str
) -> None:
    record = controlled_curve_arithmetic_stage(kind, 3, 3, 1)
    reverse = CurveInverseControls().reverse_stage(record, source_kind, 3, 3, 1)
    source = Adjoint(getattr(ec_add, source_kind)(3, 3, 1).controlled())
    assert verify_program_record(reverse) == ()
    assert_available(reverse, source, compare=compare_curve_layers)
    assert_unbound(reverse)


def test_double_explicit_controlled_adjoint_restores_complete_original_owner() -> None:
    original = ec_add._ECAddStepFour(3, 3, 1).controlled()
    record = resolve_component_program(
        _library(Adjoint(Adjoint(original)), 0), 0, elliptic_curve_control_factories()
    )
    expected = resolve_component_program(
        _library(original, 0), 0, elliptic_curve_control_factories()
    )
    assert component_definition_matcher(record)(record.functions[0].name, expected)


@pytest.mark.parametrize("kind", ("_ECAddStepFour", "_ECAddStepThree"))
def test_additional_control_does_not_replace_explicit_graph_order(kind: str) -> None:
    source = Adjoint(getattr(ec_add, kind)(3, 3, 1).controlled()).controlled()
    record = resolve_component_program(
        _library(source, 0), 0, elliptic_curve_control_factories()
    )
    assert verify_program_record(record) == ()
    assert_available(record, source, compare=compare_curve_layers)
    assert_unbound(record)
