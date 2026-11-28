"""Retain nested modular source context across wire transport and SDK removal."""

import sys
from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any, Literal
from unittest.mock import patch

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import_module("cirq")
    import sympy
    from qualtran import DecomposeTypeError, QUInt
    from qualtran.bloqs.mod_arithmetic.mod_addition import CModAdd, ModAdd
    from qualtran.bloqs.mod_arithmetic.mod_subtraction import CModSub, ModSub
except ModuleNotFoundError as error:
    unavailable_reference(error)

from flagquantum.compiler.formats.legacy_component_library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_modular_control_factories import (
    modular_control_factories,
)
from flagquantum.compiler.formats.legacy_symbolic_modular_controls import (
    symbolic_additional_modular_addition_program,
    symbolic_additional_modular_subtraction_program,
)
from flagquantum.compiler.registers.arithmetic.constant_addition_component import (
    constant_addition_program,
)
from flagquantum.compiler.registers.component_definition_match import (
    component_definition_matcher,
    matches_component_definition,
)
from flagquantum.compiler.registers.modular.additional_control_component import (
    additional_modular_addition_program,
    additional_modular_subtraction_program,
)
from flagquantum.core.ir.program import ProgramRecord, verify_program_record
from flagquantum.core.ir.program.register_types import (
    montgomery_register_type,
    unsigned_register_type,
)
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_ecc_symbolic_multiplication_window import _reachable
from tests.unit.test_legacy_arithmetic_factories import _library
from tests.unit.test_multi_control_component import atomic_leaves
from tests.unit.test_nested_controlled_constant_component import base_for_always
from tests.unit.test_nested_modular_control_dependencies import (
    frozen_sources as frozen_sources,
)
from tests.unit.test_symbolic_modular_addition_calls import (
    frozen_modular_sources as frozen_modular_sources,
)
from tests.unit.test_symbolic_modular_doubling_calls import (
    assert_unbound,
    source_body_program,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]
_CASES = (
    ("add", None, False),
    ("add", None, True),
    ("add", 0, True),
    ("add", 1, True),
    ("sub", None, False),
    ("sub", None, True),
    ("sub", 0, False),
    ("sub", 0, True),
    ("sub", 1, False),
    ("sub", 1, True),
)


@cache
def case(
    kind: Literal["add", "sub"], cv: int | None, inverse: bool, symbolic: bool
) -> tuple[Any, ProgramRecord]:
    width = 2 if kind == "add" else 3
    modulus = sympy.Symbol("p") if symbolic else 3
    if kind == "add":
        source = (
            ModAdd(width, modulus)
            if cv is None
            else CModAdd(QUInt(width), modulus, cv=cv)
        )
        dtype = (
            montgomery_register_type(width, modulus)
            if cv is None
            else unsigned_register_type(width)
        )
        record = (
            symbolic_additional_modular_addition_program
            if symbolic
            else additional_modular_addition_program
        )(dtype, modulus, control_value=cv, adjoint=inverse, control_count=2)
    else:
        source = (
            ModSub(QUInt(width), modulus)
            if cv is None
            else CModSub(QUInt(width), modulus, cv=cv)
        )
        record = (
            symbolic_additional_modular_subtraction_program
            if symbolic
            else additional_modular_subtraction_program
        )(
            unsigned_register_type(width),
            modulus,
            control_value=cv,
            adjoint=inverse,
            control_count=2,
        )
    source = source.adjoint() if inverse else source
    return source.controlled().controlled(), record


def assert_available(
    record: ProgramRecord,
    source: Any,
    *,
    compare: Callable[[ProgramRecord, Any, set[str]], dict[str, Any]] = compare_layers,
) -> None:
    record = _reachable(record, record.functions[0].name)
    terminals = atomic_leaves(record)
    match = component_definition_matcher(record)
    for function in record.functions:
        if "constant_always" in function.name:
            assert function.registers is not None
            dtype = function.registers[0].dtype
            assert any(
                match(
                    function.name,
                    base_for_always(
                        constant_addition_program(dtype, 0, adjoint=inverse)
                    ),
                )
                for inverse in (False, True)
            )
            terminals.add(function.name)
    pairs = compare(record, source, terminals)
    functions = {function.name: function for function in record.functions}
    for name, child in pairs.items():
        if not functions[name].blocks:
            if "unavailable_nested_forward_modular_addition" in name:
                with pytest.raises(TypeError, match="integer scalar arrays"):
                    child.decompose_bloq()
            else:
                with pytest.raises(DecomposeTypeError, match="non-thru|symbolic AddK"):
                    child.decompose_bloq()


@pytest.mark.parametrize("kind,cv,inverse", _CASES)
@pytest.mark.parametrize("symbolic", (False, True))
@pytest.mark.parametrize("depth", (0, 1), ids=("shallow", "expanded"))
def test_complete_nested_constructor_transport_and_sdk_free_resolution(
    kind: Literal["add", "sub"],
    cv: int | None,
    inverse: bool,
    symbolic: bool,
    depth: int,
) -> None:
    source, expected = case(kind, cv, inverse, symbolic)
    encoded = serialize_component_library(_library(source, depth))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(library, 0, modular_control_factories())
    assert verify_program_record(record) == ()
    body = source_body_program(record, source)
    assert matches_component_definition(body, body.functions[0].name, expected)
    assert_unbound(record)
    if depth == 0:
        assert_available(body, source)


@pytest.mark.parametrize("controls", (1, 2))
@pytest.mark.parametrize("inverse", (False, True))
@pytest.mark.parametrize("symbolic", (False, True))
def test_negative_outer_modadd_control_retains_existing_scalar_prefix(
    controls: int, inverse: bool, symbolic: bool
) -> None:
    from qualtran import CtrlSpec

    modulus = sympy.Symbol("p") if symbolic else 3
    source = ModAdd(2, modulus)
    source = source.adjoint() if inverse else source
    for _ in range(controls - 1):
        source = source.controlled()
    source = source.controlled(CtrlSpec(cvs=0))
    library = _library(source, 0)
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(library, 0, modular_control_factories())
    body = source_body_program(record, source)
    calls = body.functions[0].blocks[0].operations
    assert len(calls) == 3
    compare_layers(body, source, {op.callee for op in calls if op.callee is not None})
    dtype = montgomery_register_type(2, modulus)
    expected = (
        symbolic_additional_modular_addition_program
        if symbolic
        else additional_modular_addition_program
    )(dtype, modulus, adjoint=inverse, control_count=controls)
    assert calls[1].callee is not None
    assert matches_component_definition(body, calls[1].callee, expected)


def test_repeated_symbolic_shell_retains_named_constant_expression_roles() -> None:
    from flagquantum.compiler.formats import legacy_symbolic_modular_controls as owners
    from flagquantum.compiler.formats.legacy_constant_control_factories import (
        unresolved_constant_addition_program,
    )

    p = sympy.Symbol("p")
    with patch.object(
        owners,
        "unresolved_constant_addition_program",
        wraps=unresolved_constant_addition_program,
    ) as observer:
        owners.symbolic_additional_modular_subtraction_program(
            unsigned_register_type(3), p, control_value=0, adjoint=True, control_count=2
        )
    calls = observer.call_args_list
    for name, value, inverse in (
        ("load_complement", p + 1, False),
        ("unload_complement", p + 1, True),
        ("subtract_modulus", -p, True),
        ("restore_modulus", p, True),
    ):
        matched = [call for call in calls if call.kwargs.get("name") == name]
        assert matched
        assert all(
            call.args[1] == value and bool(call.kwargs.get("adjoint", False)) == inverse
            for call in matched
        )


@pytest.mark.parametrize("symbolic", (False, True))
@pytest.mark.parametrize(
    "kind,cv,inverse,controls",
    (("sub", None, False, 3), ("sub", 0, False, 3), ("add", None, True, 4)),
)
def test_higher_control_frontier_keeps_available_parent_calls(
    kind: str, cv: int | None, inverse: bool, controls: int, symbolic: bool
) -> None:
    modulus = sympy.Symbol("p") if symbolic else 3
    width = 2 if kind == "add" else 3
    source: Any = (
        ModAdd(width, modulus)
        if kind == "add"
        else (
            ModSub(QUInt(width), modulus)
            if cv is None
            else CModSub(QUInt(width), modulus, cv=cv)
        )
    )
    source = source.adjoint() if inverse else source
    for _ in range(controls):
        source = source.controlled()
    dtype = (
        montgomery_register_type(width, modulus)
        if kind == "add"
        else unsigned_register_type(width)
    )
    owner = (
        symbolic_additional_modular_addition_program
        if symbolic and kind == "add"
        else (
            symbolic_additional_modular_subtraction_program
            if symbolic
            else (
                additional_modular_addition_program
                if kind == "add"
                else additional_modular_subtraction_program
            )
        )
    )
    expected = owner(
        dtype, modulus, control_value=cv, adjoint=inverse, control_count=controls
    )
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    library = _library(source, 0)
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(library, 0, modular_control_factories())
    body = source_body_program(record, source)
    assert matches_component_definition(body, body.functions[0].name, expected)
    assert len(body.functions[0].blocks[0].operations) == (17 if kind == "add" else 5)
    assert_available(body, source)
