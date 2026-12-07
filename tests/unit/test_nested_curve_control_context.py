"""Retain complete nested curve roots with genuine unavailable source leaves."""

import sys
from functools import cache
from importlib import import_module
from typing import Any
from unittest.mock import patch

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import_module("cirq")
    from qualtran.bloqs.cryptography.ecc import ec_add
    from qualtran.bloqs.cryptography.ecc.ec_add_r import ECWindowAddR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
except ModuleNotFoundError as error:
    unavailable_reference(error)

from flagquantum.compiler.formats.component_library.library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.component_library.resolution import (
    resolve_component_program,
)
from flagquantum.core.ir.program import ProgramRecord, verify_program_record
from flagquantum.ecosystem._elliptic_curve_control_library import (
    elliptic_curve_control_factories,
)
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source
from tests.unit.test_legacy_arithmetic_factories import _library
from tests.unit.test_nested_modular_constructor_context import assert_available
from tests.unit.test_symbolic_modular_doubling_calls import assert_unbound

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@cache
def resolved(kind: str, depth: int) -> tuple[Any, ProgramRecord]:
    source = (
        ECWindowAddR(3, ECPoint(0, 1, 3, 0), 1, 1)
        if kind == "window"
        else getattr(
            ec_add,
            {
                "root": "ECAdd",
                "coordinates": "_ECAddStepThree",
                "products": "_ECAddStepFour",
            }[kind],
        )(3, 3, 1)
    )
    source = source.controlled().controlled()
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
    return source, record


@pytest.mark.parametrize("kind", ("products", "coordinates", "root", "window"))
@pytest.mark.parametrize("depth", (0, 1), ids=("shallow", "expanded"))
def test_nested_curve_source_graph_transport_and_genuine_refusals(
    kind: str, depth: int
) -> None:
    source, record = resolved(kind, depth)
    assert verify_program_record(record) == ()
    assert (
        len(record.functions[0].blocks[0].operations)
        == {"products": 28, "coordinates": 24, "root": 6, "window": 5}[kind]
    )
    assert_available(record, source)
    assert_unbound(record)
