"""Point tables stay distinct while equal arithmetic is shared within one owner."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from unittest.mock import Mock, patch

import pytest

from flagquantum.compiler.formats.component_library.arguments import AffinePointArgument
from flagquantum.core.ir.program import ProgramRecord, verify_program_record
from flagquantum.ecosystem import _elliptic_curve_window_library as windows
from flagquantum.ecosystem._elliptic_curve_addition_library import (
    elliptic_curve_addition_factories,
)
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def test_window_catalogue_reuses_exact_arithmetic_without_changing_programs() -> None:
    key = "qualtran.bloqs.cryptography.ecc.ec_add_r.ECWindowAddR"
    requests = [
        {
            "n": 3,
            "R": AffinePointArgument(0, y, 3, 0),
            "add_window_size": 3,
            "mul_window_size": 1,
        }
        for y in (1, 2)
    ]
    factories = elliptic_curve_addition_factories()
    addition = "qualtran.bloqs.cryptography.ecc.ec_add.ECAdd"
    counted = Mock(wraps=factories[addition])
    factories[addition] = counted
    with patch.object(
        windows, "elliptic_curve_addition_factories", return_value=factories
    ):
        shared = windows.elliptic_curve_window_factories()
        records = [shared[key]("main", None, fields) for fields in requests]
        assert counted.call_count == 1
    for fields, record in zip(requests, records, strict=True):
        assert isinstance(record, ProgramRecord)
        assert verify_program_record(record) == ()
        assert (
            windows.elliptic_curve_window_factories()[key]("main", None, fields)
            == record
        )
    assert records[0] != records[1]
