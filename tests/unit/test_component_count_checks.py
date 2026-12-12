"""Independent component counts, source outcomes and stored Program consumers."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest
from flagquantum_validation._component_count_checks import check_component_counts
from flagquantum_validation.example_checks import CheckStatus
from sympy import Symbol

from flagquantum.compiler.resource_analysis.program_call_graph import (
    program_component_call_graph,
)
from flagquantum.core.value_math import SymbolicInt
from tests.unit.test_component_expansion import _hierarchy

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize(
    "manual,actual,status",
    (
        (None, None, CheckStatus.MISSING),
        ({"h": 2}, None, CheckStatus.UNVERIFIED),
        (None, {"h": 2}, CheckStatus.UNVERIFIED),
        ({"h": 2}, {"h": 2}, CheckStatus.PASS),
        ({"h": 2}, {"h": 3}, CheckStatus.FAIL),
        ({"h": 2}, {"x": 2}, CheckStatus.FAIL),
        ({"root": 1}, None, CheckStatus.MISSING),
        ({}, {}, CheckStatus.PASS),
    ),
)
def test_source_status_decisions(
    manual: dict[str, int] | None,
    actual: dict[str, int] | None,
    status: CheckStatus,
) -> None:
    from qualtran import DecomposeNotImplementedError
    from qualtran.testing import check_equivalent_bloq_example_counts

    class Original:
        def build_call_graph(self) -> None:
            pass

        def bloq_counts(self, **kwargs: Any) -> dict[object, int]:
            return {
                self if key == "root" else key: value
                for key, value in (manual or {}).items()
            }

        def decompose_bloq(self) -> Any:
            if actual is None:
                raise DecomposeNotImplementedError("missing fixture")
            return SimpleNamespace(bloq_counts=lambda **kwargs: actual)

    original = Original()
    if manual is None:
        # The source detects its default inherited method by qualified name.
        Original.build_call_graph.__qualname__ = "Bloq.build_call_graph"
    expected, _ = check_equivalent_bloq_example_counts(
        SimpleNamespace(make=lambda: original, name="fixture", generalizer=None)
    )
    result = check_component_counts(
        "fixture",
        "root",
        None if manual is None else lambda: manual,
        None if actual is None else lambda: actual,
    )
    assert result.status is status and result.status.name == expected.name


def test_symbolic_generalization_aggregates_and_omits() -> None:
    n = Symbol("n", integer=True, positive=True)

    def erase_bookkeeping(node: str) -> str | None:
        return None if node == "split" else node

    def merge_adjoint(node: str) -> str:
        return "h" if node == "h_adjoint" else node

    result = check_component_counts(
        "symbolic",
        "root",
        lambda: {"h": n + 1},
        lambda: {"h": n, "h_adjoint": 1, "split": 1},
        (erase_bookkeeping, merge_adjoint),
    )
    assert result.status is CheckStatus.PASS


def test_actual_program_calls_match_independent_source_declaration() -> None:
    record, source = _hierarchy(2, 3)

    def declared() -> Mapping[str, SymbolicInt]:
        assert next(iter(source.call_graph()[1].values())) == 9
        return {"h": 9}

    result = check_component_counts(
        "hierarchy",
        "main",
        declared,
        lambda: program_component_call_graph(record).leaf_counts,
    )
    assert result.status is CheckStatus.PASS


def test_provider_failure_is_not_unavailable_evidence() -> None:
    def fail() -> Mapping[str, SymbolicInt]:
        raise ValueError("model failure")

    with pytest.raises(ValueError, match="model failure"):
        check_component_counts("fixture", "root", fail, None)
