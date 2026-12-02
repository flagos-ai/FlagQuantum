"""Complete source status paths through explicit native decomposition adapters."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from flagquantum_validation._component_count_checks import (
    check_component_example_counts,
)
from flagquantum_validation._example_make import check_component_example_make
from flagquantum_validation._example_protocol_checks import (
    check_component_example_decomposition,
)
from flagquantum_validation._example_serialization import (
    check_component_example_serialization,
)
from flagquantum_validation.component_examples import ComponentExample
from flagquantum_validation.example_checks import CheckKind, CheckResult, CheckStatus

from flagquantum.compiler._component_trace.program_call_graph import (
    program_component_call_graph,
)
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.ir.program.registers import Register
from tests.unit.test_component_expansion import _hierarchy
from tools.development.component_report import CHECK_COLUMNS, record_for_example

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("typing", (False, True))
@pytest.mark.parametrize("case", ("pass", "atomic", "missing", "invalid", "error"))
def test_protocol_statuses_match_unchanged_source(case: str, typing: bool) -> None:
    import attrs
    from qualtran import (
        CompositeBloq,
        DecomposeNotImplementedError,
        DecomposeTypeError,
        QUInt,
    )
    from qualtran.testing import (
        check_bloq_example_decompose,
        check_bloq_example_qtyping,
    )

    record, original = _hierarchy(1, 2)

    class Original:
        signature = original.signature

        def decompose_bloq(self) -> Any:
            if case == "atomic":
                raise DecomposeTypeError("atomic fixture")
            if case == "missing":
                raise DecomposeNotImplementedError("missing fixture")
            if case == "invalid":
                edges = list(original.connections)
                endpoint = edges[0].right
                edges[0] = attrs.evolve(
                    edges[0],
                    right=attrs.evolve(
                        endpoint, reg=attrs.evolve(endpoint.reg, dtype=QUInt(2))
                    ),
                )
                return CompositeBloq(edges, original.signature)
            if case == "error":
                raise RuntimeError("factory fixture")
            return original

    source_check = (
        check_bloq_example_qtyping if typing else check_bloq_example_decompose
    )
    status, _ = source_check(SimpleNamespace(make=Original, name="fixture"))

    def signature(item: ProgramRecord) -> tuple[Register, ...]:
        assert item.functions[0].registers is not None
        return item.functions[0].registers

    def decompose(item: ProgramRecord) -> ProgramRecord:
        if case == "missing":
            raise NotImplementedError("missing fixture")
        if case == "error":
            raise RuntimeError("factory fixture")
        if case == "invalid":
            return replace(
                item,
                functions=(
                    replace(item.functions[0], registers=()),
                    *item.functions[1:],
                ),
            )
        return item

    result = check_component_example_decomposition(
        ComponentExample(lambda: record, "fixture", ProgramRecord),
        signature,
        decompose,
        atomic=case == "atomic",
        typing=typing,
    )
    assert result.status.name == status.name


def test_factory_errors_are_reported_and_cancellation_propagates() -> None:
    def fail() -> ProgramRecord:
        raise ValueError("factory fixture")

    result = check_component_example_decomposition(
        ComponentExample(fail, "fixture", ProgramRecord), lambda item: (), None
    )
    assert result.status is CheckStatus.ERROR
    assert result.message == "fixture: factory fixture"

    def cancel() -> ProgramRecord:
        raise KeyboardInterrupt("cancel fixture")

    with pytest.raises(KeyboardInterrupt):
        check_component_example_decomposition(
            ComponentExample(cancel, "fixture", ProgramRecord), lambda item: (), None
        )


@pytest.mark.parametrize("kind", ("counts", "serialize"))
def test_outer_factory_failure_matches_source(kind: str) -> None:
    from qualtran import testing

    def fail() -> str:
        raise ValueError("factory fixture")

    source = (
        testing.check_equivalent_bloq_example_counts
        if kind == "counts"
        else testing.check_bloq_example_serializes
    )
    expected, message = source(SimpleNamespace(make=fail, name="fixture"))
    example = ComponentExample(fail, "fixture", str)
    actual = (
        check_component_example_counts(example, None, None)
        if kind == "counts"
        else check_component_example_serialization(example, str.encode, bytes.decode)
    )
    assert actual.status.name == expected.name == "ERROR"
    assert actual.message == message


def test_provider_failure_and_cancellation_keep_reporting_boundary() -> None:
    example = ComponentExample(lambda: "root", "fixture", str)

    def fail(item: str) -> dict[str, int]:
        raise ValueError("provider fixture")

    assert check_component_example_counts(example, fail, None) == CheckResult(
        CheckStatus.ERROR, "fixture: provider fixture"
    )

    def cancel() -> str:
        raise KeyboardInterrupt("cancel fixture")

    cancelled = ComponentExample(cancel, "fixture", str)
    with pytest.raises(KeyboardInterrupt):
        check_component_example_counts(cancelled, None, None)
    with pytest.raises(KeyboardInterrupt):
        check_component_example_serialization(cancelled, str.encode, bytes.decode)


def test_report_consumes_all_native_protocol_checks() -> None:
    record, _ = _hierarchy(2, 3)
    signature = record.functions[0].registers
    assert signature is not None
    example: ComponentExample[object] = ComponentExample(
        lambda: "main", "hierarchy", str
    )

    def check(item: ComponentExample[object], kind: CheckKind) -> CheckResult:
        if kind == "make":
            return check_component_example_make(item)
        if kind in ("decompose", "qtyping"):
            return check_component_example_decomposition(
                item,
                lambda component: signature,
                lambda component: record,
                typing=kind == "qtyping",
            )
        if kind == "counts":
            return check_component_example_counts(
                ComponentExample(lambda: str(item.make()), item.name, str),
                lambda component: {"h": 9},
                lambda component: program_component_call_graph(record).leaf_counts,
            )
        return check_component_example_serialization(
            item,
            lambda component: json.dumps(component).encode(),
            lambda data: json.loads(data.decode()),
        )

    row = record_for_example(example, check)
    assert all(row[column] is CheckStatus.PASS for column in CHECK_COLUMNS)
