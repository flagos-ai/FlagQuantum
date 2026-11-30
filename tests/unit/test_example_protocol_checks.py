"""Complete source status paths through explicit native decomposition adapters."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.ir.program.registers import Register
from flagquantum.testing._example_protocol_checks import (
    check_component_example_decomposition,
)
from flagquantum.testing.component_examples import ComponentExample
from flagquantum.testing.example_checks import CheckStatus
from tests.unit.test_component_expansion import _hierarchy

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
