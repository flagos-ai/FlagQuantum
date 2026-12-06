"""Literal definition matching retains phases, feedback and helper sharing."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace

import pytest

from flagquantum.compiler.registers.component_definition_match import (
    matches_component_definition,
)
from flagquantum.compiler.registers.component_graph import _namespace_helpers
from flagquantum.compiler.registers.control.conjunction_program import (
    and_component_program,
    conjunction_program,
)
from flagquantum.compiler.registers.primitives.relative_swap_component import (
    relative_swap_program,
)
from flagquantum.core.ir.program import ProgramRecord

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("erase", [False, True])
@pytest.mark.parametrize("values", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_exact_and_template_ignores_names_but_retains_polarities(
    values: tuple[int, int], erase: bool
) -> None:
    template = and_component_program(values, name="and", uncompute=erase)
    imported = _namespace_helpers(template, "parent")
    imported = replace(imported, functions=tuple(reversed(imported.functions)))
    assert matches_component_definition(imported, "parent_and", template)
    for other in ((0, 0), (0, 1), (1, 0), (1, 1)):
        assert matches_component_definition(
            imported,
            "parent_and",
            and_component_program(other, name="different", uncompute=erase),
        ) == (values == other)


def test_reachable_calls_preserve_sharing_ports_operands_and_phase() -> None:
    template = relative_swap_program(2)
    imported = _namespace_helpers(template, "lookup")
    assert matches_component_definition(imported, "lookup_main", template)
    primitive = next(
        function for function in imported.functions if function.name == "lookup_t"
    )
    block = primitive.blocks[0]
    operations = tuple(
        replace(operation, opcode="tdg") if operation.opcode == "t" else operation
        for operation in block.operations
    )
    changed = replace(primitive, blocks=(replace(block, operations=operations),))
    mutated = replace(
        imported,
        functions=tuple(
            changed if function == primitive else function
            for function in imported.functions
        ),
    )
    assert not matches_component_definition(mutated, "lookup_main", template)
    assert not matches_component_definition(relative_swap_program(3), "main", template)
    unrelated = conjunction_program((1, 1, 1), name="unused")
    assert matches_component_definition(
        replace(imported, functions=(*imported.functions, *unrelated.functions)),
        "lookup_main",
        template,
    )


def test_missing_and_invalid_definitions_are_refused() -> None:
    template = conjunction_program((1, 0, 1))
    with pytest.raises(ValueError, match="Unknown component"):
        matches_component_definition(template, "missing", template)
    with pytest.raises(ValueError, match="entry definition"):
        matches_component_definition(template, "multi_and", ProgramRecord(()))
    with pytest.raises(ValueError, match="Invalid component"):
        matches_component_definition(
            replace(template, functions=(*template.functions, template.functions[0])),
            "multi_and",
            template,
        )


def test_local_matching_retains_complete_bodies_after_repeated_queries() -> None:
    from flagquantum.compiler.registers.component_definition_match import (
        component_definition_matcher,
    )

    template = relative_swap_program(2)
    imported = _namespace_helpers(template, "lookup")
    match = component_definition_matcher(imported)
    assert match("lookup_main", template)
    assert not match("lookup_main", relative_swap_program(3))
    primitive = next(f for f in template.functions if f.name == "t")
    block = primitive.blocks[0]
    changed = replace(
        primitive,
        blocks=(
            replace(
                block,
                operations=tuple(
                    replace(op, opcode="tdg") if op.opcode == "t" else op
                    for op in block.operations
                ),
            ),
        ),
    )
    changed_template = replace(
        template,
        functions=tuple(changed if f == primitive else f for f in template.functions),
    )
    assert not match("lookup_main", changed_template)
    assert match("lookup_main", template)


def test_local_matching_refuses_invalid_inputs_without_poisoning_later_queries() -> (
    None
):
    from flagquantum.compiler.registers.component_definition_match import (
        component_definition_matcher,
    )

    template = conjunction_program((1, 0, 1))
    invalid = replace(template, functions=(*template.functions, template.functions[0]))
    with pytest.raises(ValueError, match="Invalid component"):
        component_definition_matcher(invalid)
    match = component_definition_matcher(template)
    with pytest.raises(ValueError, match="Unknown component"):
        match("missing", template)
    with pytest.raises(ValueError, match="entry definition"):
        match("multi_and", ProgramRecord(()))
    for _ in range(2):
        with pytest.raises(ValueError, match="Invalid component"):
            match("multi_and", invalid)
    assert match("multi_and", template)


def test_entry_closure_preserves_complete_reachable_definitions_and_source_payload() -> (
    None
):
    from flagquantum.compiler.registers.component_graph import (
        _reachable_component_program,
    )
    from tests.unit.test_component_expansion import _hierarchy

    record, _ = _hierarchy(2, repeats=2)
    unused = replace(record.functions[-1], name="unused_sibling")
    record = replace(
        record,
        functions=(*record.functions, unused),
        canonical_payload={"source": "entry-payload"},
    )
    result = _reachable_component_program(record, "main")
    assert result.canonical_payload == record.canonical_payload
    assert result.physical_context == record.physical_context
    assert {function.name for function in result.functions} == {
        function.name for function in record.functions
    } - {"unused_sibling"}
    assert all(function in record.functions for function in result.functions)
    assert matches_component_definition(record, "main", result)


def test_entry_closure_refuses_invalid_unreachable_definitions_before_filtering() -> (
    None
):
    from flagquantum.compiler.registers.component_graph import (
        _reachable_component_program,
    )
    from tests.unit.test_component_expansion import _hierarchy

    record, _ = _hierarchy(1)
    invalid = replace(record.functions[-1], name=record.functions[0].name)
    with pytest.raises(ValueError, match="Invalid component closure"):
        _reachable_component_program(
            replace(record, functions=(*record.functions, invalid)), "main"
        )
    with pytest.raises(ValueError, match="Unknown component closure entry"):
        _reachable_component_program(record, "missing")
