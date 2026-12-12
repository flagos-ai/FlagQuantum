"""Namespace remapping shares immutable bodies without function references."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace

import pytest

from flagquantum.compiler.registers.component_graph import _namespace_helpers
from flagquantum.core.ir.program import (
    BlockRecord,
    FunctionRecord,
    Operation,
    ProgramRecord,
)

pytestmark = pytest.mark.unit


def test_namespace_shares_leaf_blocks_and_remaps_only_calls() -> None:
    leaf = BlockRecord("entry", operations=(Operation("x"),))
    caller = BlockRecord(
        "entry", operations=(Operation("call", callee="leaf"), Operation("h"))
    )
    module = ProgramRecord(
        (FunctionRecord("main", (caller,)), FunctionRecord("leaf", (leaf,)))
    )
    renamed = _namespace_helpers(module, "outer")
    expected = replace(
        module,
        functions=(
            replace(
                module.functions[0],
                name="outer_main",
                blocks=(
                    replace(
                        caller,
                        operations=(
                            replace(caller.operations[0], callee="outer_leaf"),
                            caller.operations[1],
                        ),
                    ),
                ),
            ),
            replace(module.functions[1], name="outer_leaf"),
        ),
    )
    assert renamed == expected
    assert renamed.functions[1].blocks[0] is leaf
    assert renamed.functions[0].blocks[0] is not caller
    assert renamed.functions[0].blocks[0].operations[1] is caller.operations[1]
    assert module.functions[0].blocks[0] is caller
    assert caller.operations[0].callee == "leaf"


def test_external_leaf_remains_excluded_and_calls_keep_external_name() -> None:
    body = BlockRecord("entry", operations=(Operation("call", callee="shared"),))
    module = ProgramRecord(
        (FunctionRecord("root", (body,)), FunctionRecord("shared", ()))
    )
    renamed = _namespace_helpers(module, "root", external=("shared",))
    assert renamed == ProgramRecord((module.functions[0],))
    assert renamed.functions[0].blocks[0].operations[0].callee == "shared"
