# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.assert_connections_consistent_qdtypes.

"""Check actual typed call edges using existing graph traversal and types."""

from collections.abc import Iterator

import numpy as np

from flagquantum.compiler.registers.component_graph import iter_component_calls
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.ir.program.register_bindings import RegisterBinding
from flagquantum.core.ir.program.register_compatibility import (
    RegisterTypeCheckingSeverity,
    check_register_types_consistent,
)
from flagquantum.core.ir.program.registers import RegisterSide, RegisterType

from .example_checks import CheckResult, CheckStatus


def _edges(
    record: ProgramRecord, entry: str
) -> Iterator[tuple[RegisterType, RegisterType]]:
    functions = {function.name: function for function in record.functions}
    calls = iter_component_calls(record, entry)
    # Traversal validates before yielding. Exhaust it before inspecting metadata.
    visits = tuple(calls)
    function = functions[entry]
    assert function.registers is not None
    block = function.blocks[0]
    input_types = (
        register.dtype
        for register in function.registers
        if register.side & RegisterSide.LEFT
        for _ in register.all_idxs()
    )
    known = dict(zip(block.arguments, input_types, strict=True))
    for position, inputs, outputs in visits:
        operation = block.operations[position]
        callee = functions[operation.callee or ""]
        assert callee.registers is not None
        for register in callee.registers:
            if register.side & RegisterSide.LEFT:
                for binding in np.asarray(inputs[register.name]).flat:
                    assert isinstance(binding, RegisterBinding)
                    yield binding.register.dtype, register.dtype
        for collection in outputs:
            for binding in np.asarray(collection).flat:
                assert isinstance(binding, RegisterBinding)
                known[binding.value] = binding.register.dtype
    output_types = (
        register.dtype
        for register in function.registers
        if register.side & RegisterSide.RIGHT
        for _ in register.all_idxs()
    )
    assert block.return_values is not None
    for value, dtype in zip(block.return_values, output_types, strict=True):
        yield known[value], dtype


def check_component_types(record: ProgramRecord, entry: str = "main") -> CheckResult:
    """Check real call and return edges at loose, any and strict severity.

    Invalid graphs propagate their verifier failure. A loose disagreement fails,
    while disagreements at stronger severities remain unverified, as upstream.
    The entry must use the existing finite typed-call graph profile.
    """
    edges = tuple(_edges(record, entry))
    for severity in RegisterTypeCheckingSeverity:
        for producer, consumer in edges:
            if check_register_types_consistent(producer, consumer, severity):
                continue
            status = (
                CheckStatus.FAIL
                if severity is RegisterTypeCheckingSeverity.LOOSE
                else CheckStatus.UNVERIFIED
            )
            return CheckResult(
                status,
                f"{severity.name} register type mismatch: {producer} -> {consumer}",
            )
    return CheckResult(CheckStatus.PASS)
