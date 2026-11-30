# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.assert_connections_consistent_qdtypes.

"""Check actual typed call edges using existing graph traversal and types."""

from collections.abc import Iterator

from flagquantum.compiler.registers.component_graph import _stored_entry
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.ir.program.register_compatibility import (
    RegisterTypeCheckingSeverity,
    check_register_types_consistent,
)
from flagquantum.core.ir.program.register_types import classical_bit_type
from flagquantum.core.ir.program.register_verifier import register_port_types
from flagquantum.core.ir.program.registers import RegisterSide, RegisterType

from .example_checks import CheckResult, CheckStatus


def _edges(
    record: ProgramRecord, entry: str
) -> Iterator[tuple[RegisterType, RegisterType]]:
    functions = {function.name: function for function in record.functions}
    function = _stored_entry(record, entry)
    block = function.blocks[0]
    input_types = register_port_types(function, RegisterSide.LEFT)
    known = dict(zip(block.arguments, input_types, strict=True))
    # Program verification owns primitive legality and loose storage typing.
    # Only register identities need metadata for the stronger source severities.
    for operation in block.operations:
        if operation.opcode == "call":
            callee = functions[operation.callee or ""]
            if callee.registers is not None:
                for value, dtype in zip(
                    operation.operands,
                    register_port_types(callee, RegisterSide.LEFT),
                    strict=True,
                ):
                    yield known[value], dtype
                known.update(
                    zip(
                        operation.results,
                        register_port_types(callee, RegisterSide.RIGHT),
                        strict=True,
                    )
                )
        elif operation.register_type is not None:
            known.update(
                (value, operation.register_type)
                for value in operation.results
                if value.kind == "register"
            )
        elif operation.opcode in {
            "read_classical_register",
            "write_classical_register",
        }:
            known[operation.results[0]] = known[operation.operands[0]]
        else:
            # The remaining register-producing primitives are owned measurement
            # and parity. Quantum primitive results have kind qubit instead.
            known.update(
                (value, classical_bit_type())
                for value in operation.results
                if value.kind == "register"
            )
    output_types = register_port_types(function, RegisterSide.RIGHT)
    assert block.return_values is not None
    for value, dtype in zip(block.return_values, output_types, strict=True):
        yield known[value], dtype


def check_component_types(record: ProgramRecord, entry: str = "main") -> CheckResult:
    """Check real call and return edges at loose, any and strict severity.

    Invalid graphs propagate their verifier failure. A loose disagreement fails,
    while disagreements at stronger severities remain unverified, as upstream.
    The entry uses one verified finite typed block, including primitive leaves.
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
