# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.assert_valid_bloq_decomposition.

"""Check decomposed components through the authoritative Program verifier."""

from collections.abc import Callable, Iterable

from flagquantum.core.ir.program import ProgramRecord, verify_program_record
from flagquantum.core.ir.program.registers import Register


def assert_component_decomposition(
    parent_registers: Iterable[Register],
    decompose: Callable[[], ProgramRecord],
    entry: str = "main",
) -> ProgramRecord:
    """Check the parent signature and native graph, returning the original record.

    Decomposition exceptions propagate. Native verifier diagnostics retain their
    original codes and messages. This checks structure, not numerical action.
    """
    record = decompose()
    function = next((item for item in record.functions if item.name == entry), None)
    if function is None:
        raise ValueError(f"unknown component entry {entry!r}")
    if function.registers != tuple(parent_registers):
        raise ValueError("Parent registers do not match registers")
    if not function.blocks:
        raise ValueError("component decomposition requires a stored body")
    diagnostics = verify_program_record(record)
    if diagnostics:
        raise ValueError(f"invalid component graph: {diagnostics}")
    return record
