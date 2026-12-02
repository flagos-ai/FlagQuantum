# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.py example protocol wrappers.

"""Report explicit example decomposition and quantum typing outcomes."""

from collections.abc import Callable, Iterable
from typing import TypeVar

from flagquantum.compiler.registers.component_expansion import NoComponentExpansionError
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.ir.program.registers import Register

from ._component_graph_checks import assert_component_decomposition
from ._component_type_checks import check_component_types
from .component_examples import ComponentExample
from .example_checks import CheckResult, CheckStatus

Component = TypeVar("Component")


def check_component_example_decomposition(
    example: ComponentExample[Component],
    registers: Callable[[Component], Iterable[Register]],
    decompose: Callable[[Component], ProgramRecord] | None,
    *,
    atomic: bool = False,
    entry: str = "main",
    typing: bool = False,
) -> CheckResult:
    """Apply source example statuses through explicit native protocol adapters.

    A missing callback denotes unimplemented decomposition. Atomic examples
    explicitly declare that decomposition is inapplicable. Factory and metadata
    failures become ERROR. Existing missing-expansion exceptions become MISSING,
    and structural graph failures become FAIL. Cancellation propagates.
    """
    try:
        component = example.make()
        if atomic or decompose is None:
            status = CheckStatus.NA if atomic or typing else CheckStatus.MISSING
            return CheckResult(status, "No component decomposition is declared")
        parent = tuple(registers(component))
        try:
            record = decompose(component)
        except (NoComponentExpansionError, NotImplementedError) as error:
            status = CheckStatus.NA if typing else CheckStatus.MISSING
            return CheckResult(status, str(error))
        try:
            assert_component_decomposition(parent, lambda: record, entry)
            return (
                check_component_types(record, entry)
                if typing
                else CheckResult(CheckStatus.PASS)
            )
        except ValueError as error:
            return CheckResult(CheckStatus.FAIL, str(error))
    except Exception as error:
        # This explicit reporting boundary follows the source check wrappers.
        return CheckResult(CheckStatus.ERROR, f"{example.name}: {error}")
