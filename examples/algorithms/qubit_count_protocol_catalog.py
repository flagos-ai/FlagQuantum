# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 for_testing/interior_alloc.py.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/for_testing/interior_alloc.py

"""Construct the interior allocation model and its finite typed Program."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping

from flagquantum.compiler.registers.interior_workspace import (
    interior_workspace_fixture as interior_workspace_fixture,
)
from flagquantum.compiler.registers.interior_workspace import (
    interior_workspace_signature as interior_workspace_signature,
)
from flagquantum.compiler.resource_analysis.call_graph import (
    SymbolicCallGraph,
    symbolic_call_graph,
)
from flagquantum.compiler.resource_analysis.logical_width import query_logical_width
from flagquantum.compiler.resource_analysis.symbolic_math import SymbolicInt
from flagquantum.compiler.resource_analysis.width_schedule import (
    WidthConnection,
    WidthStep,
    estimate_connection_width,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord


def interior_call_kinds(record: ProgramRecord) -> tuple[str, ...]:
    functions: dict[str, FunctionRecord] = {fn.name: fn for fn in record.functions}
    names = []
    for call in functions["main"].blocks[0].operations:
        assert call.callee is not None
        callee = functions[call.callee]
        opcode = callee.blocks[0].operations[0].opcode
        names.append(
            "Swap"
            if callee.name == "swap_word"
            else {"allocate_register": "Allocate", "free_register": "Free"}[opcode]
        )
    return tuple(names)


def interior_width_connections(
    width: SymbolicInt, query_child: Callable[[str], SymbolicInt]
) -> tuple[tuple[WidthStep, ...], tuple[WidthConnection, ...]]:
    """Declare the symbolic ownership path of the two serial word swaps."""
    steps = (
        WidthStep("input"),
        WidthStep("allocate", query_child("Allocate")),
        WidthStep("component", query_child("Swap")),
        WidthStep("component", query_child("Swap")),
        WidthStep("free", query_child("Free")),
        WidthStep("output"),
    )
    edges = (
        WidthConnection(0, 2, width),
        WidthConnection(1, 2, width),
        WidthConnection(2, 5, width),
        WidthConnection(2, 3, width),
        WidthConnection(0, 3, width),
        WidthConnection(3, 4, width),
        WidthConnection(3, 5, width),
    )
    return steps, edges


def interior_width_call_graph(width: SymbolicInt) -> SymbolicCallGraph[str]:
    return symbolic_call_graph("Interior allocation", _declared_calls(width))


def _declared_calls(width: SymbolicInt) -> dict[str, dict[str, SymbolicInt]]:
    return {
        "Interior allocation": {"Allocate": 1, "Swap": 2, "Free": 1},
        "Swap": {"TwoBitSwap": width},
    }


def interior_width_model(
    width: SymbolicInt, *, cache: MutableMapping[str, SymbolicInt] | None = None
) -> SymbolicInt:
    """Compose the symbolic decomposition with existing recursive width queries."""
    root = "Interior allocation"
    signatures: dict[str, SymbolicInt] = {
        root: interior_workspace_signature(width).n_qubits(),
        "Allocate": width,
        "Free": width,
        "Swap": 2 * width,
        "TwoBitSwap": 2,
    }
    calls = _declared_calls(width)

    def decomposition(
        node: str, child: Callable[[str], SymbolicInt]
    ) -> SymbolicInt | None:
        if node != root:
            return None
        return estimate_connection_width(*interior_width_connections(width, child))

    return query_logical_width(
        root,
        signature_width=signatures.__getitem__,
        callees=lambda node: tuple(calls.get(node, {}).items()),
        decomposition_width=decomposition,
        cache=cache,
    )
