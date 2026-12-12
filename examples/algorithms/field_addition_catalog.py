# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from frozen Qualtran v0.7.0 gf2_addition and gf2_add_k notebooks.

"""Native finite-field addition metadata and one-level resource graph examples."""

from __future__ import annotations

from collections.abc import Sequence

from sympy import Symbol, symbols

from flagquantum.compiler.registers.finite_field.addition_model import (
    field_add_constant_calls,
    field_addition_calls,
)
from flagquantum.compiler.resource_analysis.resource_generalization import CliffordCall
from flagquantum.compiler.resource_analysis.symbolic_math import SymbolicInt
from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.core.types.signatures import Signature
from flagquantum.drawer.registers.register_graph_table import signature_instance_table
from flagquantum.drawer.registers.register_score import RegisterStep
from flagquantum.drawer.resources.call_graph import render_call_graph_svg
from flagquantum.simulation.classical.finite_field.addition import binary_field_encoding

FieldExample = tuple[str, Signature, dict[CliffordCall, SymbolicInt]]


def field_addition_examples(*, constant: bool = False) -> tuple[FieldExample, ...]:
    """Preserve all four source examples, symbol assumptions and register order."""
    m, k = (
        symbols("m, k", positive=True, integers=True)
        if constant
        else (Symbol("m"), None)
    )
    examples = []
    for width, value, suffix in [(4, 1, "concrete"), (m, k, "symbolic")]:
        dtype = binary_field_encoding(width).register_type()
        signature = Signature(
            tuple(
                Register(name, dtype) for name in (("x",) if constant else ("x", "y"))
            )
        )
        calls = (
            field_add_constant_calls(width, value)
            if constant
            else field_addition_calls(width)
        )
        examples.append(
            (f"field_add{'_constant' if constant else ''}_{suffix}", signature, calls)
        )
    return tuple(examples)


def field_signature_svg(
    examples: Sequence[tuple[str, Signature, object]],
) -> bytes:
    """Show symbolic and concrete field signatures using native table layout."""
    nodes = []
    for index, (name, signature, _) in enumerate(examples):
        inputs, outputs = [], []
        ports: dict[str, str] = {}
        for ordinal, register in enumerate(signature):
            for item, _ in enumerate(register.all_idxs()):
                lane = f"r{ordinal}_{item}"
                ports[lane] = f"p{len(ports)}"
                if register.side & RegisterSide.LEFT:
                    inputs.append(lane)
                if register.side & RegisterSide.RIGHT:
                    outputs.append(lane)
        step = RegisterStep(name, tuple(inputs), tuple(outputs))
        table = signature_instance_table(signature, step, ports)
        nodes.append(f"n{index} [shape=plain, label=<{table}>];")
    return render_call_graph_svg("digraph signatures { " + " ".join(nodes) + " }")
