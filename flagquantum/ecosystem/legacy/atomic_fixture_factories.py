# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructors follow Qualtran v0.7.0 for_testing/atom.py at
# bcb17bb25360ed68ce3bc084645db3e929799389.

"""Resolve atomic demonstration constructors through existing gate functions."""

from collections.abc import Mapping
from functools import partial
from typing import Literal

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.component_gate_function import bit_gate_function
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.ir.program import FunctionRecord
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature
from flagquantum.errors import SerializationError

_Kind = Literal["TestAtom", "TestTwoBitOp", "TestGWRAtom"]


def _atomic_factory(
    kind: _Kind,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord:
    allowed = {"tag", "is_adjoint"} if kind == "TestGWRAtom" else {"tag"}
    if kind == "TestTwoBitOp":
        allowed = set()
    if arguments.keys() - allowed:
        raise SerializationError(f"Unexpected atomic constructor arguments for {kind}")
    tag = arguments.get("tag")
    if tag is not None and not isinstance(tag, str):
        raise SerializationError("Atomic constructor tag must be a string")
    adjoint = arguments.get("is_adjoint", False)
    if kind == "TestGWRAtom" and (
        type(adjoint) not in (int, bool) or adjoint not in (0, 1)
    ):
        raise SerializationError("Atomic constructor adjoint marker must be binary")
    signature = tuple(
        Signature.build(ctrl=1, target=1)
        if kind == "TestTwoBitOp"
        else Signature.build(q=1)
    )
    if registers is not None and registers != signature:
        raise SerializationError("Invalid atomic constructor register signature")
    width = 2 if kind == "TestTwoBitOp" else 1
    gates = (
        ()
        if kind == "TestGWRAtom"
        else (Instruction("cx" if width == 2 else "x", tuple(range(width))),)
    )
    return bit_gate_function(name, signature, CircuitIR(width, gates))


def atomic_fixture_factories() -> dict[str, ComponentFactory]:
    """Provide explicit atomic constructors without importing the reference."""
    kinds: tuple[_Kind, ...] = ("TestAtom", "TestTwoBitOp", "TestGWRAtom")
    return {
        "qualtran.bloqs.for_testing.atom." + kind: partial(_atomic_factory, kind)
        for kind in kinds
    }
