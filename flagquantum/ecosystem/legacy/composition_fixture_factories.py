# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Follows Qualtran v0.7.0 for_testing/with_decomposition.py at
# bcb17bb25360ed68ce3bc084645db3e929799389.

"""Resolve serial and parallel demonstration graphs with the shared builder."""

from collections.abc import Mapping
from functools import partial
from typing import Literal

from flagquantum.compiler.formats.legacy_component_resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.ir.program.register_bindings import RegisterBinding
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.atomic_fixture_factories import _atomic_factory
from flagquantum.errors import SerializationError

_Kind = Literal["TestSerialCombo", "TestParallelCombo", "TestIndependentParallelCombo"]


def _composition_factory(
    kind: _Kind,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> ProgramRecord:
    if arguments:
        raise SerializationError("Composition fixture has no constructor arguments")
    serial = kind == "TestSerialCombo"
    independent = kind == "TestIndependentParallelCombo"
    width = 0 if independent else 1 if serial else 3
    signature = Signature.build(reg=width)
    if registers is not None and registers != tuple(signature):
        raise SerializationError("Invalid composition fixture register signature")
    labels = ("atom0", "atom1", "atom2") if serial else ("atom",)
    leaves = tuple(
        _atomic_factory("TestAtom", name + "." + label, None, {}) for label in labels
    )
    builder = ComponentProgramBuilder(signature, leaves, name=name)
    if independent:
        for _ in range(3):
            work = builder.allocate(dtype=quantum_bit_type())
            output = builder.call_dict(leaves[0].name, {"q": work})["q"]
            assert isinstance(output, RegisterBinding)
            builder.free(output)
        return builder.finalize({})
    word = builder.inputs["reg"]
    assert isinstance(word, RegisterBinding)
    if serial:
        for leaf in leaves:
            output = builder.call_dict(leaf.name, {"q": word})["q"]
            assert isinstance(output, RegisterBinding)
            word = output
    else:
        bits = builder.split(word)
        for i, bit in enumerate(bits):
            bits[i] = builder.call_dict(leaves[0].name, {"q": bit})["q"]
        word = builder.join(bits, word.register.dtype)
    return builder.finalize({"reg": word})


def composition_fixture_factories() -> dict[str, ComponentFactory]:
    """Provide the three source composition constructors with scoped helpers."""
    kinds: tuple[_Kind, ...] = (
        "TestSerialCombo",
        "TestParallelCombo",
        "TestIndependentParallelCombo",
    )
    return {
        "qualtran.bloqs.for_testing.with_decomposition."
        + kind: partial(_composition_factory, kind)
        for kind in kinds
    }
