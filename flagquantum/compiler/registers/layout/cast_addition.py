# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Follows Qualtran v0.7.0 for_testing/casting.py at
# bcb17bb25360ed68ce3bc084645db3e929799389.

"""Compose fixed-point bit storage casts around the shared unsigned adder."""

from flagquantum.core.types.fixed_point import fixed_point_register_type
from flagquantum.core.types.register_types import unsigned_register_type
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ..arithmetic.addition_component import addition_component_program
from ..component_builder import ComponentProgramBuilder
from .component_cast import cast_word_function


def cast_add_fixture(width: int) -> ProgramRecord:
    unsigned = unsigned_register_type(width)
    fraction = fixed_point_register_type(width, width)
    add = addition_component_program(width, name="add")
    to_unsigned = cast_word_function("to_unsigned", fraction, unsigned)
    to_fraction = cast_word_function("to_fraction", unsigned, fraction)
    builder = ComponentProgramBuilder(
        Signature.build_from_dtypes(a=unsigned, b=fraction),
        (to_unsigned, *add.functions, to_fraction),
    )
    converted = builder.call_dict("to_unsigned", {"reg": builder.inputs["b"]})["reg"]
    added = builder.call_dict("add", {"a": builder.inputs["a"], "b": converted})
    restored = builder.call_dict("to_fraction", {"reg": added["b"]})["reg"]
    return builder.finalize({"a": added["a"], "b": restored})
