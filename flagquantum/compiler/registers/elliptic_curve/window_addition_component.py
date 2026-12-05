# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Literal root calls from Qualtran v0.7.0 cryptography/ecc/ec_add_r.py.

"""Compose point-table lookup, owned curve addition and explicit bank erasure."""

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import RegisterSide
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ....core.ir.program.register_bindings import RegisterBinding
from ..component_builder import BindingCollection, ComponentProgramBuilder


def windowed_curve_addition_program(
    signature: Signature,
    *,
    lookup: ProgramRecord,
    addition: ProgramRecord,
    erasure: ProgramRecord,
    control_count: int = 0,
) -> ProgramRecord:
    """Preserve all three optional junk banks until the matching erase call.

    Address bits are MSB-first. Coordinates contain raw Montgomery encodings.
    Lookup RIGHT words become private to this root and erasure consumes them;
    addition owns its arithmetic scratch. The supplied erasure may be a source
    model-only declaration or an explicitly chosen native measured recipe.
    """
    if type(control_count) is not int or control_count < 0:
        raise ValueError("Window control count must be a nonnegative integer")
    builder = ComponentProgramBuilder(signature)
    control_names = tuple(r.name for r in tuple(signature)[:control_count])
    controls = [builder.inputs[name] for name in control_names]

    def call(
        program: ProgramRecord, arguments: dict[str, BindingCollection]
    ) -> dict[str, BindingCollection]:
        nonlocal controls
        registers = program.functions[0].registers or ()
        prefixes = registers[:control_count]
        if len(prefixes) != control_count or any(
            r.dtype != quantum_bit_type()
            or r.shape_symbolic
            or r.side is not RegisterSide.THRU
            for r in prefixes
        ):
            raise ValueError("Window children require scalar through QBit prefixes")
        outputs = builder.call_program(
            program,
            {
                **dict(zip((r.name for r in prefixes), controls, strict=True)),
                **arguments,
            },
            entry=program.functions[0].name,
        )
        controls = [outputs.pop(r.name) for r in prefixes]
        return outputs

    lookup_ports = Signature(lookup.functions[0].registers or ())
    ctrl = builder.join(
        builder.inputs["ctrl"],
        lookup_ports.get_left("selection").dtype,
    )
    loaded = call(lookup, {"selection": ctrl})
    names = ("a", "b", "lam_r")
    values = {name: loaded[f"target{i}_"] for i, name in enumerate(names)}
    values.update(x=builder.inputs["x"], y=builder.inputs["y"])
    result = call(addition, values)
    for i, name in enumerate(names):
        loaded[f"target{i}_"] = result[name]
    erased = call(erasure, loaded)
    selection = erased["selection"]
    assert isinstance(selection, RegisterBinding)
    return builder.finalize(
        {
            **dict(zip(control_names, controls, strict=True)),
            "ctrl": builder.split(selection),
            "x": result["x"],
            "y": result["y"],
        }
    )
