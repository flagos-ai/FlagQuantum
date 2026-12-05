# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Realize source-opaque controlled predicates with shared directional Ands."""

import numpy as np

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register

from ....core.ir.program import ProgramRecord
from ....core.ir.program.register_bindings import RegisterBinding
from ..component_builder import BindingCollection, ComponentProgramBuilder
from ..component_control import positive_control_signature
from ..component_gate_function import bit_gate_function
from ..component_graph import _collections, _elements
from .component_predicate import control_predicate_signature, validate_control_ports
from .control_predicate import ControlRegister
from .controlled_and_component import positive_controlled_and_program
from .multi_control import multi_and_stages


def positive_controlled_predicate_program(
    controls: tuple[Register, ...],
    patterns: tuple[ControlRegister, ...],
    *,
    control_count: int = 1,
    uncompute: bool = False,
) -> ProgramRecord:
    """Produce or erase the activated original prefix image, including junk.

    Word controls retain their original descriptors and row-major MSB order.
    Each original prefix is ANDed with all external positive controls. Private
    prefix storage is measured and erased by the shared controlled And owner.
    The locked source supplies no body for this non-through controlled atom;
    this is an explicit native realization with a separate primitive inventory.
    """
    count = validate_control_ports(controls, patterns)
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Controlled predicate requires positive control count")
    signature = control_predicate_signature(controls, uncompute=uncompute)
    builder = ComponentProgramBuilder(
        positive_control_signature(signature, control_count)
    )
    names = tuple(builder.inputs)[:control_count]
    external = {name: builder.inputs[name] for name in names}
    words = tuple(_elements(builder.inputs[r.name] for r in controls))
    widths = tuple(int(word.register.bitsize) for word in words)
    bits = [bit for word in words for bit in builder.split(word)]
    wires = dict(enumerate(bits))
    if uncompute:
        if count > 2:
            junk = builder.inputs["junk"]
            assert isinstance(junk, RegisterBinding)
            wires.update((count + i, bit) for i, bit in enumerate(builder.split(junk)))
        target = builder.inputs["target"]
        assert isinstance(target, RegisterBinding)
        wires[2 * count - 2] = target
    x = bit_gate_function(
        "predicate_x",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("x", (0,)),)),
    )
    activation = tuple(bit for pattern in patterns for bit in pattern.bits())

    def flip_inputs() -> None:
        for index, value in enumerate(activation):
            if value == 0:
                flipped = builder.call_program(
                    ProgramRecord((x,)), {"q": wires[index]}, entry=x.name
                )["q"]
                assert isinstance(flipped, RegisterBinding)
                wires[index] = flipped

    flip_inputs()
    atom = positive_controlled_and_program(
        control_count=control_count, uncompute=uncompute
    )
    atom_names = tuple(r.name for r in atom.functions[0].registers or ())[
        :control_count
    ]
    stages = tuple(multi_and_stages((1,) * count))
    for left, right, target_index, _ in reversed(stages) if uncompute else stages:
        arguments: dict[str, BindingCollection] = {
            **dict(zip(atom_names, external.values(), strict=True)),
            "q": np.array([wires[left], wires[right]], dtype=object),
        }
        if uncompute:
            arguments["target"] = wires[target_index]
        result = builder.call_program(atom, arguments)
        returned = np.asarray(result["q"])
        wires[left], wires[right] = returned[0], returned[1]
        if not uncompute:
            produced = result["target"]
            assert isinstance(produced, RegisterBinding)
            wires[target_index] = produced
        external = dict(zip(names, (result[name] for name in atom_names), strict=True))
    flip_inputs()
    restored = []
    offset = 0
    for word, width in zip(words, widths, strict=True):
        restored.append(
            builder.join(
                [wires[i] for i in range(offset, offset + width)], word.register.dtype
            )
        )
        offset += width
    outputs = {**external, **_collections(controls, restored)}
    if not uncompute:
        outputs["target"] = wires[2 * count - 2]
        if count > 2:
            junk_register = next(r for r in signature if r.name == "junk")
            outputs["junk"] = builder.join(
                [wires[i] for i in range(count, 2 * count - 2)], junk_register.dtype
            )
    return builder.finalize(outputs)
