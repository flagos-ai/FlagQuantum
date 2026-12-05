# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 specialized_ctrl.py.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/mcmt/specialized_ctrl.py

"""Bind packed And controls to an existing positive single-control Program."""

from dataclasses import replace

import numpy as np

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ....core.ir.program.register_bindings import RegisterBinding
from ....core.ir.program.register_verifier import (
    executable_register_width,
    register_port_types,
)
from ..component_adjoint import adjoint_component_calls
from ..component_builder import BindingCollection, ComponentProgramBuilder
from ..component_control import ControlAdder
from ..component_graph import _namespace_helpers, _stored_entry
from .component_predicate import control_predicate_program
from .control_predicate import ControlRegister


def _array_and_program(
    values: tuple[int, ...], name: str, erase: bool
) -> ProgramRecord:
    """Adapt the shared predicate's opaque junk to the original bit-array port."""
    ctrl = Register("ctrl", quantum_bit_type(), (len(values),))
    predicate = control_predicate_program(
        (ctrl,), (ControlRegister(1, values),), name="predicate", uncompute=erase
    )
    side = RegisterSide.LEFT if erase else RegisterSide.RIGHT
    junk = (
        (Register("junk", quantum_bit_type(), (len(values) - 2,), side=side),)
        if len(values) > 2
        else ()
    )
    builder = ComponentProgramBuilder(
        Signature((ctrl, *junk, Register("target", quantum_bit_type(), side=side))),
        predicate.functions,
        name=name,
    )
    inputs = dict(builder.inputs)
    if erase and junk:
        inputs["junk"] = builder.join(inputs["junk"])
    outputs = builder.call_dict("predicate", inputs)
    if not erase and junk:
        word = outputs["junk"]
        assert isinstance(word, RegisterBinding)
        outputs["junk"] = builder.split(word)
    return _namespace_helpers(builder.finalize(outputs), name)


def multi_controlled_component_program(
    record: ProgramRecord,
    control_name: str,
    values: tuple[int, ...],
    entry: str = "main",
) -> ProgramRecord:
    """Pack at least two activations around a stored positive-control body.

    The named original control has one scalar input and output, either a THRU
    declaration or a same-named LEFT/RIGHT pair. It may appear anywhere in the
    child signature. Admitted one-qubit dtypes use existing call compatibility.
    New control-array order is the activation order. Predicate work starts clean,
    stays live through the child and is measurement-erased before release.
    Child private work retains its existing lifetime. Invalid entries, control
    ports and nonbinary activations raise ValueError. Inputs remain immutable.
    """
    declaration = next((f for f in record.functions if f.name == entry), None)
    if declaration is not None:
        # The source finite builder materializes array dimensions before it
        # attempts to invoke the child. Preserve that admission order even for
        # a declaration whose executable body is not available yet.
        register_port_types(declaration, RegisterSide.LEFT)
    # The specialization invokes the supplied positive body once. It need not
    # traverse that body's calls: atomic source gates such as TwoBitCSwap are
    # valid positive children, while declarations still have no stored body.
    function = _stored_entry(record, entry)
    assert function.registers is not None
    original_controls = tuple(r for r in function.registers if r.name == control_name)
    if (
        sum(bool(r.side & RegisterSide.LEFT) for r in original_controls) != 1
        or sum(bool(r.side & RegisterSide.RIGHT) for r in original_controls) != 1
        or any(
            r.shape or executable_register_width(r.dtype) != 1
            for r in original_controls
        )
    ):
        raise ValueError(
            "specialized control requires a named scalar input/output qubit"
        )
    data_registers = tuple(r for r in function.registers if r.name != control_name)
    if len(values) < 2 or any(
        type(value) is not int or value not in (0, 1) for value in values
    ):
        raise ValueError("specialized control requires at least two binary activations")
    names = {f.name for f in record.functions}
    index = 0
    prefix = "__fq_specialized_0_"
    while any(name.startswith(prefix) for name in names):
        index += 1
        prefix = f"__fq_specialized_{index}_"
    child = replace(function, name=prefix + "positive")
    definitions = [child, *(f for f in record.functions if f.name != entry)]
    for erase, suffix in ((False, "and"), (True, "erase")):
        definitions.extend(_array_and_program(values, prefix + suffix, erase).functions)
    control = Register(control_name, quantum_bit_type(), (len(values),))
    builder = ComponentProgramBuilder(
        Signature((control, *data_registers)), definitions, name=entry
    )
    conjunction = builder.call_dict(
        prefix + "and", {"ctrl": builder.inputs[control_name]}
    )
    data = {
        r.name: builder.inputs[r.name]
        for r in data_registers
        if r.side & RegisterSide.LEFT
    }
    data[control_name] = conjunction.pop("target")
    outputs = builder.call_dict(child.name, data)
    conjunction["target"] = outputs.pop(control_name)
    outputs[control_name] = builder.call_dict(prefix + "erase", conjunction)["ctrl"]
    return replace(
        record, canonical_payload=None, functions=builder.finalize(outputs).functions
    )


def multi_controlled_component_pair(
    record: ProgramRecord,
    inverse: ProgramRecord,
    control_name: str,
    values: tuple[int, ...],
) -> tuple[ProgramRecord, ProgramRecord]:
    """Own the helper's generic exact inverse, including predicate directions.

    The supplied positive child inverse is explicit. Reverse logical calls with
    exact compute/erase pairs; never reverse the measured erasure instructions.
    """
    forward = multi_controlled_component_program(record, control_name, values)
    compute = _array_and_program(values, "compute", False)
    erase = _array_and_program(values, "erase", True)
    backward = adjoint_component_calls(
        forward, ((record, inverse), (compute, erase), (erase, compute))
    )
    return forward, backward


def specialized_component_control_system(
    record: ProgramRecord,
    control_name: str,
    current_value: int,
    added_value: int,
    entry: str = "main",
) -> tuple[ProgramRecord, ControlAdder]:
    """Return the source's two-control helper and scalar-control packing adder.

    The supplied body is the positive specialization. current_value describes
    the original operation's activation. added_value is the added activation.
    The builder owns the returned definitions. The adder pops the original
    control, inserts a packed two-bit array in that same dictionary, calls once
    and returns the new control followed by old-control/data successors.
    """
    module = multi_controlled_component_program(
        record, control_name, (added_value, current_value), entry
    )

    def add(
        builder: ComponentProgramBuilder,
        control: BindingCollection,
        values: dict[str, BindingCollection],
    ) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
        old = values.pop(control_name)
        values[control_name] = np.array([control, old], dtype=object)
        packed, *data = builder.call_tuple(entry, values)
        assert isinstance(packed, np.ndarray)
        return packed[0], (packed[1], *data)

    return module, add
