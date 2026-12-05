# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Explicit physical realization of a positive controlled directional And.

The locked source declares this controlled non-through atom without a body.
This realization uses existing measured conjunctions; its primitive inventory
is additional native evidence, not a claimed upstream gate decomposition.
"""

import numpy as np

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ..component_builder import BindingCollection, ComponentProgramBuilder
from ..component_control import positive_control_signature
from .conjunction_program import and_component_program, conjunction_program


def positive_controlled_and_program(
    *, uncompute: bool = False, control_count: int = 1
) -> ProgramRecord:
    """Produce or erase the conjunction of external controls and the q pair.

    q is MSB-first. The temporary prefix is private and erased in both
    directions. The target is RIGHT for computation and LEFT for erasure.
    Erasure requires the target to contain the known conjunction.
    """
    if type(uncompute) is not bool:
        raise ValueError("Controlled And direction must be boolean")
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Controlled And requires positive control count")
    bit = quantum_bit_type()
    builder = ComponentProgramBuilder(
        positive_control_signature(
            Signature(
                (
                    Register("q", bit, (2,)),
                    Register(
                        "target",
                        bit,
                        side=RegisterSide.LEFT if uncompute else RegisterSide.RIGHT,
                    ),
                )
            ),
            control_count,
        ),
        (),
    )
    compute = and_component_program((1, 1), name="compute")
    erase = and_component_program((1, 1), name="erase", uncompute=True)
    prefix_compute = (
        compute
        if control_count == 1
        else conjunction_program((1,) * (control_count + 1), name="prefix_compute")
    )
    prefix_erase = (
        erase
        if control_count == 1
        else conjunction_program(
            (1,) * (control_count + 1), name="prefix_erase", uncompute=True
        )
    )
    control_names = tuple(builder.inputs)[:control_count]
    q = np.asarray(builder.inputs["q"])
    prefix = builder.call_program(
        prefix_compute,
        {
            "ctrl": np.array(
                [*(builder.inputs[n] for n in control_names), q[0]], dtype=object
            )
        },
        entry=prefix_compute.functions[0].name,
    )
    arguments: dict[str, BindingCollection] = {
        "ctrl": np.array([prefix["target"], q[1]], dtype=object)
    }
    if uncompute:
        arguments["target"] = builder.inputs["target"]
    result = builder.call_program(
        erase if uncompute else compute,
        arguments,
        entry="erase" if uncompute else "compute",
    )
    result_ctrl = np.asarray(result["ctrl"])
    prefix_ctrl = np.asarray(prefix["ctrl"])
    erase_arguments: dict[str, BindingCollection] = {
        "ctrl": prefix_ctrl,
        "target": result_ctrl[0],
    }
    if "junk" in prefix:
        erase_arguments["junk"] = prefix["junk"]
    released = builder.call_program(
        prefix_erase, erase_arguments, entry=prefix_erase.functions[0].name
    )
    released_ctrl = np.asarray(released["ctrl"])
    outputs = {
        **dict(zip(control_names, released_ctrl[:control_count], strict=True)),
        "q": np.array([released_ctrl[control_count], result_ctrl[1]], dtype=object),
    }
    if not uncompute:
        outputs["target"] = result["target"]
    return builder.finalize(outputs)
