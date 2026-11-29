# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Explicit physical realization of a positive controlled directional And.

The locked source declares this controlled non-through atom without a body.
This realization uses existing measured conjunctions; its primitive inventory
is additional native evidence, not a claimed upstream gate decomposition.
"""

import numpy as np

from ....core.ir.program import ProgramRecord
from ....core.ir.program.register_types import quantum_bit_type
from ....core.ir.program.registers import Register, RegisterSide
from ....core.ir.program.signatures import Signature
from ..component_builder import BindingCollection, ComponentProgramBuilder
from .conjunction_program import and_component_program


def positive_controlled_and_program(*, uncompute: bool = False) -> ProgramRecord:
    """Produce or erase ctrl AND q[0] AND q[1], retaining the three inputs.

    q is MSB-first. The temporary prefix is private and erased in both
    directions. The target is RIGHT for computation and LEFT for erasure.
    Erasure requires the target to contain the known conjunction.
    """
    if type(uncompute) is not bool:
        raise ValueError("Controlled And direction must be boolean")
    bit = quantum_bit_type()
    builder = ComponentProgramBuilder(
        Signature(
            (
                Register("ctrl", bit),
                Register("q", bit, (2,)),
                Register(
                    "target",
                    bit,
                    side=RegisterSide.LEFT if uncompute else RegisterSide.RIGHT,
                ),
            )
        ),
        (),
    )
    compute = and_component_program((1, 1), name="compute")
    erase = and_component_program((1, 1), name="erase", uncompute=True)
    q = np.asarray(builder.inputs["q"])
    prefix = builder.call_program(
        compute,
        {"ctrl": np.array([builder.inputs["ctrl"], q[0]], dtype=object)},
        entry="compute",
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
    released = builder.call_program(
        erase,
        {"ctrl": prefix_ctrl, "target": result_ctrl[0]},
        entry="erase",
    )
    released_ctrl = np.asarray(released["ctrl"])
    outputs = {
        "ctrl": released_ctrl[0],
        "q": np.array([released_ctrl[1], result_ctrl[1]], dtype=object),
    }
    if not uncompute:
        outputs["target"] = result["target"]
    return builder.finalize(outputs)
