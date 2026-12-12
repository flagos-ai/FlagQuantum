# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Follows Qualtran v0.7.0 for_testing/with_call_graph.py and its dependencies.

"""Own the declaration-only demonstration resource graph."""

from sympy import Symbol

from .resource_generalization import DeclaredResourceCalls
from .resource_model import ComponentCost, GateCost


def declared_example() -> tuple[ComponentCost, DeclaredResourceCalls]:
    """Declare the notebook DAG independently of the reference implementation."""
    root = ComponentCost("Declared program", 0)
    parallel = ComponentCost("Parallel", 3)
    serial = ComponentCost("Serial", 1)
    atom = ComponentCost("Atom", 1, GateCost(t=100))
    split = ComponentCost("Split", 3)
    join = ComponentCost("Join", 3)
    serial_atoms = tuple(
        ComponentCost(f"Atom {index}", 1, GateCost(t=100)) for index in range(3)
    )
    repetitions = Symbol("_n0")
    return root, {
        root: {parallel: 1, serial: 1, atom: repetitions},
        parallel: {split: 1, atom: 3, join: 1},
        serial: dict.fromkeys(serial_atoms, 1),
    }
