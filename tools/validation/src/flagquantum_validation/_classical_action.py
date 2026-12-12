# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.assert_consistent_classical_action.

"""Compare explicit classical paths over a Cartesian input domain."""

from collections.abc import Callable, Sequence
from itertools import product
from typing import TypeVar

Value = TypeVar("Value")
Result = TypeVar("Result")


def assert_classical_action(
    declared: Callable[..., Result],
    decomposed: Callable[..., Result],
    **inputs: Sequence[Value],
) -> None:
    """Compare both classical paths over their complete Cartesian fixture."""
    try:
        import numpy as np
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "Classical array comparisons require the optional NumPy dependency"
        ) from error

    names = tuple(inputs)
    for values in product(*inputs.values()):
        arguments = dict(zip(names, values, strict=True))
        np.testing.assert_equal(
            declared(**arguments), decomposed(**arguments), err_msg=f"{arguments=}"
        )
