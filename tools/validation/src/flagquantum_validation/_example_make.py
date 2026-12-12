# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.check_bloq_example_make.

"""Check an example factory against its declared native component class."""

from typing import TypeVar

from .component_examples import ComponentExample
from .example_checks import CheckResult, CheckStatus

Component = TypeVar("Component")


def check_component_example_make(example: ComponentExample[Component]) -> CheckResult:
    """Return the source make-check status using the native declared class."""
    try:
        component = example.make()
        if not isinstance(component, example.component_type):
            return CheckResult(
                CheckStatus.FAIL,
                f"{component} is not an instance of {example.component_type}",
            )
    except Exception as error:
        # This reporting boundary keeps factory errors separate from check failures.
        return CheckResult(CheckStatus.ERROR, f"{example.name}: {error}")
    return CheckResult(CheckStatus.PASS)
