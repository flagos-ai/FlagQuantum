# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.assert_bloq_example_serializes.

"""Check example-object round trips using explicit format-owned codecs."""

from collections.abc import Callable
from typing import TypeVar

from .component_examples import ComponentExample
from .example_checks import CheckResult, CheckStatus

Component = TypeVar("Component")


def check_component_example_serialization(
    example: ComponentExample[Component],
    encode: Callable[[Component], bytes],
    decode: Callable[[bytes], Component],
) -> CheckResult:
    """Report unexpected factory and equality errors at the example boundary."""
    try:
        return check_component_serialization(example, encode, decode)
    except Exception as error:
        return CheckResult(CheckStatus.ERROR, f"{example.name}: {error}")


def check_component_serialization(
    example: ComponentExample[Component],
    encode: Callable[[Component], bytes],
    decode: Callable[[bytes], Component],
) -> CheckResult:
    """Preserve source serialization stages without choosing a format.

    The factory runs before serialization-stage handling. Codec failures become
    FAIL with the original stage diagnostic. Equality errors other than an
    assertion propagate, as in the source assertion helper.
    """
    component = example.make()
    try:
        encoded = encode(component)
    except Exception as error:
        # The explicit codec boundary must report its original failure stage.
        return CheckResult(CheckStatus.FAIL, f"Serialization Failed: {error!r}")
    try:
        restored = decode(encoded)
    except Exception as error:
        return CheckResult(CheckStatus.FAIL, f"DeSerialization Failed: {error!r}")
    try:
        assert component == restored
    except AssertionError:
        return CheckResult(
            CheckStatus.FAIL,
            f"Roundtrip equality failed.\n{component=}\n{restored=}\n",
        )
    return CheckResult(CheckStatus.PASS)
