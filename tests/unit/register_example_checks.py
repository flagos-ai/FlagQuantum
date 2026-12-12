# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.py and conftest.py.

"""Pytest and classical-action adapters for shared register example checks."""

from importlib import import_module

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import_module("numpy")

    from flagquantum_validation._classical_action import (
        assert_classical_action as assert_classical_action,
    )
except ModuleNotFoundError as error:
    unavailable_reference(error)
from flagquantum_validation.example_checks import (
    CHECKS as CHECKS,
)
from flagquantum_validation.example_checks import (
    CheckKind as CheckKind,
)
from flagquantum_validation.example_checks import (
    CheckResult as CheckResult,
)
from flagquantum_validation.example_checks import (
    CheckStatus as CheckStatus,
)
from flagquantum_validation.example_checks import (
    RegisterExample as RegisterExample,
)
from flagquantum_validation.example_checks import (
    check_example as check_example,
)


def apply_pytest_result(kind: CheckKind, result: CheckResult) -> None:
    """Preserve source skips for unavailable or unverified checks.

    Invalid owned fixtures fail. Source-only expected failures remain in the
    locked reference suite and do not exempt the native checks.
    """
    status = result.status
    if status is CheckStatus.PASS:
        return
    if (
        (kind == "decompose" and status in (CheckStatus.NA, CheckStatus.MISSING))
        or (
            kind == "counts"
            and status in (CheckStatus.NA, CheckStatus.MISSING, CheckStatus.UNVERIFIED)
        )
        or (kind == "qtyping" and status in (CheckStatus.NA, CheckStatus.UNVERIFIED))
    ):
        pytest.skip(result.message)
    pytest.fail(result.message, pytrace=False)
