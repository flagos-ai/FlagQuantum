"""Shared array-valued classical checks retain Cartesian traversal and failure."""

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
    from numpy.typing import NDArray
except ModuleNotFoundError as error:
    unavailable_reference(error)

from flagquantum_validation._classical_action import assert_classical_action

from tests.unit.register_example_checks import assert_classical_action as pytest_check

pytestmark = pytest.mark.unit


def test_shared_owner_and_array_results() -> None:
    assert pytest_check is assert_classical_action
    visited: list[tuple[int, int]] = []

    def declared(a: int, b: int) -> NDArray[np.int64]:
        visited.append((a, b))
        return np.asarray([a, b], dtype=np.int64)

    def decomposed(a: int, b: int) -> NDArray[np.int64]:
        return np.asarray([a, b], dtype=np.int64)

    assert_classical_action(declared, decomposed, a=(0, 1), b=(2, 3))
    assert visited == [(0, 2), (0, 3), (1, 2), (1, 3)]
    assert_classical_action(declared, decomposed, a=(), b=(2,))
    assert len(visited) == 4
    with pytest.raises(AssertionError):
        assert_classical_action(
            declared, lambda a, b: np.asarray([b, a]), a=(0,), b=(1,)
        )


def test_empty_parameter_product_calls_once_and_propagates_failure() -> None:
    visits: list[int] = []

    def declared() -> int:
        visits.append(1)
        return 0

    assert_classical_action(declared, lambda: 0)
    assert visits == [1]

    def fail() -> int:
        raise ValueError("classical fixture")

    with pytest.raises(ValueError, match="classical fixture"):
        assert_classical_action(fail, declared)
