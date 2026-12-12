"""Classical scratch allocation preserves each measured value and use."""

import pytest

from tests.unit.test_kickmix_field_linear import _assert_measurement_value_streams

pytestmark = pytest.mark.unit


def test_reallocated_slots_preserve_each_producer_and_feedback() -> None:
    _assert_measurement_value_streams(
        ["HMR q0 b0", "Z q1 if b0", "HMR q2 b1", "Z q3 if b1"],
        ["HMR q0 b1", "Z q1 if b1", "HMR q2 b0", "Z q3 if b0"],
    )


@pytest.mark.parametrize(
    "changed",
    [
        ["HMR q0 b1", "HMR q2 b0", "Z q3 if b1"],
        ["HMR q0 b1", "HMR q2 b1", "Z q3 if b1"],
        ["HMR q0 b1", "HMR q2 b0", "Z q2 if b0"],
        ["HMR q0 b1", "HMR q2 b0", "X q3 if b0"],
        ["HMR q0 b1", "HMR q2 b0", "Z q3 if b2"],
    ],
)
def test_changed_value_quantum_operand_or_slot_lifetime_fails(
    changed: list[str],
) -> None:
    with pytest.raises(AssertionError):
        _assert_measurement_value_streams(
            ["HMR q0 b0", "HMR q2 b1", "Z q3 if b1"], changed
        )


def test_parity_inversion_reads_the_correct_measurement() -> None:
    with pytest.raises(AssertionError):
        _assert_measurement_value_streams(
            ["HMR q0 b0", "HMR q1 b1", "BIT_INVERT b0 if b1"],
            ["HMR q0 b1", "HMR q1 b0", "BIT_INVERT b0 if b1"],
        )
